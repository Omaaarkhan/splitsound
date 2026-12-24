//! Fetching one pinned file: cancellable, resumable and size-bounded.
//!
//! The network runs on a helper thread that hands blocks over a small
//! queue. The caller's thread only ever waits on that queue, a moment at a
//! time, so it notices a cancel straight away even while a name lookup, a
//! connection or a socket read is stuck. A helper that is left behind ends
//! on its own when its read returns or times out; it owns nothing but its
//! connection.
//!
//! A connection that breaks is picked up where it stopped with an HTTP
//! `Range` request, a few times, with a growing pause in between. What was
//! received is counted and hashed across all the parts, so the pinned size
//! and SHA-256 are enforced on the whole file exactly as if it had arrived
//! in one piece.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::mpsc::{RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::checkpoint::hex;
use crate::error::{Error, ErrorCode, Result};
use crate::manifest::{PinnedFile, parse_https_url};
use crate::store::DownloadObserver;

const MAX_REDIRECTS: usize = 5;

/// How long the caller's thread waits for data before it looks at the
/// cancel flag again.
pub(crate) const CANCEL_POLL: Duration = Duration::from_millis(100);

/// Pauses before each new attempt at a download that broke off.
pub(crate) const RETRY_DELAYS: &[Duration] = &[
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(8),
];

/// An attempt that got at least this much further than any before it
/// starts the count of failures afresh: a slow, patchy connection may break
/// many times over half a gigabyte and still get there.
const REAL_PROGRESS: u64 = 1 << 20;

/// Largest block handed over at once, and how many may wait in the queue.
const BLOCK_BYTES: usize = 128 * 1024;
const QUEUED_BLOCKS: usize = 4;

/// Why an attempt failed, and whether trying again could help.
pub(crate) struct FetchError {
    pub error: Error,
    pub retry: bool,
}

impl FetchError {
    fn fatal(error: Error) -> Self {
        FetchError {
            error,
            retry: false,
        }
    }

    fn retryable(error: Error) -> Self {
        FetchError { error, retry: true }
    }
}

impl From<Error> for FetchError {
    fn from(error: Error) -> Self {
        FetchError::fatal(error)
    }
}

/// A source that was opened and is ready to be read.
pub(crate) struct Response {
    pub body: Box<dyn Read + Send>,
    /// Where in the file `body` starts: the offset that was asked for, or 0
    /// if the source can only send the whole file.
    pub start: u64,
    /// How many bytes the source says `body` has.
    pub length: Option<u64>,
}

/// Opens a source at a byte offset. Runs on the helper thread, so it may
/// block for as long as it likes.
pub(crate) type Opener =
    Arc<dyn Fn(u64) -> std::result::Result<Response, FetchError> + Send + Sync>;

/// Where the received bytes go.
pub(crate) trait Target: Write {
    /// Throws away everything written so far.
    fn start_over(&mut self) -> std::io::Result<()>;
}

impl Target for File {
    fn start_over(&mut self) -> std::io::Result<()> {
        self.set_len(0)?;
        self.seek(SeekFrom::Start(0)).map(|_| ())
    }
}

impl Target for Vec<u8> {
    fn start_over(&mut self) -> std::io::Result<()> {
        self.clear();
        Ok(())
    }
}

pub(crate) fn download_failed(detail: impl std::fmt::Display) -> Error {
    Error::new(
        ErrorCode::ModelDownloadFailed,
        "The model download did not complete correctly. Please try again",
    )
    .with_detail(detail)
}

fn offline(detail: impl std::fmt::Display) -> Error {
    Error::new(
        ErrorCode::Offline,
        "SplitSound could not reach the internet to download a model",
    )
    .with_detail(detail)
}

/// What the helper thread sends.
enum Message {
    Opened { start: u64, length: Option<u64> },
    Block(Vec<u8>),
    End,
    Failed(FetchError),
}

/// The part of the file received so far, over all attempts.
struct Received {
    bytes: u64,
    hasher: Sha256,
}

/// Downloads `file` from `open` into `out`, enforcing the pinned size while
/// the bytes arrive and the pinned SHA-256 at the end.
///
/// `retry_delays` holds the pause before each further attempt; empty means
/// the first failure is final. Cancelling, a full disk and a file that does
/// not match its pins are always final. `on_bytes` gets the bytes received
/// so far a few times a second; the count goes back to zero if the source
/// cannot resume and has to send the file again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fetch<T: Target>(
    open: &Opener,
    retry_delays: &[Duration],
    file: &PinnedFile,
    out: &mut T,
    dest: &Path,
    on_bytes: &mut dyn FnMut(u64),
    observer: &dyn DownloadObserver,
) -> Result<()> {
    let mut received = Received {
        bytes: 0,
        hasher: Sha256::new(),
    };
    let mut furthest = 0u64;
    let mut failures = 0usize;
    while let Err(failure) = fetch_part(open, file, &mut received, out, dest, on_bytes, observer) {
        if received.bytes >= furthest + REAL_PROGRESS {
            failures = 0;
        }
        furthest = furthest.max(received.bytes);
        // No connection to begin with: say so at once instead of making
        // someone who is offline wait for the retries.
        let never_connected = furthest == 0 && failure.error.code() == ErrorCode::Offline;
        if !failure.retry || never_connected || failures >= retry_delays.len() {
            return Err(failure.error);
        }
        wait(retry_delays[failures], observer)?;
        failures += 1;
    }
    if hex(&received.hasher.finalize()) != file.sha256 {
        return Err(download_failed(format!("{}: SHA-256 mismatch", file.name)));
    }
    on_bytes(received.bytes);
    Ok(())
}

/// Sleeps for `delay`, or until cancelled.
fn wait(delay: Duration, observer: &dyn DownloadObserver) -> Result<()> {
    let until = Instant::now() + delay;
    loop {
        if observer.is_cancelled() {
            return Err(Error::cancelled());
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(());
        }
        std::thread::sleep(left.min(CANCEL_POLL));
    }
}

/// One attempt: opens the source where `received` ends and reads until the
/// file is complete.
fn fetch_part<T: Target>(
    open: &Opener,
    file: &PinnedFile,
    received: &mut Received,
    out: &mut T,
    dest: &Path,
    on_bytes: &mut dyn FnMut(u64),
    observer: &dyn DownloadObserver,
) -> std::result::Result<(), FetchError> {
    if observer.is_cancelled() {
        return Err(Error::cancelled().into());
    }
    let (sender, messages) = sync_channel(QUEUED_BLOCKS);
    let open = Arc::clone(open);
    let offset = received.bytes;
    std::thread::Builder::new()
        .name("model-download".into())
        .spawn(move || send_blocks(&open, offset, &sender))
        .map_err(Error::internal)?;

    let mut last_report = Instant::now();
    loop {
        if observer.is_cancelled() {
            return Err(Error::cancelled().into());
        }
        let message = match messages.recv_timeout(CANCEL_POLL) {
            Ok(message) => message,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                return Err(FetchError::retryable(download_failed(format!(
                    "{}: the download thread stopped",
                    file.name
                ))));
            }
        };
        match message {
            Message::Opened { start, length } => {
                if start != received.bytes {
                    if start != 0 {
                        return Err(download_failed(format!(
                            "{}: server resumed at byte {start}, expected {}",
                            file.name, received.bytes
                        ))
                        .into());
                    }
                    // The source sends the whole file again.
                    out.start_over().map_err(|e| Error::from_write(&e, dest))?;
                    received.bytes = 0;
                    received.hasher = Sha256::new();
                }
                let expected = file.size_bytes - received.bytes;
                if let Some(length) = length
                    && length != expected
                {
                    return Err(download_failed(format!(
                        "{}: server announced {length} bytes, expected {expected}",
                        file.name
                    ))
                    .into());
                }
            }
            Message::Block(block) => {
                // The size cap: never keep more than the manifest says.
                if received.bytes + block.len() as u64 > file.size_bytes {
                    return Err(
                        download_failed(format!("{}: larger than expected", file.name)).into(),
                    );
                }
                out.write_all(&block)
                    .map_err(|e| Error::from_write(&e, dest))?;
                received.hasher.update(&block);
                received.bytes += block.len() as u64;
                if last_report.elapsed() >= Duration::from_millis(150) {
                    last_report = Instant::now();
                    on_bytes(received.bytes);
                }
            }
            // Everything is here: whatever happened to the connection after
            // the last byte does not matter, the digest decides.
            Message::End | Message::Failed(_) if received.bytes == file.size_bytes => return Ok(()),
            Message::End => {
                return Err(FetchError::retryable(download_failed(format!(
                    "{}: received {} of {} bytes",
                    file.name, received.bytes, file.size_bytes
                ))));
            }
            Message::Failed(failure) => return Err(failure),
        }
    }
}

/// The helper thread: opens the source and sends what it reads. Stops as
/// soon as nobody is listening any more.
fn send_blocks(open: &Opener, offset: u64, sender: &SyncSender<Message>) {
    let Response {
        mut body,
        start,
        length,
    } = match open(offset) {
        Ok(response) => response,
        Err(failure) => {
            let _ = sender.send(Message::Failed(failure));
            return;
        }
    };
    if sender.send(Message::Opened { start, length }).is_err() {
        return;
    }
    loop {
        let mut block = vec![0u8; BLOCK_BYTES];
        let message = match body.read(&mut block) {
            Ok(0) => Message::End,
            Ok(n) => {
                block.truncate(n);
                Message::Block(block)
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => Message::Failed(FetchError::retryable(download_failed(e))),
        };
        let last = !matches!(message, Message::Block(_));
        if sender.send(message).is_err() || last {
            return;
        }
    }
}

/// Opens `path` in a local folder that stands in for the server. Always
/// reads from the start.
pub(crate) fn open_local(path: &Path) -> std::result::Result<Response, FetchError> {
    let unusable = |detail: String| {
        FetchError::fatal(download_failed(format!("{}: {detail}", path.display())))
    };
    match std::fs::metadata(path) {
        Ok(m) if !m.is_file() => return Err(unusable("not a regular file".into())),
        Ok(_) => {}
        Err(e) => return Err(unusable(e.to_string())),
    }
    let file = File::open(path).map_err(|e| unusable(e.to_string()))?;
    Ok(Response {
        body: Box::new(file),
        start: 0,
        length: None,
    })
}

fn http_agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::Agent::config_builder()
            .https_only(true)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_resolve(Some(Duration::from_secs(20)))
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .user_agent("SplitSound")
            .build()
            .into()
    })
}

/// GETs a file of `size` bytes from `url` over HTTPS, from byte `offset`
/// on, following at most [`MAX_REDIRECTS`] redirects by hand so every hop
/// can be checked: HTTPS only, host on `allowed_hosts`.
pub(crate) fn http_get(
    url: &str,
    allowed_hosts: &[&str],
    offset: u64,
    size: u64,
) -> std::result::Result<Response, FetchError> {
    let mut current = url.to_string();
    for _ in 0..=MAX_REDIRECTS {
        let Some((host, _)) = parse_https_url(&current) else {
            return Err(
                download_failed(format!("refusing non-HTTPS or malformed URL {current}")).into(),
            );
        };
        if !allowed_hosts.contains(&host) {
            return Err(download_failed(format!("refusing unexpected host {host}")).into());
        }
        match http_get_one(http_agent(), &current, offset, size)? {
            Hop::Redirect(location) => current = location,
            Hop::Body(response) => return Ok(response),
        }
    }
    Err(download_failed("too many redirects").into())
}

enum Hop {
    /// Only absolute HTTPS redirects are followed; the caller checks.
    Redirect(String),
    Body(Response),
}

/// One request, without following a redirect. The body is hard-capped just
/// past the end of the file.
fn http_get_one(
    agent: &ureq::Agent,
    url: &str,
    offset: u64,
    size: u64,
) -> std::result::Result<Hop, FetchError> {
    let mut request = agent.get(url);
    if offset > 0 {
        request = request.header("Range", format!("bytes={offset}-"));
    }
    let response = request.call().map_err(|e| map_ureq_error(&e))?;
    let status = response.status().as_u16();
    let header = |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok());
    if (300..400).contains(&status) {
        let location = header("location")
            .ok_or_else(|| FetchError::fatal(download_failed("redirect without a location")))?;
        return Ok(Hop::Redirect(location.to_string()));
    }
    let start = body_start(status, header("content-range"), offset, size).map_err(|mut f| {
        let what = f.error.detail().unwrap_or_default();
        f.error = download_failed(format!("{url}: {what}"));
        f
    })?;
    let length = response.body().content_length();
    let body = response
        .into_body()
        .into_with_config()
        .limit((size - start).saturating_add(1))
        .reader();
    Ok(Hop::Body(Response {
        body: Box::new(body),
        start,
        length,
    }))
}

/// Which byte of the file a response body starts at, or why it cannot be
/// used. A resumed body must be the whole rest of a file of exactly the
/// pinned size.
fn body_start(
    status: u16,
    content_range: Option<&str>,
    offset: u64,
    size: u64,
) -> std::result::Result<u64, FetchError> {
    match status {
        // The whole file, also from a server that does not do ranges.
        200 => Ok(0),
        206 if offset > 0 => {
            let last = size.saturating_sub(1);
            let expected = format!("bytes {offset}-{last}/{size}");
            let range = content_range.unwrap_or("none");
            if range.trim() == expected {
                Ok(offset)
            } else {
                Err(download_failed(format!(
                    "server sent content range {range:?}, expected {expected:?}"
                ))
                .into())
            }
        }
        // Timeouts, rate limits and server trouble pass.
        408 | 425 | 429 | 500..=599 => Err(FetchError::retryable(download_failed(format!(
            "HTTP {status}"
        )))),
        _ => Err(download_failed(format!("HTTP {status}")).into()),
    }
}

fn map_ureq_error(e: &ureq::Error) -> FetchError {
    match e {
        ureq::Error::HostNotFound
        | ureq::Error::ConnectionFailed
        | ureq::Error::Timeout(_)
        | ureq::Error::Io(_) => FetchError::retryable(offline(e)),
        other => FetchError::fatal(download_failed(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::CancelFlag;
    use crate::store::NoObserver;
    use std::sync::Mutex;

    impl DownloadObserver for CancelFlag {
        fn is_cancelled(&self) -> bool {
            self.is_set()
        }
    }

    const NO_WAIT: &[Duration] = &[Duration::ZERO; 2];

    fn sample(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 % 251) as u8).collect()
    }

    fn pinned(data: &[u8]) -> PinnedFile {
        PinnedFile {
            name: "m.zst".into(),
            sha256: hex(&Sha256::digest(data)),
            size_bytes: data.len() as u64,
        }
    }

    /// Reads `data`, then fails.
    struct BreaksOff(std::io::Cursor<Vec<u8>>);
    impl Read for BreaksOff {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            match self.0.read(buf)? {
                0 => Err(std::io::ErrorKind::ConnectionReset.into()),
                n => Ok(n),
            }
        }
    }

    /// Blocks for a long time, like a stalled socket.
    struct Stalls;
    impl Read for Stalls {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            std::thread::sleep(Duration::from_secs(5));
            Ok(0)
        }
    }

    /// A source that breaks off after each of `breaks` (absolute offsets in
    /// `data`) in turn and then delivers the rest. Records the offsets it
    /// was opened at.
    fn flaky(data: &[u8], breaks: &[usize], resumes: bool) -> (Opener, Arc<Mutex<Vec<u64>>>) {
        let opened = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&opened);
        let data = data.to_vec();
        let breaks = breaks.to_vec();
        let open = move |offset: u64| {
            let mut log = log.lock().unwrap();
            let attempt = log.len();
            log.push(offset);
            let start = if resumes { offset as usize } else { 0 };
            let body: Box<dyn Read + Send> = match breaks.get(attempt) {
                Some(end) => Box::new(BreaksOff(std::io::Cursor::new(data[start..*end].to_vec()))),
                None => Box::new(std::io::Cursor::new(data[start..].to_vec())),
            };
            Ok(Response {
                body,
                start: start as u64,
                length: Some((data.len() - start) as u64),
            })
        };
        (Arc::new(open), opened)
    }

    fn run(open: &Opener, delays: &[Duration], file: &PinnedFile) -> (Result<()>, Vec<u8>) {
        let mut out = Vec::new();
        let result = fetch(
            open,
            delays,
            file,
            &mut out,
            Path::new("m.zst"),
            &mut |_| {},
            &NoObserver,
        );
        (result, out)
    }

    #[test]
    fn a_broken_download_resumes_where_it_stopped() {
        let data = sample(700_000);
        let (open, opened) = flaky(&data, &[300_000, 500_000], true);
        let (result, out) = run(&open, NO_WAIT, &pinned(&data));
        result.unwrap();
        assert_eq!(out, data);
        assert_eq!(*opened.lock().unwrap(), [0, 300_000, 500_000]);
    }

    #[test]
    fn a_source_that_cannot_resume_starts_over() {
        let data = sample(700_000);
        let (open, opened) = flaky(&data, &[300_000], false);
        let (result, out) = run(&open, NO_WAIT, &pinned(&data));
        result.unwrap();
        assert_eq!(out, data, "the first part must not be kept twice");
        assert_eq!(*opened.lock().unwrap(), [0, 300_000]);
    }

    #[test]
    fn retries_end_unless_each_one_gets_further() {
        let data = sample(8 << 20);
        // Breaks at the same place every time: two retries, then give up.
        let (open, opened) = flaky(&data, &[4096; 10], true);
        let (result, _) = run(&open, NO_WAIT, &pinned(&data));
        assert_eq!(result.unwrap_err().code(), ErrorCode::ModelDownloadFailed);
        assert_eq!(opened.lock().unwrap().len(), 3);
        // Breaks more often than that, but gets a good way each time.
        let breaks: Vec<usize> = (1..=6).map(|i| i * (1 << 20) + 5).collect();
        let (open, opened) = flaky(&data, &breaks, true);
        let (result, out) = run(&open, NO_WAIT, &pinned(&data));
        result.unwrap();
        assert_eq!(out, data);
        assert_eq!(opened.lock().unwrap().len(), 7);
    }

    #[test]
    fn the_size_bound_covers_all_parts_together() {
        let data = sample(100_000);
        let mut longer = data.clone();
        longer.push(0);
        let (open, opened) = flaky(&longer, &[60_000], true);
        // Without an announced length only the running count can catch it.
        let open: Opener =
            Arc::new(move |offset| open(offset).map(|r| Response { length: None, ..r }));
        let (result, out) = run(&open, NO_WAIT, &pinned(&data));
        let error = result.unwrap_err();
        assert!(error.detail().unwrap().contains("larger than expected"));
        assert!(out.len() <= data.len());
        assert_eq!(opened.lock().unwrap().len(), 2, "and it is not retried");
    }

    #[test]
    fn wrong_contents_are_not_retried() {
        let data = sample(100_000);
        let mut other = data.clone();
        other[70_000] ^= 1;
        let (open, opened) = flaky(&other, &[60_000], true);
        let (result, _) = run(&open, NO_WAIT, &pinned(&data));
        let error = result.unwrap_err();
        assert_eq!(error.code(), ErrorCode::ModelDownloadFailed);
        assert!(error.detail().unwrap().contains("SHA-256 mismatch"));
        assert_eq!(opened.lock().unwrap().len(), 2);
    }

    #[test]
    fn a_full_disk_is_not_retried() {
        struct FullDisk;
        impl Write for FullDisk {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::StorageFull.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl Target for FullDisk {
            fn start_over(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let data = sample(1000);
        let (open, opened) = flaky(&data, &[], true);
        let error = fetch(
            &open,
            NO_WAIT,
            &pinned(&data),
            &mut FullDisk,
            Path::new("m.zst"),
            &mut |_| {},
            &NoObserver,
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::DiskFull);
        assert_eq!(opened.lock().unwrap().len(), 1);
    }

    #[test]
    fn being_offline_is_reported_at_once_but_retried_mid_download() {
        let data = sample(1000);
        let attempts = Arc::new(Mutex::new(0));
        let count = Arc::clone(&attempts);
        let never: Opener = Arc::new(move |_| {
            *count.lock().unwrap() += 1;
            Err(FetchError::retryable(offline("no route")))
        });
        let (result, _) = run(&never, RETRY_DELAYS, &pinned(&data));
        assert_eq!(result.unwrap_err().code(), ErrorCode::Offline);
        assert_eq!(*attempts.lock().unwrap(), 1);

        // Half the file, one failed reconnect, then the rest.
        let (half, _) = flaky(&data, &[500], true);
        let count = Arc::new(Mutex::new(0));
        let open: Opener = Arc::new(move |offset| {
            let mut count = count.lock().unwrap();
            *count += 1;
            if *count == 2 {
                return Err(FetchError::retryable(offline("no route")));
            }
            half(offset)
        });
        let (result, out) = run(&open, NO_WAIT, &pinned(&data));
        result.unwrap();
        assert_eq!(out, data);
    }

    /// Runs a fetch that is cancelled after 100 ms and returns how long the
    /// cancel took to have an effect.
    fn time_to_cancel(open: &Opener, delays: &[Duration]) -> Duration {
        let flag = CancelFlag::new();
        let remote = flag.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            remote.cancel();
            Instant::now()
        });
        let error = fetch(
            open,
            delays,
            &pinned(&sample(1000)),
            &mut Vec::new(),
            Path::new("m.zst"),
            &mut |_| {},
            &flag,
        )
        .unwrap_err();
        let done = Instant::now();
        assert_eq!(error.code(), ErrorCode::Cancelled);
        done.duration_since(canceller.join().unwrap())
    }

    #[test]
    fn cancel_does_not_wait_for_the_network() {
        let stalled_read: Opener = Arc::new(|_| {
            Ok(Response {
                body: Box::new(Stalls),
                start: 0,
                length: None,
            })
        });
        assert!(time_to_cancel(&stalled_read, &[]) < Duration::from_millis(400));
        let stalled_connect: Opener = Arc::new(|_| {
            std::thread::sleep(Duration::from_secs(5));
            Err(FetchError::fatal(offline("timed out")))
        });
        assert!(time_to_cancel(&stalled_connect, &[]) < Duration::from_millis(400));
        // Nor for the pause before the next attempt.
        let (broken, _) = flaky(&sample(1000), &[500; 10], true);
        let long = [Duration::from_secs(60)];
        assert!(time_to_cancel(&broken, &long) < Duration::from_millis(400));
    }

    #[test]
    fn only_usable_answers_are_accepted() {
        let start = |status, range, offset| body_start(status, range, offset, 1000);
        assert_eq!(start(200, None, 0).ok(), Some(0));
        assert_eq!(start(200, None, 400).ok(), Some(0));
        assert_eq!(start(206, Some("bytes 400-999/1000"), 400).ok(), Some(400));
        for (status, range, offset, retry) in [
            // A part nobody asked for, another part, or of another file.
            (206, Some("bytes 0-999/1000"), 0, false),
            (206, Some("bytes 300-999/1000"), 400, false),
            (206, Some("bytes 400-998/1000"), 400, false),
            (206, Some("bytes 400-999/2000"), 400, false),
            (206, None, 400, false),
            (404, None, 0, false),
            (416, None, 400, false),
            (429, None, 0, true),
            (503, None, 400, true),
        ] {
            let failure = start(status, range, offset).err().unwrap();
            assert_eq!(failure.retry, retry, "{status} {range:?}");
            assert_eq!(failure.error.code(), ErrorCode::ModelDownloadFailed);
        }
    }

    #[test]
    fn redirect_and_host_rules() {
        // No network is used: these fail before any connection is made.
        let refused = |url: &str| http_get(url, &["github.com"], 0, 10).err().unwrap();
        let failure = refused("http://github.com/x");
        assert_eq!(failure.error.code(), ErrorCode::ModelDownloadFailed);
        assert!(!failure.retry);
        let failure = refused("https://evil.example/x");
        assert!(failure.error.detail().unwrap().contains("unexpected host"));
        assert!(!failure.retry);
    }

    /// The real HTTP client against a local server that drops the first
    /// connection half way.
    #[test]
    fn resumes_over_http() {
        use std::io::{BufRead, BufReader};
        use std::net::TcpListener;

        let data = sample(400_000);
        let served = data.clone();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.zst", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut ranges = Vec::new();
            for attempt in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut range = None;
                for line in BufReader::new(stream.try_clone().unwrap()).lines() {
                    let line = line.unwrap().to_ascii_lowercase();
                    if let Some(value) = line.strip_prefix("range: ") {
                        range = Some(value.to_string());
                    }
                    if line.is_empty() {
                        break;
                    }
                }
                let size = served.len();
                if attempt == 0 {
                    write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {size}\r\n\r\n").unwrap();
                    stream.write_all(&served[..150_000]).unwrap();
                } else {
                    let from: usize = range
                        .as_deref()
                        .and_then(|r| r.strip_prefix("bytes="))
                        .and_then(|r| r.strip_suffix('-'))
                        .unwrap()
                        .parse()
                        .unwrap();
                    write!(
                        stream,
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\
                         Content-Range: bytes {from}-{}/{size}\r\n\r\n",
                        size - from,
                        size - 1
                    )
                    .unwrap();
                    stream.write_all(&served[from..]).unwrap();
                }
                ranges.push(range);
            }
            ranges
        });

        // The app's own agent refuses plain HTTP, so this one stands in.
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .into();
        let size = data.len() as u64;
        let open: Opener =
            Arc::new(
                move |offset| match http_get_one(&agent, &url, offset, size)? {
                    Hop::Body(response) => Ok(response),
                    Hop::Redirect(_) => panic!("no redirect expected"),
                },
            );
        let (result, out) = run(&open, NO_WAIT, &pinned(&data));
        result.unwrap();
        assert_eq!(out, data);
        let ranges = server.join().unwrap();
        assert_eq!(ranges, [None, Some("bytes=150000-".to_string())]);
    }
}
