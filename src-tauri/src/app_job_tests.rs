//! Tests of how [`AppCore`] handles jobs that fail, are cancelled or refuse
//! to stop. They drive it with a mock engine whose steps can be replaced.

use super::*;
use crate::audio::output::{AudioBackend, NoDeviceBackend};
use crate::audio::wav::write_working;
use crate::engine::mock::MockEngine;
use crate::engine::{
    DecodedTrack, EngineConfig, EngineError, HardwareInfo, ScanResult, SplitOutput, SplitPlan,
};
use std::sync::atomic::{AtomicBool, Ordering};

type ScanHook = dyn Fn(&CancelToken) -> Option<EngineResult<ScanOutcome>> + Send + Sync;
type SplitHook = dyn Fn(&SplitRequest, &CancelToken) -> Option<EngineError> + Send + Sync;

/// What to do instead of (or before) a step of the mock engine. A hook that
/// returns `None` lets the mock carry on.
#[derive(Default)]
struct Hooks {
    scan: Option<Box<ScanHook>>,
    split: Option<Box<SplitHook>>,
}

struct HookedEngine {
    mock: MockEngine,
    hooks: Hooks,
}

impl Engine for HookedEngine {
    fn name(&self) -> &'static str {
        "hooked"
    }
    fn decode(&self, i: &Path, o: &Path, c: &CancelToken) -> EngineResult<DecodedTrack> {
        self.mock.decode(i, o, c)
    }
    fn scan_instruments(&self, wav: &Path, c: &CancelToken) -> EngineResult<ScanOutcome> {
        self.hooks
            .scan
            .as_ref()
            .and_then(|hook| hook(c))
            .unwrap_or_else(|| self.mock.scan_instruments(wav, c))
    }
    fn plan_split(&self, d: f64, o: &SplitOptions) -> EngineResult<SplitPlan> {
        self.mock.plan_split(d, o)
    }
    fn split(
        &self,
        r: &SplitRequest,
        p: &mut (dyn FnMut(EngineProgress) + Send),
        c: &CancelToken,
    ) -> EngineResult<SplitOutput> {
        match self.hooks.split.as_ref().and_then(|hook| hook(r, c)) {
            Some(error) => Err(error),
            None => self.mock.split(r, p, c),
        }
    }
    fn export(&self, j: &ExportJob, c: &CancelToken) -> EngineResult<Vec<PathBuf>> {
        self.mock.export(j, c)
    }
    fn list_models(&self) -> Vec<ModelStatus> {
        self.mock.list_models()
    }
    fn download_models(
        &self,
        ids: &[String],
        a: bool,
        p: &mut (dyn FnMut(ModelDownloadProgress) + Send),
        c: &CancelToken,
    ) -> EngineResult<()> {
        self.mock.download_models(ids, a, p, c)
    }
    fn remove_model(&self, id: &str) -> EngineResult<()> {
        self.mock.remove_model(id)
    }
    fn import_model_files(&self, p: &[PathBuf]) -> EngineResult<Vec<String>> {
        self.mock.import_model_files(p)
    }
    fn hardware(&self) -> HardwareInfo {
        self.mock.hardware()
    }
}

struct Fixture {
    root: PathBuf,
    core: Arc<AppCore>,
}

impl Fixture {
    fn new(hooks: Hooks) -> Self {
        let root = std::env::temp_dir().join(format!("ss-jobs-{}", util::new_session_id()));
        let paths = AppPaths::under(&root);
        let config = EngineConfig {
            models_dir: paths.models_dir.clone(),
            cache_dir: paths.engine_cache_dir.clone(),
            onnxruntime: None,
        };
        let core = AppCore::start(CoreOptions {
            paths,
            engine: Ok(Arc::new(HookedEngine {
                mock: MockEngine::with_time_scale(config, 0.0),
                hooks,
            })),
            events: Arc::new(RecordingSink::default()),
            audio: Arc::new(|| Box::new(NoDeviceBackend) as Box<dyn AudioBackend>),
            version: "0.0.0-test".into(),
        })
        .unwrap();
        Fixture { root, core }
    }

    fn import(&self, name: &str) -> String {
        let song = self.root.join(name);
        write_working(&song, &vec![0.2f32; 44_100]).unwrap();
        self.core.import_track(&song.to_string_lossy()).unwrap().id
    }

    fn start_split(&self, id: &str) {
        self.core.start_split(id, VOCALS, false).unwrap();
    }

    fn wait_for(&self, what: &str, id: &str, done: impl Fn(&Session) -> bool) -> Session {
        let mut session = None;
        wait_until(what, || {
            let s = self.core.get_session(id).unwrap();
            let done = done(&s);
            session = Some(s);
            done
        });
        session.unwrap()
    }

    fn split_and_wait(&self, id: &str) -> Session {
        self.start_split(id);
        self.wait_for("the split", id, |s| s.status == SessionStatus::Ready)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.core.shutdown();
        let _ = fs::remove_dir_all(&self.root);
    }
}

const VOCALS: SplitOptions = SplitOptions {
    mode: SplitMode::Vocals,
    quality: Quality::Fast,
};

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "timed out waiting for {what}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn wait_for_flag(flag: &AtomicBool) {
    while !flag.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn silent_scan() -> EngineResult<ScanOutcome> {
    Ok(ScanOutcome::Done(ScanResult {
        detections: Vec::new(),
        suggested_mode: SplitMode::Band,
    }))
}

#[test]
fn a_failed_resplit_keeps_the_earlier_stems() {
    let fail = Arc::new(AtomicBool::new(true));
    let fail_split = fail.clone();
    let f = Fixture::new(Hooks {
        split: Some(Box::new(move |_, _| {
            fail_split
                .load(Ordering::SeqCst)
                .then(|| EngineError::new(ErrorCode::OutOfMemory, "Out of memory."))
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");

    // Without earlier stems the song has failed.
    f.start_split(&id);
    let s = f.wait_for("the failure", &id, |s| s.error.is_some());
    assert_eq!(s.status, SessionStatus::Failed);
    assert!(s.stems.is_empty());
    assert_eq!(s.split, None);

    fail.store(false, Ordering::SeqCst);
    let first = f.split_and_wait(&id);
    assert_eq!(first.error, None);

    fail.store(true, Ordering::SeqCst);
    f.start_split(&id);
    let s = f.wait_for("the second failure", &id, |s| s.error.is_some());
    assert_eq!(s.status, SessionStatus::Ready);
    assert_eq!(s.error.as_deref(), Some("Out of memory."));
    assert_eq!(s.split, first.split);
    assert_eq!(s.stems, first.stems);

    // The next split starts with a clean slate.
    fail.store(false, Ordering::SeqCst);
    f.start_split(&id);
    assert_eq!(f.core.get_session(&id).unwrap().error, None);
}

#[cfg(unix)]
#[test]
fn a_split_that_cannot_be_saved_still_ends() {
    use std::os::unix::fs::PermissionsExt;
    let set_mode = |dir: &Path, mode: u32| {
        fs::set_permissions(dir, fs::Permissions::from_mode(mode)).unwrap();
    };
    let f = Fixture::new(Hooks {
        split: Some(Box::new(move |request, _| {
            set_mode(request.mix.parent().unwrap(), 0o500);
            Some(EngineError::new(ErrorCode::Internal, "Broken."))
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    f.wait_for("the scan", &id, |s| s.analysis == AnalysisStatus::Done);
    f.start_split(&id);
    let s = f.wait_for("the failure", &id, |s| s.error.is_some());
    assert_eq!(s.status, SessionStatus::Failed);
    set_mode(&f.core.library.dir(&id).unwrap(), 0o700);
}

#[test]
fn cancelling_resets_a_split_that_lost_its_job() {
    let f = Fixture::new(Hooks::default());
    let id = f.import("song.wav");
    f.core
        .library
        .update(&id, |s, _| s.status = SessionStatus::Splitting)
        .unwrap();
    f.core.cancel_split(&id).unwrap();
    assert_eq!(
        f.core.get_session(&id).unwrap().status,
        SessionStatus::Imported
    );
}

#[test]
fn a_song_that_cannot_be_removed_yet_is_scanned_again() {
    let scanning = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let (scanning_hook, release_hook) = (scanning.clone(), release.clone());
    // Ignores the cancel until released, like a long model segment.
    let f = Fixture::new(Hooks {
        scan: Some(Box::new(move |cancel| {
            scanning_hook.store(true, Ordering::SeqCst);
            wait_for_flag(&release_hook);
            Some(if cancel.is_cancelled() {
                Err(EngineError::cancelled())
            } else {
                silent_scan()
            })
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    let other = f.import("other.wav");
    wait_for_flag(&scanning);

    std::thread::scope(|scope| {
        let removing = scope.spawn(|| {
            f.core
                .remove_session_within(&id, Duration::from_millis(1500))
        });
        wait_until("the removal to start", || {
            lock(&f.core.removing).contains(&id)
        });
        // Meanwhile this song can't be split or removed twice, but others can.
        let error = f.core.start_split(&id, VOCALS, false).unwrap_err();
        assert_eq!(error.code, ErrorCode::Busy);
        assert_eq!(
            f.core.delete_session(&id).unwrap_err().code,
            ErrorCode::Busy
        );
        f.start_split(&other);
        assert!(!removing.is_finished(), "splitting another song waited");
        assert_eq!(removing.join().unwrap().unwrap_err().code, ErrorCode::Busy);
    });

    release.store(true, Ordering::SeqCst);
    f.wait_for("the second scan", &id, |s| {
        s.analysis == AnalysisStatus::Done
    });
    f.core.delete_session(&id).unwrap();
}
