//! The shell's services, independent of Tauri: every command is a method
//! here, the Tauri commands in `commands.rs` are thin wrappers. This is what
//! the integration tests drive.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime};

use crate::artwork;
use crate::audio::output::BackendFactory;
use crate::audio::peaks::MAX_BUCKETS;
use crate::audio::player::Player;
use crate::engine::{
    CancelToken, Engine, EngineProgress, EngineResult, ExportItem, ExportJob, ScanOutcome,
    SplitRequest, discard_exported,
};
use crate::ipc::*;
use crate::keep_awake::KeepAwake;
use crate::library::{Library, stem_path};
use crate::settings::SettingsStore;
use crate::util::{
    self, lock, now_iso8601, read_lock, sanitize_file_stem, unique_path, write_lock,
};
use crate::worker::{Cancelled, Job, Task, TaskSet, Worker};

/// Largest audio file accepted for import (4 GiB).
pub const MAX_IMPORT_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Largest model file accepted for manual import (8 GiB).
pub const MAX_MODEL_FILE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const MAX_TAG_CHARS: usize = 1024;
/// How long quitting waits for cancelled work to stop.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(10);
/// Maximum number of model download requests waiting behind the active one.
const MAX_QUEUED_DOWNLOADS: usize = 32;
/// How long deleting a song waits for its split, and then for its scan, to stop.
const REMOVE_WAIT: Duration = Duration::from_secs(15);
/// Age after which a drag-out copy that nobody dragged again is deleted. A
/// music program may refer to the copy instead of taking its own, so it has
/// to outlive the app and the project the user is working on.
const DRAG_STALE_AFTER: Duration = Duration::from_secs(30 * 24 * 60 * 60);
/// Folders in the cache that are only waiting to be deleted.
const TRASH_PREFIXES: [&str; 3] = [".stems-trash-", ".lib-gc-", ".drag-trash-"];

/// Folders the app owns.
#[derive(Debug, Clone)]
pub struct AppPaths {
    pub data_dir: PathBuf,
    pub config_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub log_dir: PathBuf,
    /// `<data>/library`
    pub library_dir: PathBuf,
    /// `<data>/models`
    pub models_dir: PathBuf,
    /// `<data>/dragged/<session id>/<split>/`: copies of stems with readable
    /// names, made for dragging them out. Kept until the song is deleted.
    pub drag_dir: PathBuf,
    /// `<cache>/engine`
    pub engine_cache_dir: PathBuf,
    /// `<config>/settings.json`
    pub settings_file: PathBuf,
}

impl AppPaths {
    pub fn new(
        data_dir: PathBuf,
        config_dir: PathBuf,
        cache_dir: PathBuf,
        log_dir: PathBuf,
    ) -> Self {
        AppPaths {
            library_dir: data_dir.join("library"),
            models_dir: data_dir.join("models"),
            drag_dir: data_dir.join("dragged"),
            engine_cache_dir: cache_dir.join("engine"),
            settings_file: config_dir.join("settings.json"),
            data_dir,
            config_dir,
            cache_dir,
            log_dir,
        }
    }

    /// Everything under one folder (tests).
    pub fn under(root: &Path) -> Self {
        Self::new(
            root.join("data"),
            root.join("config"),
            root.join("cache"),
            root.join("logs"),
        )
    }

    /// Where earlier versions kept drag copies. The system may empty the
    /// cache at any time, so they are in the data folder now.
    fn old_drag_dir(&self) -> PathBuf {
        self.cache_dir.join("drag")
    }

    /// Creates the folders, and deletes what an earlier run was still
    /// deleting when it ended, on a background thread.
    pub fn prepare(&self) -> io::Result<()> {
        // Listed before anything of this run can be among them.
        let trash = self.leftover_trash();
        if !trash.is_empty() {
            let _ = std::thread::Builder::new()
                .name("splitsound-trash-gc".into())
                .spawn(move || {
                    for dir in trash {
                        if let Err(e) = util::remove_dir_all_retry(&dir) {
                            log::warn!("couldn't remove {}: {e}", dir.display());
                        }
                    }
                });
        }
        for d in [
            &self.data_dir,
            &self.config_dir,
            &self.cache_dir,
            &self.log_dir,
            &self.library_dir,
            &self.drag_dir,
        ] {
            fs::create_dir_all(d)?;
        }
        Ok(())
    }

    fn leftover_trash(&self) -> Vec<PathBuf> {
        let Ok(entries) = fs::read_dir(&self.cache_dir) else {
            return Vec::new();
        };
        let mut trash = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if TRASH_PREFIXES.iter().any(|p| name.starts_with(p))
                && entry.file_type().is_ok_and(|t| t.is_dir())
            {
                trash.push(entry.path());
            }
        }
        trash
    }
}

/// A queued split.
#[derive(Debug, Clone)]
pub struct SplitJob {
    pub session_id: String,
    pub options: SplitOptions,
    pub accept_restricted: bool,
}

impl Job for SplitJob {
    fn key(&self) -> &str {
        &self.session_id
    }
}

/// A queued background model download.
#[derive(Debug, Clone)]
struct DownloadJob {
    key: String,
    ids: Vec<String>,
    accept_restricted: bool,
}

impl Job for DownloadJob {
    fn key(&self) -> &str {
        &self.key
    }
}

/// Everything [`AppCore::start`] needs.
pub struct CoreOptions {
    pub paths: AppPaths,
    pub engine: EngineResult<Arc<dyn Engine>>,
    pub events: Arc<dyn EventSink>,
    pub audio: BackendFactory,
    /// See [`default_export_dir`]. Not created until an export needs it.
    pub default_export_dir: Option<PathBuf>,
    pub version: String,
}

/// The folder offered for the first export: "SplitSound" inside the first of
/// `parents` (the user's music folder, then lesser choices) that exists.
pub fn default_export_dir(parents: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    parents
        .into_iter()
        .find(|p| p.is_absolute() && p.is_dir())
        .map(|p| p.join("SplitSound"))
}

/// Per-session read/write locks so session deletion and stem swaps wait for
/// in-flight file readers (`get_peaks`, `get_artwork`, `playback_load`,
/// `prepare_drag`, `export_stems`) to drop their handles and memory mappings
/// before touching the folder on disk.
#[derive(Default)]
struct SessionLocks(Mutex<HashMap<String, Arc<RwLock<()>>>>);

impl SessionLocks {
    fn get(&self, id: &str) -> Arc<RwLock<()>> {
        lock(&self.0)
            .entry(id.to_string())
            .or_insert_with(|| Arc::new(RwLock::new(())))
            .clone()
    }

    fn forget(&self, id: &str) {
        lock(&self.0).remove(id);
    }
}

struct RemovingGuard<'a> {
    set: &'a Mutex<HashSet<String>>,
    id: String,
}

impl Drop for RemovingGuard<'_> {
    fn drop(&mut self) {
        lock(self.set).remove(&self.id);
    }
}

/// Name of the folder for the drag copies of a session's current split. A
/// new split gets a new one, so copies dragged earlier keep their audio even
/// while a music program uses them.
fn drag_generation(s: &Session) -> String {
    let finished_at = s.split.as_ref().map_or("", |split| &split.finished_at);
    let digits: String = finished_at.chars().filter(char::is_ascii_digit).collect();
    if digits.is_empty() {
        "0".into()
    } else {
        digits
    }
}

/// Which models are being fetched, and how far each has come.
#[derive(Default)]
struct DownloadState {
    /// One entry per model of every accepted request, from the moment it is
    /// queued until it has ended.
    requested: Vec<String>,
    /// Fraction received and when it was last sent to the UI.
    received: HashMap<String, (f64, Instant)>,
}

/// A model download in progress, on whichever worker runs it. Registered so
/// that `cancel_model_downloads` finds it; cleans up when dropped.
struct ModelDownload<'a> {
    core: &'a AppCore,
    ids: &'a [String],
    task: Task<'a>,
}

impl ModelDownload<'_> {
    /// Cancelled with the job that needs the models, or on its own.
    fn token(&self) -> &CancelToken {
        self.task.token()
    }
}

impl Drop for ModelDownload<'_> {
    fn drop(&mut self) {
        self.core.forget_downloads(self.ids);
    }
}

pub struct AppCore {
    pub paths: AppPaths,
    engine: EngineResult<Arc<dyn Engine>>,
    events: Arc<dyn EventSink>,
    pub library: Library,
    pub player: Player,
    pub settings: SettingsStore,
    imports: Mutex<()>,
    splits: Worker<SplitJob>,
    split_actions: Mutex<()>,
    scans: Worker<String>,
    /// Held by the export that is running; others wait for it.
    exports: Mutex<()>,
    /// Exports that are running or waiting, for `cancel_export` and quitting.
    active_exports: TaskSet,
    /// Where the first export goes unless the user picks another folder.
    default_export_dir: Option<PathBuf>,
    /// Serializes concurrent `prepare_drag` calls; never acquired by
    /// `split_inner` or `remove_session`.
    drag_prepare: Mutex<()>,
    session_locks: SessionLocks,
    removing: Mutex<HashSet<String>>,
    downloads: Worker<DownloadJob>,
    download_state: Mutex<DownloadState>,
    /// Downloads in progress on any of the workers.
    active_downloads: TaskSet,
    /// Canonical paths handed to the UI (exports, drag files, export folders).
    handed_out: Mutex<HashSet<PathBuf>>,
    version: String,
}

fn terms_required(models: &[&ModelStatus]) -> IpcError {
    let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
    let (verb, pron) = if names.len() == 1 {
        ("needs", "its")
    } else {
        ("need", "their")
    };
    IpcError::new(
        ErrorCode::TermsRequired,
        format!(
            "{} {verb} your agreement to {pron} terms before downloading.",
            names.join(" and ")
        ),
    )
}

fn being_removed() -> IpcError {
    IpcError::busy("This song is being removed.")
}

fn file_not_found() -> IpcError {
    IpcError::new(ErrorCode::FileNotFound, "That file couldn't be found.")
}

/// Validates a path the user picked (dialog, drop, "Open with"): absolute,
/// existing regular file (not a folder, pipe or device) of sane size.
fn validate_input_file(path: &str, max: u64) -> IpcResult<PathBuf> {
    if path.is_empty() || path.contains('\0') || !Path::new(path).is_absolute() {
        return Err(file_not_found());
    }
    let c = dunce_canonicalize(Path::new(path)).map_err(|_| file_not_found())?;
    let m = fs::metadata(&c).map_err(|_| file_not_found())?;
    if !m.is_file() {
        return Err(IpcError::new(
            ErrorCode::UnsupportedFormat,
            "That isn't a file SplitSound can open.",
        ));
    }
    if m.len() == 0 {
        return Err(IpcError::new(
            ErrorCode::DecodeFailed,
            "That file is empty.",
        ));
    }
    if m.len() > max {
        return Err(IpcError::new(
            ErrorCode::UnsupportedFormat,
            "That file is too large.",
        ));
    }
    Ok(c)
}

/// Canonicalises without the `\\?\` prefix Windows adds when the path fits
/// cleanly below Windows' legacy MAX_PATH limit and is valid UTF-8, so normal
/// paths handed to the UI look familiar while long or UNC paths stay valid.
pub fn dunce_canonicalize(p: &Path) -> io::Result<PathBuf> {
    let c = fs::canonicalize(p)?;
    #[cfg(windows)]
    {
        if let Some(s) = c.to_str()
            && let Some(rest) = s.strip_prefix(r"\\?\")
            && !rest.starts_with("UNC\\")
            && rest.encode_utf16().count() < 248
        {
            return Ok(PathBuf::from(rest));
        }
    }
    Ok(c)
}

fn clean_tag(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control())
        .take(MAX_TAG_CHARS)
        .collect::<String>()
        .trim()
        .to_string()
}

fn path_string(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// Estimates how long a split still takes. Downloading and separating run at
/// unrelated speeds, so each is measured on its own.
struct TimeLeft {
    /// Share of the progress bar taken by the download, 0 without one.
    download_share: f64,
    /// Seconds the split itself was planned to take.
    planned_split: f64,
    downloading: bool,
    /// Where the current rate is measured from.
    since: Instant,
    from_fraction: f64,
    estimate: Option<f64>,
}

impl TimeLeft {
    fn new(now: Instant, download_share: f64, planned_split: f64) -> Self {
        TimeLeft {
            download_share,
            planned_split,
            downloading: false,
            since: now,
            from_fraction: 0.0,
            estimate: None,
        }
    }

    /// Takes the overall progress so far. Returns seconds, or `None` until
    /// there is enough history.
    fn update(&mut self, now: Instant, stage: SplitStage, fraction: f64) -> Option<f64> {
        let downloading = stage == SplitStage::Downloading;
        if self.downloading && !downloading {
            self.since = now;
            self.from_fraction = fraction;
            self.estimate = None;
        }
        self.downloading = downloading;
        // Progress within the part whose speed is being measured.
        let (end, after) = if downloading {
            (self.download_share, self.planned_split)
        } else {
            (1.0, 0.0)
        };
        let done = (fraction - self.from_fraction) / (end - self.from_fraction).max(1e-9);
        let elapsed = now.saturating_duration_since(self.since).as_secs_f64();
        if done >= 0.03 && elapsed >= 1.0 {
            let raw = elapsed * (1.0 - done).max(0.0) / done + after;
            self.estimate = Some(self.estimate.map_or(raw, |prev| prev * 0.7 + raw * 0.3));
        }
        self.estimate
    }
}

/// Throttled, monotonic `split:progress` reporting with an ETA.
struct Reporter<'a> {
    core: &'a AppCore,
    session_id: String,
    time_left: TimeLeft,
    last_emit: Option<Instant>,
    last_stage: Option<SplitStage>,
    fraction: f64,
}

impl<'a> Reporter<'a> {
    const EVERY: Duration = Duration::from_millis(100);

    fn new(core: &'a AppCore, session_id: &str, download_share: f64, planned_split: f64) -> Self {
        Reporter {
            core,
            session_id: session_id.into(),
            time_left: TimeLeft::new(Instant::now(), download_share, planned_split),
            last_emit: None,
            last_stage: None,
            fraction: 0.0,
        }
    }

    fn report(
        &mut self,
        stage: SplitStage,
        fraction: f64,
        label: &str,
        step: u32,
        step_count: u32,
        force: bool,
    ) {
        let f = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.fraction = self.fraction.max(f);
        let now = Instant::now();
        let stage_changed = self.last_stage != Some(stage);
        if !force && !stage_changed && self.last_emit.is_some_and(|t| now - t < Self::EVERY) {
            return;
        }
        let time_left = self.time_left.update(now, stage, self.fraction);
        self.core
            .events
            .emit(AppEvent::SplitProgress(SplitProgress {
                session_id: self.session_id.clone(),
                stage,
                fraction: self.fraction,
                label: label.to_string(),
                step: step.clamp(1, step_count.max(1)),
                step_count: step_count.max(1),
                eta_sec: if self.fraction >= 1.0 {
                    Some(0.0)
                } else {
                    time_left.map(f64::round)
                },
            }));
        self.last_emit = Some(now);
        self.last_stage = Some(stage);
    }
}

impl AppCore {
    /// Opens the library (repairing what a crash left behind), loads the
    /// settings and starts the split and scan workers.
    pub fn start(opts: CoreOptions) -> io::Result<Arc<AppCore>> {
        Self::start_inner(opts, false)
    }

    /// Starts the app immediately and hydrates the library on a background
    /// thread so window creation and webview startup overlap with disk scans.
    pub fn start_deferred(opts: CoreOptions) -> io::Result<Arc<AppCore>> {
        Self::start_inner(opts, true)
    }

    fn start_inner(opts: CoreOptions, defer_library: bool) -> io::Result<Arc<AppCore>> {
        opts.paths.prepare()?;
        let (library, sync_report) = if defer_library {
            (Library::new_deferred(opts.paths.library_dir.clone())?, None)
        } else {
            let (lib, report) = Library::open_with_gc_dir(
                opts.paths.library_dir.clone(),
                Some(&opts.paths.cache_dir),
            )?;
            (lib, Some(report))
        };
        let settings = SettingsStore::load(opts.paths.settings_file.clone());
        if let Ok(engine) = &opts.engine {
            engine.configure_threads(settings.get().threads);
        }
        let player = Player::new(opts.events.clone(), opts.audio.clone());
        let core = Arc::new_cyclic(|weak: &Weak<AppCore>| {
            let (w1, w2, w3, w4, w5, w6) = (
                weak.clone(),
                weak.clone(),
                weak.clone(),
                weak.clone(),
                weak.clone(),
                weak.clone(),
            );
            let splits = Worker::start(
                "splitsound-split",
                move |job: SplitJob, token: &CancelToken| {
                    if let Some(c) = w1.upgrade() {
                        c.run_split(job, token);
                    }
                },
                move |key, _msg| {
                    if let Some(c) = w2.upgrade() {
                        if let Ok(dir) = c.library.dir(&key) {
                            let _ = fs::remove_dir_all(dir.join("stems.partial"));
                        }
                        c.fail_split(
                            &key,
                            "Something went wrong while splitting this song. Please try again.",
                        );
                    }
                },
            );
            let scans = Worker::start(
                "splitsound-scan",
                move |id: String, token: &CancelToken| {
                    if let Some(c) = w3.upgrade() {
                        c.run_scan(&id, token);
                    }
                },
                move |key, _msg| {
                    if let Some(c) = w4.upgrade() {
                        c.set_analysis(&key, AnalysisStatus::Failed, None);
                    }
                },
            );
            let downloads = Worker::start(
                "splitsound-download",
                move |job: DownloadJob, token: &CancelToken| {
                    if let Some(c) = w5.upgrade() {
                        c.run_download(job, token);
                    }
                },
                move |_key, msg| {
                    log::error!("model download panicked: {msg}");
                    if let Some(c) = w6.upgrade() {
                        c.models_changed();
                    }
                },
            );
            AppCore {
                paths: opts.paths,
                engine: opts.engine,
                events: opts.events,
                library,
                player,
                settings,
                imports: Mutex::new(()),
                splits,
                split_actions: Mutex::new(()),
                scans,
                exports: Mutex::new(()),
                active_exports: TaskSet::default(),
                default_export_dir: opts.default_export_dir,
                drag_prepare: Mutex::new(()),
                session_locks: SessionLocks::default(),
                removing: Mutex::new(HashSet::new()),
                downloads,
                download_state: Mutex::new(DownloadState::default()),
                active_downloads: TaskSet::default(),
                handed_out: Mutex::new(HashSet::new()),
                version: opts.version,
            }
        });
        if let Some(report) = sync_report {
            for id in &report.repaired {
                log::info!("library: repaired session {id} interrupted by a previous exit");
            }
            for id in report.pending_scans {
                core.scans.push(id);
            }
            let core_bg = Arc::clone(&core);
            let _ = std::thread::Builder::new()
                .name("splitsound-drag-gc".into())
                .spawn(move || core_bg.prune_drag_copies());
        } else {
            let core_bg = Arc::clone(&core);
            let _ = std::thread::Builder::new()
                .name("splitsound-library-init".into())
                .spawn(
                    move || match core_bg.library.hydrate(Some(&core_bg.paths.cache_dir)) {
                        Ok(report) => {
                            for id in &report.repaired {
                                log::info!(
                                    "library: repaired session {id} interrupted by a previous exit"
                                );
                            }
                            for id in report.pending_scans {
                                core_bg.scans.push(id);
                            }
                            core_bg.library_changed();
                            core_bg.prune_drag_copies();
                        }
                        Err(e) => log::error!("library: background hydration failed: {e}"),
                    },
                );
        }
        Ok(core)
    }

    /// Cancels background work and waits a moment for it to stop. Called on
    /// exit. Everything is cancelled before anything is waited for, because
    /// one job can be waiting for another (a split for a download).
    pub fn shutdown(&self) {
        self.shutdown_within(SHUTDOWN_WAIT);
    }

    fn shutdown_within(&self, wait: Duration) {
        self.downloads.signal_shutdown();
        self.splits.signal_shutdown();
        self.scans.signal_shutdown();
        self.active_exports.close();
        let deadline = Instant::now() + wait;
        self.downloads.shutdown_by(deadline);
        self.splits.shutdown_by(deadline);
        self.scans.shutdown_by(deadline);
        if !self.active_exports.wait_until_idle(deadline) {
            log::warn!("an export did not stop in time; leaving it behind");
        }
        if let Ok(engine) = &self.engine {
            engine.unload_models();
        }
        let _ = self.player.unload();
    }

    /// True while a split is queued or running, or an export is running:
    /// work the user would lose by quitting.
    pub fn has_active_work(&self) -> bool {
        self.splits.is_busy() || self.active_exports.is_busy()
    }

    /// Whether the app may restart for an update now. `stop_work` means that
    /// the user agreed to lose the work in progress.
    pub fn check_restart(&self, stop_work: bool) -> IpcResult<()> {
        if self.has_active_work() && !stop_work {
            return Err(IpcError::busy(
                "A split or an export is still running. Update when it has finished, or cancel it first.",
            ));
        }
        Ok(())
    }

    fn engine(&self) -> IpcResult<&dyn Engine> {
        self.engine.as_deref().map_err(|error| error.clone().into())
    }

    fn emit(&self, e: AppEvent) {
        self.events.emit(e);
    }

    fn session_changed(&self, s: &Session) {
        self.emit(AppEvent::SessionUpdated(s.clone()));
    }

    fn library_changed(&self) {
        self.emit(AppEvent::LibraryChanged(self.library.summaries()));
    }

    fn remember(&self, p: &Path) {
        if let Ok(c) = dunce_canonicalize(p) {
            lock(&self.handed_out).insert(c);
        }
    }

    /* -------------------------------------------------------------- */
    /* Library                                                         */
    /* -------------------------------------------------------------- */

    pub fn list_sessions(&self) -> Vec<SessionSummary> {
        self.library.summaries()
    }

    pub fn get_session(&self, id: &str) -> IpcResult<Session> {
        self.library.get(id)
    }

    /// Decodes a file into a new session and queues its instrument scan.
    pub fn import_track(&self, path: &str) -> IpcResult<Session> {
        let engine = self.engine()?;
        let input = validate_input_file(path, MAX_IMPORT_BYTES)?;
        let _import = lock(&self.imports);
        let size = fs::metadata(&input).map(|m| m.len()).unwrap_or(0);
        let id = util::new_session_id();
        let staging = self.library.staging_dir(&id)?;
        fs::create_dir_all(&staging).map_err(|e| IpcError::io("import the song", &e))?;
        let result = (|| {
            let mix_wav = staging.join("mix.wav");
            let decoded = engine.decode(&input, &mix_wav, &CancelToken::new())?;
            if engine.name() == "core" {
                let _ = crate::audio::peaks::cached_peak_bytes(&staging, &mix_wav, "mix", 960);
            }
            let mut has_artwork = false;
            if let Some(bytes) = decoded.artwork.as_deref()
                && let Some(kind) = artwork::sniff(bytes)
            {
                // Persist only the 128x128 thumbnail (~5 KiB) when encoding
                // succeeds; fall back to the raw cover bytes only on decode failure.
                if let Some(thumb) = artwork::make_thumbnail(bytes) {
                    has_artwork =
                        util::write_atomic(&staging.join("artwork-thumb.jpg"), &thumb).is_ok();
                } else {
                    let p = staging.join(format!("artwork.{}", kind.extension()));
                    has_artwork = util::write_atomic(&p, bytes).is_ok();
                }
            }
            let file_name = input
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut track = decoded.info;
            track.path = path_string(&input);
            track.title = clean_tag(&track.title);
            if track.title.is_empty() {
                track.title = input
                    .file_stem()
                    .map(|n| clean_tag(&n.to_string_lossy()))
                    .unwrap_or_default();
            }
            if track.title.is_empty() {
                track.title = "Untitled".into();
            }
            track.artist = track
                .artist
                .as_deref()
                .map(clean_tag)
                .filter(|s| !s.is_empty());
            track.album = track
                .album
                .as_deref()
                .map(clean_tag)
                .filter(|s| !s.is_empty());
            track.codec = clean_tag(&track.codec);
            track.file_name = file_name;
            track.file_size_bytes = size;
            track.has_artwork = has_artwork;
            let session = Session {
                id: id.clone(),
                created_at: now_iso8601(),
                track,
                status: SessionStatus::Imported,
                analysis: AnalysisStatus::Pending,
                detections: Vec::new(),
                suggested_mode: SplitMode::Band,
                split: None,
                stems: Vec::new(),
                error: None,
            };
            self.library.insert(session.clone(), &staging)?;
            Ok(session)
        })();
        match result {
            Ok(session) => {
                self.session_changed(&session);
                self.library_changed();
                self.scans.push(session.id.clone());
                Ok(session)
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&staging);
                Err(e)
            }
        }
    }

    pub fn delete_session(&self, id: &str) -> IpcResult<()> {
        self.library.get(id)?;
        self.remove_session(id)?;
        self.library_changed();
        Ok(())
    }

    fn mark_removing(&self, id: &str) -> IpcResult<RemovingGuard<'_>> {
        if !lock(&self.removing).insert(id.to_string()) {
            return Err(being_removed());
        }
        Ok(RemovingGuard {
            set: &self.removing,
            id: id.to_string(),
        })
    }

    fn remove_session(&self, id: &str) -> IpcResult<()> {
        self.remove_session_within(id, REMOVE_WAIT)
    }

    /// Removes a session, giving its jobs up to `wait` each to stop.
    fn remove_session_within(&self, id: &str, wait: Duration) -> IpcResult<()> {
        // Only marking the session and cancelling its jobs needs
        // `split_actions`: `start_split` refuses a session that is marked, so
        // other songs can be split and cancelled during the wait below.
        let removing = {
            let _action = lock(&self.split_actions);
            let removing = self.mark_removing(id)?;
            self.scans.cancel(id);
            if let Cancelled::Queued(_) = self.splits.cancel(id) {
                self.restore_after_cancel(id);
            }
            removing
        };
        let result = self.remove_cancelled_session(id, wait);
        drop(removing);
        if result.is_err()
            && let Ok(s) = self.library.get(id)
            && s.analysis == AnalysisStatus::Pending
        {
            // The song stays, so the scan that was cancelled is still due.
            self.scans.push(id.to_string());
        }
        result
    }

    fn remove_cancelled_session(&self, id: &str, wait: Duration) -> IpcResult<()> {
        if !self.splits.wait_until_stopped(id, wait) || !self.scans.wait_until_stopped(id, wait) {
            return Err(IpcError::busy(
                "This song is still being processed. Try again shortly.",
            ));
        }
        // Wait for any in-flight readers (`get_peaks`, `get_artwork`,
        // `playback_load`, `prepare_drag`, `export_stems`) to drop all file
        // handles and memory mappings for this session, and prevent new ones
        // from opening while we unload and remove the folder. Lock order:
        // `session_lock` -> `handed_out` (never takes
        // `drag_prepare`, and disk cleanup of `drag_dir/<id>` runs unlocked
        // afterwards so a Windows retry never stalls unrelated drags).
        let session_lock = self.session_locks.get(id);
        let _write = write_lock(&session_lock);
        self.player.unload_if(id)?;
        self.library.remove(id)?;
        self.revoke_drag_paths_for(id);
        drop(_write);
        self.session_locks.forget(id);
        self.remove_drag_dir_files(id);
        Ok(())
    }

    pub fn clear_library(&self) -> IpcResult<()> {
        let mut first_err = None;
        for id in self.library.ids() {
            if let Err(e) = self.remove_session(&id) {
                first_err.get_or_insert(e);
            }
        }
        self.library_changed();
        first_err.map_or(Ok(()), Err)
    }

    pub fn get_artwork(&self, id: &str) -> IpcResult<Option<String>> {
        let session_lock = self.session_locks.get(id);
        let _read = read_lock(&session_lock);
        let s = self.library.get(id)?;
        if !s.track.has_artwork {
            return Ok(None);
        }
        let dir = self.library.dir(id)?;
        let thumb_path = dir.join("artwork-thumb.jpg");
        if thumb_path.is_file()
            && let Ok(bytes) = util::read_bounded(&thumb_path, artwork::MAX_ARTWORK_BYTES as u64)
            && let Some(url) = artwork::data_url(&bytes)
        {
            return Ok(Some(url));
        }
        for ext in ["png", "jpg"] {
            let p = dir.join(format!("artwork.{ext}"));
            if p.is_file() {
                let bytes = util::read_bounded(&p, artwork::MAX_ARTWORK_BYTES as u64)
                    .map_err(|e| IpcError::io("read the cover art", &e))?;
                if let Some(thumb) = artwork::make_thumbnail(&bytes)
                    && util::write_atomic(&thumb_path, &thumb).is_ok()
                {
                    let _ = util::remove_file_retry(&p);
                    if let Some(url) = artwork::data_url(&thumb) {
                        return Ok(Some(url));
                    }
                }
                return Ok(artwork::data_url(&bytes));
            }
        }
        Ok(None)
    }

    fn resolve_peak_source(
        s: &Session,
        dir: &Path,
        source: SourceId,
    ) -> IpcResult<(&'static str, PathBuf)> {
        match source.stem() {
            None => Ok(("mix", dir.join("mix.wav"))),
            Some(stem) => {
                if !s.stems.iter().any(|x| x.id == stem) {
                    return Err(IpcError::not_found("This song doesn't have that stem."));
                }
                Ok((stem.as_str(), stem_path(dir, stem)))
            }
        }
    }

    fn peak_bytes_for(
        engine: &dyn Engine,
        dir: &Path,
        source_key: &str,
        wav_path: &Path,
        buckets: u32,
    ) -> IpcResult<Vec<u8>> {
        if engine.name() == "core" {
            crate::audio::peaks::cached_peak_bytes(dir, wav_path, source_key, buckets).map_err(
                |e| {
                    log::warn!("peaks of {}: {e}", wav_path.display());
                    IpcError::io("read the audio waveform", &e)
                },
            )
        } else {
            let peaks = engine.peaks(wav_path, buckets)?;
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD
                .decode(&peaks.data)
                .map_err(|e| IpcError::internal(format!("bad mock peaks: {e}")))
        }
    }

    pub fn get_peaks(&self, id: &str, source: SourceId, buckets: u32) -> IpcResult<Peaks> {
        if buckets == 0 || buckets > MAX_BUCKETS {
            return Err(IpcError::internal(format!(
                "The waveform needs between 1 and {MAX_BUCKETS} buckets."
            )));
        }
        let session_lock = self.session_locks.get(id);
        let _read = read_lock(&session_lock);
        let s = self.library.get(id)?;
        let dir = self.library.dir(id)?;
        let (key, path) = Self::resolve_peak_source(&s, &dir, source)?;
        let engine = self.engine()?;
        let bytes = Self::peak_bytes_for(engine, &dir, key, &path, buckets)?;
        Ok(crate::audio::peaks::peaks_from_bytes(buckets, &bytes))
    }

    /// Computes or reads cached waveform peaks for multiple sources of one
    /// session in parallel and packs them into one binary frame:
    /// `[count: u8]` + per source `[id_len: u8][id_utf8][buckets: u32 LE][2 * buckets i8]`.
    pub fn get_session_peaks_binary(
        &self,
        id: &str,
        sources: &[SourceId],
        buckets: u32,
    ) -> IpcResult<Vec<u8>> {
        if buckets == 0 || buckets > MAX_BUCKETS {
            return Err(IpcError::internal(format!(
                "The waveform needs between 1 and {MAX_BUCKETS} buckets."
            )));
        }
        if sources.is_empty() || sources.len() > 8 {
            return Err(IpcError::internal(
                "Between 1 and 8 waveform sources are supported per batch.",
            ));
        }
        let session_lock = self.session_locks.get(id);
        let _read = read_lock(&session_lock);
        let s = self.library.get(id)?;
        let dir = self.library.dir(id)?;
        let engine = self.engine()?;
        let mut resolved = Vec::with_capacity(sources.len());
        for &src in sources {
            resolved.push(Self::resolve_peak_source(&s, &dir, src)?);
        }
        let chunk_vecs: Vec<IpcResult<Vec<u8>>> = if resolved.len() == 1 {
            let (key, path) = &resolved[0];
            vec![Self::peak_bytes_for(engine, &dir, key, path, buckets)]
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = resolved
                    .iter()
                    .map(|(key, path)| {
                        scope.spawn(|| Self::peak_bytes_for(engine, &dir, key, path, buckets))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err(IpcError::internal("peak worker failed")))
                    })
                    .collect()
            })
        };
        let total_bytes: usize = 1 + resolved
            .iter()
            .zip(&chunk_vecs)
            .map(|((k, _), _)| 1 + k.len() + 4 + buckets as usize * 2)
            .sum::<usize>();
        let mut out = Vec::with_capacity(total_bytes);
        out.push(resolved.len() as u8);
        for ((key, _), bytes_res) in resolved.iter().zip(chunk_vecs) {
            let bytes = bytes_res?;
            out.push(key.len() as u8);
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&buckets.to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        Ok(out)
    }

    /* -------------------------------------------------------------- */
    /* Instrument scan                                                 */
    /* -------------------------------------------------------------- */

    fn set_analysis(
        &self,
        id: &str,
        status: AnalysisStatus,
        result: Option<crate::engine::ScanResult>,
    ) {
        let r = self.library.settle(id, |s, _| {
            s.analysis = status;
            if let Some(r) = result {
                s.detections = r.detections;
                s.suggested_mode = r.suggested_mode;
            }
        });
        if let Ok((s, _)) = r {
            self.session_changed(&s);
        }
    }

    fn run_scan(&self, id: &str, cancel: &CancelToken) {
        let Ok(dir) = self.library.dir(id) else {
            return;
        };
        // A scan can be queued again while an earlier one is winding down, so
        // the first to finish settles it.
        if !self
            .library
            .get(id)
            .is_ok_and(|s| s.analysis == AnalysisStatus::Pending)
        {
            return;
        }
        let scan = (|| -> IpcResult<Option<crate::engine::ScanResult>> {
            let engine = self.engine()?;
            let mix = dir.join("mix.wav");
            let started = Instant::now();
            let outcome = match engine.scan_instruments(&mix, cancel)? {
                ScanOutcome::Done(report) => ScanOutcome::Done(report),
                ScanOutcome::MissingModels(ids) => {
                    let models = engine.list_models();
                    // Automatic previews can only request known unrestricted models.
                    if ids.is_empty()
                        || !ids.iter().all(|id| {
                            models
                                .iter()
                                .any(|model| model.id == *id && !model.restricted)
                        })
                    {
                        return Ok(None);
                    }
                    let download = self.begin_download(&ids, cancel);
                    let downloaded = engine.download_models(
                        &ids,
                        false,
                        &mut |p| self.note_download_progress(&p),
                        download.token(),
                    );
                    drop(download);
                    self.models_changed();
                    if let Err(error) = downloaded {
                        if cancel.is_cancelled() {
                            return Err(error.into());
                        }
                        if error.is_cancelled() {
                            // The user doesn't want this download, so don't
                            // start it again for the next song in the queue.
                            for waiting in self.scans.take_pending() {
                                self.set_analysis(&waiting, AnalysisStatus::Unavailable, None);
                            }
                        }
                        log::info!("instrument preview models for {id} are unavailable: {error}");
                        return Ok(None);
                    }
                    self.rescan_unavailable();
                    engine.scan_instruments(&mix, cancel)?
                }
            };
            match outcome {
                ScanOutcome::Done(report) => {
                    log::info!(
                        "instrument scan for {id}: {} detections in {:.2}s",
                        report.detections.len(),
                        started.elapsed().as_secs_f64()
                    );
                    Ok(Some(report))
                }
                ScanOutcome::MissingModels(_) => Ok(None),
            }
        })();
        match scan {
            Ok(Some(report)) => self.set_analysis(id, AnalysisStatus::Done, Some(report)),
            Ok(None) => self.set_analysis(id, AnalysisStatus::Unavailable, None),
            Err(e) if e.code == ErrorCode::Cancelled => {}
            Err(e) if e.code == ErrorCode::ModelMissing => {
                self.set_analysis(id, AnalysisStatus::Unavailable, None);
            }
            Err(e) => {
                log::warn!("instrument scan of {id} failed: {e}");
                self.set_analysis(id, AnalysisStatus::Failed, None);
            }
        }
    }

    /// After models were installed, retry scans that had no tagger.
    fn rescan_unavailable(&self) {
        for id in self.library.ids() {
            if lock(&self.removing).contains(&id) {
                continue;
            }
            if let Ok(s) = self.library.get(&id)
                && s.analysis == AnalysisStatus::Unavailable
                && !self.scans.contains(&id)
            {
                self.set_analysis(&id, AnalysisStatus::Pending, None);
                let removing = lock(&self.removing);
                if !removing.contains(&id)
                    && self.library.contains(&id)
                    && !self.scans.contains(&id)
                {
                    self.scans.push(id);
                }
            }
        }
    }

    /* -------------------------------------------------------------- */
    /* Splitting                                                       */
    /* -------------------------------------------------------------- */

    fn models_with_progress(&self, mut models: Vec<ModelStatus>) -> Vec<ModelStatus> {
        let downloads = lock(&self.download_state);
        for m in &mut models {
            m.download_progress = if m.installed {
                None
            } else if let Some((fraction, _)) = downloads.received.get(&m.id) {
                Some(*fraction)
            } else if downloads.requested.contains(&m.id) {
                Some(0.0)
            } else {
                None
            };
        }
        models
    }

    pub fn estimate_split(&self, id: &str, options: SplitOptions) -> IpcResult<SplitEstimate> {
        let s = self.library.get(id)?;
        let plan = self.engine()?.plan_split(s.track.duration_sec, &options)?;
        let download_bytes = plan.missing().map(|m| m.download_bytes).sum();
        Ok(SplitEstimate {
            estimated_sec: plan.estimated_sec,
            models: self.models_with_progress(plan.models),
            download_bytes,
        })
    }

    /// Queues a split. Refuses (`terms_required`) if a restricted model would
    /// have to be downloaded and `accept_restricted` is false.
    pub fn start_split(
        &self,
        id: &str,
        options: SplitOptions,
        accept_restricted: bool,
    ) -> IpcResult<()> {
        let _action = lock(&self.split_actions);
        let s = self.library.get(id)?;
        if lock(&self.removing).contains(id) {
            return Err(being_removed());
        }
        // The session status is the source of truth: a finished job may
        // still be winding down in the worker after reporting `ready`.
        if matches!(s.status, SessionStatus::Queued | SessionStatus::Splitting) {
            return Err(IpcError::busy("This song is already being split."));
        }
        let plan = self.engine()?.plan_split(s.track.duration_sec, &options)?;
        let restricted: Vec<&ModelStatus> = plan.missing_restricted().collect();
        if !restricted.is_empty() && !accept_restricted {
            return Err(terms_required(&restricted));
        }
        let model_ids: Vec<String> = plan.models.iter().map(|m| m.id.clone()).collect();
        let (session, accepted) = self.library.update(id, |s, prev| {
            if matches!(s.status, SessionStatus::Queued | SessionStatus::Splitting) {
                return false;
            }
            *prev = if s.stems.is_empty() {
                None
            } else {
                s.split.clone()
            };
            s.status = SessionStatus::Queued;
            s.error = None;
            s.split = Some(SplitSummary {
                mode: options.mode,
                quality: options.quality,
                finished_at: now_iso8601(),
                elapsed_sec: 0.0,
                model_ids,
            });
            true
        })?;
        if !accepted {
            return Err(IpcError::busy("This song is already being split."));
        }
        self.session_changed(&session);
        self.library_changed();
        self.splits.push(SplitJob {
            session_id: id.to_string(),
            options,
            accept_restricted,
        });
        Ok(())
    }

    pub fn cancel_split(&self, id: &str) -> IpcResult<()> {
        let _action = lock(&self.split_actions);
        self.library.get(id)?;
        match self.splits.cancel(id) {
            Cancelled::Queued(_) => self.restore_after_cancel(id),
            Cancelled::Running => {}
            // `split_actions` is held, so a split about to be pushed can't be
            // mistaken for one that lost its job. The status is read only now
            // because the job may have finished a moment ago.
            Cancelled::Idle => {
                let s = self.library.get(id)?;
                if matches!(s.status, SessionStatus::Queued | SessionStatus::Splitting) {
                    log::warn!("session {id} had a split without a job; resetting it");
                    self.restore_after_cancel(id);
                }
            }
        }
        Ok(())
    }

    fn restore_after_cancel(&self, id: &str) {
        if let Ok((s, _)) = self.library.settle(id, |s, prev| {
            s.status = if s.stems.is_empty() {
                SessionStatus::Imported
            } else {
                SessionStatus::Ready
            };
            s.split = prev.take();
            s.error = None;
        }) {
            self.session_changed(&s);
            self.library_changed();
        }
    }

    /// Reports a failed split. A song that still has the stems of an earlier
    /// split goes back to `ready` with them.
    fn fail_split(&self, id: &str, message: &str) {
        let Ok(dir) = self.library.dir(id) else {
            return;
        };
        if let Ok((s, _)) = self.library.settle(id, |s, prev| {
            let has_stems =
                !s.stems.is_empty() && s.stems.iter().all(|st| stem_path(&dir, st.id).is_file());
            if has_stems {
                s.status = SessionStatus::Ready;
                s.split = prev.take();
            } else {
                s.status = SessionStatus::Failed;
                s.stems.clear();
                s.split = None;
                *prev = None;
            }
            s.error = Some(message.to_string());
        }) {
            self.session_changed(&s);
            self.library_changed();
        }
    }

    fn run_split(&self, job: SplitJob, cancel: &CancelToken) {
        let id = job.session_id.clone();
        let _awake = KeepAwake::start();
        let result = self.split_inner(&job, cancel);
        if let Ok(dir) = self.library.dir(&id) {
            let _ = fs::remove_dir_all(dir.join("stems.partial"));
        }
        match result {
            Ok(()) => {}
            Err(e) if e.code == ErrorCode::Cancelled || cancel.is_cancelled() => {
                self.restore_after_cancel(&id)
            }
            Err(e) => {
                log::warn!("split of {id} failed: {e}");
                self.fail_split(&id, &e.message);
            }
        }
    }

    fn split_inner(&self, job: &SplitJob, cancel: &CancelToken) -> IpcResult<()> {
        let id = job.session_id.as_str();
        let started = Instant::now();
        let (session, _) = self
            .library
            .update(id, |s, _| s.status = SessionStatus::Splitting)?;
        self.session_changed(&session);
        self.library_changed();
        let dir = self.library.dir(id)?;
        let engine = self.engine()?;
        let plan = engine.plan_split(session.track.duration_sec, &job.options)?;
        let missing: Vec<ModelStatus> = plan.missing().cloned().collect();
        let restricted: Vec<&ModelStatus> = missing.iter().filter(|m| m.restricted).collect();
        if !restricted.is_empty() && !job.accept_restricted {
            return Err(terms_required(&restricted));
        }

        let pre = u32::from(!missing.is_empty());
        let engine_steps = plan.step_count.max(1);
        let total_steps = pre + engine_steps + 1;
        let dl_bytes: u64 = missing.iter().map(|m| m.download_bytes).sum();
        let dl_share = if missing.is_empty() {
            0.0
        } else {
            let t = dl_bytes as f64 / 20e6;
            (t / (t + plan.estimated_sec.max(1.0))).clamp(0.05, 0.8)
        };
        let write_start = 0.98;
        let mut rep = Reporter::new(self, id, dl_share, plan.estimated_sec);

        // 1. Missing models.
        if !missing.is_empty() {
            rep.report(
                SplitStage::Downloading,
                0.0,
                "Downloading models",
                1,
                total_steps,
                true,
            );
            let ids: Vec<String> = missing.iter().map(|m| m.id.clone()).collect();
            let names: HashMap<&str, &str> = missing
                .iter()
                .map(|m| (m.id.as_str(), m.name.as_str()))
                .collect();
            let mut got: HashMap<String, u64> = HashMap::new();
            let download = self.begin_download(&ids, cancel);
            let res = engine.download_models(
                &ids,
                job.accept_restricted,
                &mut |p| {
                    self.note_download_progress(&p);
                    got.insert(p.model_id.clone(), p.received_bytes);
                    let sum: u64 = got.values().sum();
                    let frac = dl_share * (sum as f64 / dl_bytes.max(1) as f64).min(1.0);
                    let name = names.get(p.model_id.as_str()).copied().unwrap_or("models");
                    rep.report(
                        SplitStage::Downloading,
                        frac,
                        &format!("Downloading {name}"),
                        1,
                        total_steps,
                        false,
                    );
                },
                download.token(),
            );
            drop(download);
            self.models_changed();
            res?;
            self.rescan_unavailable();
        }

        // 2. Separation into a scratch folder.
        let partial = dir.join("stems.partial");
        let _ = fs::remove_dir_all(&partial);
        fs::create_dir_all(&partial).map_err(|e| IpcError::io("prepare the stems folder", &e))?;
        let req = SplitRequest {
            mix: dir.join("mix.wav"),
            out_dir: partial.clone(),
            options: job.options,
            accept_restricted: job.accept_restricted,
        };
        rep.report(
            SplitStage::Preparing,
            dl_share,
            "Preparing",
            pre + 1,
            total_steps,
            true,
        );
        let output = engine.split(
            &req,
            &mut |p: EngineProgress| {
                let f = dl_share + (write_start - dl_share) * p.fraction.clamp(0.0, 1.0);
                rep.report(
                    p.stage,
                    f,
                    &p.label,
                    pre + p.step.clamp(1, engine_steps),
                    total_steps,
                    false,
                );
            },
            cancel,
        )?;
        let stems = job.options.mode.stems();
        if output.stems.len() != stems.len()
            || !output.stems.iter().zip(stems).all(|((stem, _), expected)| {
                stem == expected && partial.join(format!("{}.wav", stem.as_str())).is_file()
            })
        {
            return Err(IpcError::internal(
                "The separation finished without producing every stem. Please try again.",
            ));
        }
        validate_staged_stems(&dir, &partial, stems)?;
        if cancel.is_cancelled() {
            return Err(IpcError::cancelled());
        }

        // 3. Swap the measured stems in.
        rep.report(
            SplitStage::Writing,
            write_start,
            "Saving",
            total_steps,
            total_steps,
            true,
        );
        // Serialize against in-flight stem readers (`get_peaks`, `prepare_drag`,
        // `export_stems`, `playback_load`) and synchronously drop any existing
        // stem mappings from the player before renaming `stems/`. Lock order:
        // `session_lock` -> `handed_out` (never takes
        // `drag_prepare`, so unrelated sessions can drag concurrently).
        let session = {
            let session_lock = self.session_locks.get(id);
            let _write = write_lock(&session_lock);
            if cancel.is_cancelled() {
                return Err(IpcError::cancelled());
            }
            // A first split has no existing stem mappings to release. Keep the
            // original playing while the new files and metadata are installed.
            let needs_detach = !session.stems.is_empty() || dir.join("stems").exists();
            let detached = if needs_detach {
                self.player.detach(id)?
            } else {
                false
            };
            let swapped = swap_stems(&dir);
            if let Err(e) = swapped {
                if detached {
                    self.player.reattach(&session, &dir);
                }
                return Err(IpcError::io("save the stems", &e));
            }
            let mut precomputed_peaks: Vec<(StemId, Vec<u8>)> = Vec::new();
            let infos: Vec<StemInfo> = output
                .stems
                .into_iter()
                .map(|(st, a)| {
                    if let Some(pk) = a.peaks_960 {
                        precomputed_peaks.push((st, pk));
                    }
                    StemInfo {
                        id: st,
                        path: path_string(&stem_path(&dir, st)),
                        present: a.present,
                        active_fraction: a.active_fraction,
                        peak_db: a.peak_db,
                        rms_db: a.rms_db,
                        activity: a.activity,
                        contains: a.contains,
                    }
                })
                .collect();
            // Clear stale stem peaks and publish precomputed 960-bucket stem
            // peaks before computing `dir_size` and committing session metadata.
            if let Ok(rd) = fs::read_dir(dir.join("peaks")) {
                for entry in rd.flatten() {
                    if let Some(name) = entry.file_name().to_str()
                        && !name.starts_with("mix-")
                    {
                        let _ = util::remove_file_retry(&entry.path());
                    }
                }
            }
            for (st, pk) in &precomputed_peaks {
                crate::audio::peaks::write_peak_cache(
                    &dir,
                    &stem_path(&dir, *st),
                    st.as_str(),
                    960,
                    pk,
                );
            }
            // Exclude `stems.old` from the committed size calculation (it is
            // dropped right after the metadata write succeeds).
            let old = dir.join("stems.old");
            let old_size = if old.exists() {
                util::dir_size(&old)
            } else {
                0
            };
            let final_size = util::dir_size(&dir).saturating_sub(old_size);
            let elapsed = started.elapsed().as_secs_f64();
            let committed = self.library.update_with_size(id, final_size, |s, prev| {
                s.status = SessionStatus::Ready;
                s.stems = infos;
                s.split = Some(SplitSummary {
                    mode: job.options.mode,
                    quality: job.options.quality,
                    finished_at: now_iso8601(),
                    elapsed_sec: (elapsed * 10.0).round() / 10.0,
                    model_ids: output.model_ids.clone(),
                });
                *prev = None;
                s.error = None;
            });
            let (session, _) = match committed {
                Ok(committed) => committed,
                Err(e) => {
                    let restored = crate::library::rollback_stems(&dir, !session.stems.is_empty());
                    if let Err(rollback) = restored {
                        log::error!("couldn't restore stems for {id}: {rollback}");
                    }
                    if detached {
                        self.player.reattach(&session, &dir);
                    }
                    return Err(e);
                }
            };
            // Only after commit succeeds: revoke prior-generation drag copies
            // while still holding `session_lock`. The files stay on disk
            // until they age past `DRAG_STALE_AFTER` so DAWs referencing
            // dragged stems by path are not broken and commit never stalls on
            // a Windows file lock.
            self.revoke_drag_paths_for(id);
            self.player.reattach(&session, &dir);
            session
        };
        let old = dir.join("stems.old");
        if old.exists() {
            let trash = self
                .paths
                .cache_dir
                .join(format!(".stems-trash-{}", &util::new_session_id()[..8]));
            match util::rename_retry(&old, &trash) {
                Ok(()) => {
                    let _ = std::thread::Builder::new()
                        .name("splitsound-stems-gc".into())
                        .spawn(move || {
                            let _ = util::remove_dir_all_retry(&trash);
                        });
                }
                Err(_) => {
                    if let Err(e) = util::remove_dir_all_retry(&old)
                        && e.kind() != io::ErrorKind::NotFound
                    {
                        log::warn!("couldn't remove old stems in {}: {e}", dir.display());
                    }
                }
            }
        }
        rep.report(
            SplitStage::Writing,
            1.0,
            "Done",
            total_steps,
            total_steps,
            true,
        );
        self.session_changed(&session);
        self.library_changed();
        Ok(())
    }

    /* -------------------------------------------------------------- */
    /* Playback                                                        */
    /* -------------------------------------------------------------- */

    pub fn playback_load(&self, id: &str) -> IpcResult<PlaybackState> {
        let session_lock = self.session_locks.get(id);
        let _read = read_lock(&session_lock);
        let s = self.library.get(id)?;
        let dir = self.library.dir(id)?;
        self.player.load(&s, &dir)
    }

    /* -------------------------------------------------------------- */
    /* Export and drag-out                                             */
    /* -------------------------------------------------------------- */

    fn checked_stems(s: &Session, ids: &[StemId]) -> IpcResult<Vec<StemId>> {
        if s.stems.is_empty() {
            return Err(IpcError::not_found("This song hasn't been split yet."));
        }
        let mut out = Vec::new();
        for id in ids {
            if !s.stems.iter().any(|x| x.id == *id) {
                return Err(IpcError::not_found("This song doesn't have that stem."));
            }
            if !out.contains(id) {
                out.push(*id);
            }
        }
        Ok(out)
    }

    /// True for the default export folder and nothing else, however the path
    /// is spelled. It is the one folder that can be exported to without having
    /// been picked, because it was chosen by the app and not by the webview.
    pub fn is_default_export_dir(&self, path: &Path) -> bool {
        let Some(default) = &self.default_export_dir else {
            return false;
        };
        path == default
            || matches!(
                (dunce_canonicalize(path), dunce_canonicalize(default)),
                (Ok(a), Ok(b)) if a == b
            )
    }

    /// Creates the default export folder if `path` is that folder and it is
    /// missing. Returns whether it did.
    fn create_default_export_dir(&self, path: &Path) -> IpcResult<bool> {
        if path.exists() || !self.is_default_export_dir(path) {
            return Ok(false);
        }
        fs::create_dir(path).map_err(|e| IpcError::io("create the export folder", &e))?;
        Ok(true)
    }

    /// Cancels the running export and any that wait for it.
    /// Registers an export, so that `cancel_export` reaches it from now on.
    /// Hold on to the result until the export has ended.
    pub fn begin_export(&self) -> Task<'_> {
        self.active_exports.enter(&CancelToken::new())
    }

    pub fn cancel_export(&self) {
        self.active_exports.cancel_all();
    }

    /// Writes stems, and optionally a mixdown, to a folder. If that fails or
    /// is cancelled, nothing the export made is left behind.
    pub fn export_stems(
        &self,
        id: &str,
        options: ExportOptions,
        cancel: &CancelToken,
    ) -> IpcResult<ExportResult> {
        let engine = self.engine()?;
        // Lock order: `exports` -> `session_lock`.
        let _export = lock(&self.exports);
        let session_lock = self.session_locks.get(id);
        let _read = read_lock(&session_lock);
        let s = self.library.get(id)?;
        let stems = Self::checked_stems(&s, &options.stem_ids)?;
        if stems.is_empty() && !options.include_mixdown {
            return Err(IpcError::internal("Choose at least one stem to export."));
        }
        if cancel.is_cancelled() {
            return Err(IpcError::cancelled());
        }
        let d = &options.destination_dir;
        if d.is_empty() || d.contains('\0') || !Path::new(d).is_absolute() {
            return Err(IpcError::new(
                ErrorCode::FileNotFound,
                "That folder doesn't exist.",
            ));
        }
        let created = self.create_default_export_dir(Path::new(d))?;
        let dest = dunce_canonicalize(Path::new(d))
            .ok()
            .filter(|p| p.is_dir())
            .ok_or_else(|| IpcError::new(ErrorCode::FileNotFound, "That folder doesn't exist."))?;
        let files = match self.export_files(engine, &s, &stems, &options, &dest, cancel) {
            Ok(files) => files,
            Err(e) => {
                if created {
                    // Fails, as it should, if something else is in there by now.
                    let _ = fs::remove_dir(&dest);
                }
                return Err(e);
            }
        };
        self.remember(&dest);
        for f in &files {
            self.remember(f);
        }
        let dest_s = path_string(&dest);
        if let Err(e) = self.settings.update(SettingsPatch {
            export_dir: Some(Some(dest_s.clone())),
            ..Default::default()
        }) {
            log::warn!("couldn't remember the export folder: {}", e.message);
        }
        Ok(ExportResult {
            destination_dir: dest_s,
            files: files.iter().map(|f| path_string(f)).collect(),
        })
    }

    /// Picks free names in `dest` and has the engine write the files.
    fn export_files(
        &self,
        engine: &dyn Engine,
        s: &Session,
        stems: &[StemId],
        options: &ExportOptions,
        dest: &Path,
        cancel: &CancelToken,
    ) -> IpcResult<Vec<PathBuf>> {
        let id = s.id.as_str();
        let dir = self.library.dir(id)?;
        let title = sanitize_file_stem(&s.track.title);
        let ext = options.format.extension();
        let mut taken: Vec<PathBuf> = Vec::new();
        let mut items = Vec::new();
        for st in stems {
            let p = unique_path(
                dest,
                &format!("{title} ({})", st.display_name()),
                ext,
                &taken,
            )
            .map_err(|e| IpcError::io("choose an export file name", &e))?;
            taken.push(p.clone());
            items.push(ExportItem {
                sources: vec![(stem_path(&dir, *st), 1.0)],
                dest: p,
            });
        }
        if options.include_mixdown {
            // Without a selection, the mixdown is the whole song as heard.
            let mixed: Vec<StemId> = if stems.is_empty() {
                s.stems.iter().map(|st| st.id).collect()
            } else {
                stems.to_vec()
            };
            let (gains, master) = self
                .player
                .mixdown_gains(id)
                .unwrap_or_else(|| (mixed.iter().map(|s| (*s, 1.0)).collect(), 1.0));
            let sources = mixed
                .iter()
                .map(|st| {
                    let g = gains.iter().find(|(s, _)| s == st).map_or(1.0, |(_, g)| *g);
                    (stem_path(&dir, *st), g * master)
                })
                .collect();
            let p = unique_path(dest, &format!("{title} (Mix)"), ext, &taken)
                .map_err(|e| IpcError::io("choose an export file name", &e))?;
            items.push(ExportItem { sources, dest: p });
        }
        let files = engine.export(
            &ExportJob {
                format: options.format,
                items,
            },
            cancel,
        )?;
        if cancel.is_cancelled() {
            // Cancelled just as the last file was finished.
            discard_exported(&files);
            return Err(IpcError::cancelled());
        }
        Ok(files)
    }

    /// Revokes `handed_out` authorization for all drag paths under session `id`
    /// without removing files on disk.
    fn revoke_drag_paths_for(&self, id: &str) {
        let drag = self.paths.drag_dir.join(id);
        let canon = dunce_canonicalize(&drag).ok().or_else(|| {
            dunce_canonicalize(&self.paths.drag_dir)
                .ok()
                .map(|root| root.join(id))
        });
        lock(&self.handed_out)
            .retain(|p| !p.starts_with(&drag) && canon.as_ref().is_none_or(|c| !p.starts_with(c)));
    }

    /// Removes one deleted session's drag-out directory on disk. Called after
    /// releasing locks so Windows sharing retries never stall unrelated drags.
    fn remove_drag_dir_files(&self, id: &str) {
        let drag = self.paths.drag_dir.join(id);
        if let Err(e) = util::remove_dir_all_retry(&drag)
            && e.kind() != io::ErrorKind::NotFound
        {
            log::warn!("couldn't remove drag files in {}: {e}", drag.display());
        }
    }

    /// Deletes the subdirectories of `dir` that were last used more than
    /// [`DRAG_STALE_AFTER`] ago, except `keep`. Never touches files or
    /// symlinks. Caller must hold `self.drag_prepare`.
    fn prune_stale_drag_dirs(&self, dir: &Path, keep: &str, now: SystemTime) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for entry in rd.flatten() {
            if entry.file_name().as_os_str() != keep
                && entry.file_type().is_ok_and(|t| t.is_dir())
                && is_dir_tree_stale(&entry.path(), now, DRAG_STALE_AFTER)
            {
                self.delete_drag_dir(&entry.path());
            }
        }
    }

    /// Deletes a folder of drag copies and forgets the paths in it that are
    /// gone. Caller must hold `self.drag_prepare`.
    fn delete_drag_dir(&self, path: &Path) {
        let canon = dunce_canonicalize(path).ok();
        // Never retry here: if a DAW holds an open handle on Windows, skip
        // it immediately instead of blocking `drag_prepare` for a second.
        let _ = fs::remove_dir_all(path);
        let candidates: Vec<PathBuf> = {
            let handed = lock(&self.handed_out);
            handed
                .iter()
                .filter(|p| p.starts_with(path) || canon.as_ref().is_some_and(|c| p.starts_with(c)))
                .cloned()
                .collect()
        };
        let missing: Vec<PathBuf> = candidates.into_iter().filter(|p| !p.exists()).collect();
        if !missing.is_empty() {
            let mut handed = lock(&self.handed_out);
            for p in &missing {
                handed.remove(p);
            }
        }
    }

    /// Deletes drag copies of songs that no longer exist, and those not
    /// dragged for [`DRAG_STALE_AFTER`]. Runs once at start, in the
    /// background, after the library has been loaded.
    fn prune_drag_copies(&self) {
        let now = SystemTime::now();
        let old = self.paths.old_drag_dir();
        for root in [&self.paths.drag_dir, &old] {
            let Ok(rd) = fs::read_dir(root) else {
                continue;
            };
            for entry in rd.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                // Taken for one song at a time, so a drag never waits long.
                let _prepare = lock(&self.drag_prepare);
                // The folder counts too: a song that couldn't be read this
                // time may be fine the next.
                let gone = util::is_valid_session_id(&name)
                    && !self.library.contains(&name)
                    && !self.paths.library_dir.join(&name).exists();
                if gone || is_dir_tree_stale(&entry.path(), now, DRAG_STALE_AFTER) {
                    self.delete_drag_dir(&entry.path());
                } else {
                    self.prune_stale_drag_dirs(&entry.path(), "", now);
                }
            }
        }
        // Only succeeds once it is empty.
        let _ = fs::remove_dir(&old);
    }

    /// Makes "Song title (Vocals).wav" copies in the drag folder.
    pub fn prepare_drag(&self, id: &str, stem_ids: &[StemId]) -> IpcResult<Vec<String>> {
        // Lock order: `session_lock` -> `drag_prepare` -> `handed_out`.
        // Taking `session_lock` before `drag_prepare` ensures a drag waiting on
        // this session's re-split does not block drags for unrelated sessions.
        let session_lock = self.session_locks.get(id);
        let _read = read_lock(&session_lock);
        let _prepare = lock(&self.drag_prepare);
        let s = self.library.get(id)?;
        let dir = self.library.dir(id)?;
        let stems = Self::checked_stems(&s, stem_ids)?;
        fs::create_dir_all(&self.paths.drag_dir)
            .map_err(|e| IpcError::io("prepare the files", &e))?;
        let now = SystemTime::now();
        self.prune_stale_drag_dirs(&self.paths.drag_dir, id, now);
        let session_drag = self.paths.drag_dir.join(id);
        let gen_name = drag_generation(&s);
        let drag = session_drag.join(&gen_name);
        fs::create_dir_all(&drag).map_err(|e| IpcError::io("prepare the files", &e))?;
        // Copies of earlier splits, once nobody has used them for a while.
        self.prune_stale_drag_dirs(&session_drag, &gen_name, now);
        let title = sanitize_file_stem(&s.track.title);
        let mut out = Vec::with_capacity(stems.len());
        for st in &stems {
            let src = stem_path(&dir, *st);
            let name = format!("{title} ({}).wav", st.display_name());
            let target = drag.join(&name);
            let src_meta = fs::metadata(&src)
                .ok()
                .filter(|m| m.is_file())
                .ok_or_else(|| IpcError::not_found("This stem's file is missing."))?;
            let fresh = fs::symlink_metadata(&target).is_ok_and(|m| {
                m.is_file()
                    && m.len() == src_meta.len()
                    && match (m.modified(), src_meta.modified()) {
                        (Ok(dst_mod), Ok(src_mod)) => dst_mod >= src_mod,
                        _ => false,
                    }
            });
            if !fresh {
                util::copy_file_fast(&src, &target)
                    .map_err(|e| IpcError::io("prepare the files", &e))?;
            }
            let touch = src_meta
                .modified()
                .map_or_else(|_| SystemTime::now(), |m| m.max(SystemTime::now()));
            touch_mtime(&target, touch);
            let c =
                dunce_canonicalize(&target).map_err(|e| IpcError::io("prepare the files", &e))?;
            lock(&self.handed_out).insert(c.clone());
            out.push(path_string(&c));
        }
        Ok(out)
    }

    /// Validates paths the webview asks to drag out: only files made by
    /// [`AppCore::prepare_drag`] are allowed.
    pub fn check_drag_paths(&self, paths: &[PathBuf]) -> IpcResult<Vec<PathBuf>> {
        let root = dunce_canonicalize(&self.paths.drag_dir)
            .map_err(|e| IpcError::io("drag the files", &e))?;
        let deny = || IpcError::not_found("Only stems prepared by SplitSound can be dragged out.");
        let mut canonical = Vec::with_capacity(paths.len());
        for p in paths {
            let c = dunce_canonicalize(p).map_err(|_| file_not_found())?;
            if !c.is_file() || !c.starts_with(&root) {
                return Err(deny());
            }
            canonical.push(c);
        }
        let handed = lock(&self.handed_out);
        if canonical.iter().all(|c| handed.contains(c)) {
            Ok(canonical)
        } else {
            Err(deny())
        }
    }

    /// Validates a path for `reveal_path`: inside a folder the app owns, or
    /// a path the app handed out.
    pub fn check_reveal(&self, path: &str) -> IpcResult<PathBuf> {
        let deny = || IpcError::not_found("SplitSound can only show files it made.");
        if path.is_empty() || path.contains('\0') || !Path::new(path).is_absolute() {
            return Err(deny());
        }
        let c = dunce_canonicalize(Path::new(path)).map_err(|_| deny())?;
        if lock(&self.handed_out).contains(&c) {
            return Ok(c);
        }
        for root in [
            &self.paths.library_dir,
            &self.paths.models_dir,
            &self.paths.drag_dir,
            &self.paths.log_dir,
        ] {
            if let Ok(r) = dunce_canonicalize(root)
                && c.starts_with(&r)
            {
                return Ok(c);
            }
        }
        Err(deny())
    }

    /* -------------------------------------------------------------- */
    /* Models                                                          */
    /* -------------------------------------------------------------- */

    pub fn list_models(&self) -> IpcResult<Vec<ModelStatus>> {
        Ok(self.models_with_progress(self.engine()?.list_models()))
    }

    fn models_changed(&self) {
        if let Ok(models) = self.list_models() {
            self.emit(AppEvent::ModelsChanged(models));
        }
    }

    fn note_download_progress(&self, p: &ModelDownloadProgress) {
        let frac = if p.total_bytes > 0 {
            (p.received_bytes as f64 / p.total_bytes as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let emit = {
            let map = &mut lock(&self.download_state).received;
            let now = Instant::now();
            let due = map
                .get(&p.model_id)
                .is_none_or(|(_, t)| now - *t >= Duration::from_millis(100));
            let last = p.received_bytes >= p.total_bytes;
            let t = if due || last {
                now
            } else {
                map.get(&p.model_id).map_or(now, |v| v.1)
            };
            map.insert(p.model_id.clone(), (frac, t));
            due || last
        };
        if emit {
            self.emit(AppEvent::ModelsProgress(p.clone()));
        }
    }

    /// Reports `ids` as downloading until [`AppCore::forget_downloads`].
    fn note_requested_downloads(&self, ids: &[String]) {
        lock(&self.download_state).requested.extend_from_slice(ids);
    }

    /// Ends one request for `ids`. A model that another request still waits
    /// for keeps being reported as downloading.
    fn forget_downloads(&self, ids: &[String]) {
        let mut state = lock(&self.download_state);
        for id in ids {
            if let Some(i) = state.requested.iter().position(|r| r == id) {
                state.requested.remove(i);
            }
            if !state.requested.contains(id) {
                state.received.remove(id);
            }
        }
    }

    /// Registers a download of `ids` that `job` is about to make.
    fn begin_download<'a>(&'a self, ids: &'a [String], job: &CancelToken) -> ModelDownload<'a> {
        self.note_requested_downloads(ids);
        ModelDownload {
            core: self,
            ids,
            task: self.active_downloads.enter(job),
        }
    }

    fn run_download(&self, job: DownloadJob, token: &CancelToken) {
        let download = self.begin_download(&job.ids, token);
        // The entry made when the job was queued has been taken over.
        self.forget_downloads(&job.ids);
        let res = self.engine().and_then(|engine| {
            engine
                .download_models(
                    &job.ids,
                    job.accept_restricted,
                    &mut |p| self.note_download_progress(&p),
                    download.token(),
                )
                .map_err(IpcError::from)
        });
        drop(download);
        match res {
            Ok(()) => self.rescan_unavailable(),
            Err(e) if e.code == ErrorCode::Cancelled => {
                log::info!("model download cancelled")
            }
            Err(e) => log::warn!("model download failed: {e}"),
        }
        self.models_changed();
    }

    /// Starts downloading models on the background download worker. Refuses
    /// (`terms_required`) restricted models unless `accept_restricted`.
    pub fn download_models(&self, ids: Vec<String>, accept_restricted: bool) -> IpcResult<()> {
        let models = self.engine()?.list_models();
        let mut unique_ids = Vec::with_capacity(ids.len());
        let mut restricted = Vec::new();
        for id in ids {
            let m = models
                .iter()
                .find(|m| m.id == id)
                .ok_or_else(|| IpcError::not_found("That model doesn't exist."))?;
            if !unique_ids.contains(&id) {
                if m.restricted {
                    restricted.push(m);
                }
                unique_ids.push(id);
            }
        }
        if !restricted.is_empty() && !accept_restricted {
            return Err(terms_required(&restricted));
        }
        if unique_ids.is_empty() {
            return Ok(());
        }
        // Noted before the job is queued: it may end before `try_push` returns.
        self.note_requested_downloads(&unique_ids);
        let queued = self.downloads.try_push(
            DownloadJob {
                key: util::new_session_id(),
                ids: unique_ids,
                accept_restricted,
            },
            MAX_QUEUED_DOWNLOADS,
        );
        if let Err(job) = queued {
            self.forget_downloads(&job.ids);
            return Err(IpcError::busy(
                "Too many model downloads are already queued. Wait for them to finish.",
            ));
        }
        self.models_changed();
        Ok(())
    }

    /// Cancels every model download: queued and running requests, and those
    /// made by a scan (which becomes `unavailable`) or a split (which is
    /// cancelled).
    pub fn cancel_model_downloads(&self) {
        let dropped = self.downloads.cancel_all();
        self.active_downloads.cancel_all();
        for job in &dropped {
            self.forget_downloads(&job.ids);
        }
        if !dropped.is_empty() {
            self.models_changed();
        }
    }

    pub fn remove_model(&self, id: &str) -> IpcResult<()> {
        self.engine()?.remove_model(id)?;
        self.models_changed();
        Ok(())
    }

    /// Installs every file it can before reporting that one failed.
    pub fn import_model_files(
        &self,
        paths: &[String],
        accept_restricted: bool,
    ) -> IpcResult<Vec<String>> {
        let engine = self.engine()?;
        let mut ids: Vec<String> = Vec::new();
        let mut failure: Option<IpcError> = None;
        for path in paths {
            let imported = validate_input_file(path, MAX_MODEL_FILE_BYTES)
                .and_then(|file| Ok(engine.import_model_file(&file, accept_restricted)?));
            match imported {
                Ok(Some(id)) => {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    log::warn!("couldn't import a model file: {e}");
                    // Missing consent comes first, because the user can give
                    // it; importing again then brings up any other error.
                    if failure.is_none() || e.code == ErrorCode::TermsRequired {
                        failure = Some(e);
                    }
                }
            }
        }
        if !ids.is_empty() {
            self.models_changed();
            self.rescan_unavailable();
        }
        match failure {
            Some(e) => Err(e),
            None => Ok(ids),
        }
    }

    /* -------------------------------------------------------------- */
    /* Settings and system                                             */
    /* -------------------------------------------------------------- */

    pub fn get_settings(&self) -> Settings {
        self.settings.get()
    }

    pub fn update_settings(&self, patch: SettingsPatch) -> IpcResult<Settings> {
        let settings = self.settings.update(patch)?;
        if let Ok(engine) = self.engine() {
            engine.configure_threads(settings.threads);
        }
        Ok(settings)
    }

    pub fn get_app_info(&self) -> AppInfo {
        let hw = self
            .engine()
            .map(|engine| engine.hardware())
            .unwrap_or_else(|_| crate::engine::HardwareInfo {
                gpu: GpuInfo {
                    available: false,
                    name: None,
                },
                cpu_threads: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
            });
        AppInfo {
            version: self.version.clone(),
            platform: Platform::current(),
            arch: std::env::consts::ARCH.to_string(),
            gpu: hw.gpu,
            cpu_threads: hw.cpu_threads,
            models_dir: path_string(&self.paths.models_dir),
            library_dir: path_string(&self.paths.library_dir),
            default_export_dir: self.default_export_dir.as_deref().map(path_string),
            library_bytes: self.library.total_bytes(),
        }
    }
}

/// Keep the previous files until the new `session.json` commits the swap.
fn swap_stems(dir: &Path) -> io::Result<()> {
    let stems = dir.join("stems");
    let partial = dir.join("stems.partial");
    let old = dir.join("stems.old");
    if old.exists() {
        util::remove_dir_all_retry(&old)?;
    }
    let had_old = stems.exists();
    if had_old {
        util::rename_retry(&stems, &old)?;
    }
    if let Err(e) = util::rename_retry(&partial, &stems) {
        if had_old {
            let _ = util::rename_retry(&old, &stems);
        }
        return Err(e);
    }
    Ok(())
}

/// Updates a file's modification time without requesting write access to its
/// contents (works on read-only files on Unix and DAW read-shared locks on
/// Windows).
fn touch_mtime(path: &Path, time: SystemTime) {
    #[cfg(windows)]
    let file = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .open(path)
    };
    #[cfg(not(windows))]
    let file = fs::File::open(path);
    if let Ok(f) = file {
        let _ = f.set_modified(time);
    }
}

/// Opens a WAV file, validates its header with [`crate::audio::wav::read_info`],
/// drops the handle immediately (critical on Windows before renaming), and
/// verifies it is in the working format with a finalized, non-truncated data
/// payload matching the declared header size.
fn inspect_working_wav(path: &Path) -> io::Result<crate::audio::wav::WavInfo> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    let file_len = meta.len();
    let info = crate::audio::wav::read_info(&mut file)?;
    file.seek(SeekFrom::Start(4))?;
    let mut riff_bytes = [0u8; 4];
    file.read_exact(&mut riff_bytes)?;
    let riff_size = u32::from_le_bytes(riff_bytes);
    let size_pos = info
        .data_offset
        .checked_sub(4)
        .filter(|&p| p >= 16)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid WAV data offset"))?;
    file.seek(SeekFrom::Start(size_pos))?;
    let mut declared_bytes = [0u8; 4];
    file.read_exact(&mut declared_bytes)?;
    let declared = u32::from_le_bytes(declared_bytes);
    drop(file);
    if !info.is_working_format() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "WAV is not 32-bit float 44.1 kHz stereo",
        ));
    }
    if declared == 0 && info.data_len > 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "WAV data chunk size was not finalized",
        ));
    }
    let data_end = if declared == u32::MAX {
        // Working WAV headers saturate at `u32::MAX` past 4 GiB; verify the
        // payload reaches the sentinel threshold and rely on exact frame-count
        // parity against `mix.wav` above that size.
        if file_len.saturating_sub(info.data_offset) < u64::from(u32::MAX) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "WAV payload is shorter than sentinel header length",
            ));
        }
        info.data_offset
            .checked_add(info.data_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "WAV data range overflow"))?
    } else {
        let declared_u64 = u64::from(declared);
        let data_end = info
            .data_offset
            .checked_add(declared_u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "WAV data range overflow"))?;
        if file_len < data_end || declared_u64 != info.data_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "WAV payload does not match declared header length",
            ));
        }
        data_end
    };
    if riff_size == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "WAV RIFF chunk size was not finalized",
        ));
    }
    if riff_size == u32::MAX {
        if file_len.saturating_sub(8) < u64::from(u32::MAX) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "WAV RIFF chunk is shorter than sentinel header length",
            ));
        }
    } else {
        let riff_end = 8u64
            .checked_add(u64::from(riff_size))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "WAV RIFF range overflow"))?;
        if file_len < riff_end || riff_end < data_end {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "WAV RIFF header size does not match file length",
            ));
        }
    }
    Ok(info)
}

/// Validates `mix.wav` and every staged stem in `partial` before `swap_stems`
/// replaces the live stems folder. Every file handle is dropped before return.
fn validate_staged_stems(dir: &Path, partial: &Path, stems: &[StemId]) -> IpcResult<()> {
    let mix_path = dir.join("mix.wav");
    let mix_info = inspect_working_wav(&mix_path).map_err(|e| {
        log::warn!("split validation: bad mix {}: {e}", mix_path.display());
        IpcError::internal(
            "This song's audio couldn't be verified before saving the stems. Please try again.",
        )
    })?;
    let expected_frames = mix_info.frames();
    for stem in stems {
        let stem_file = partial.join(format!("{}.wav", stem.as_str()));
        let info = inspect_working_wav(&stem_file).map_err(|e| {
            log::warn!(
                "split validation: invalid staged stem {}: {e}",
                stem_file.display()
            );
            IpcError::internal(
                "The separation produced an incomplete or invalid stem file. Please try again.",
            )
        })?;
        if info.frames() != expected_frames {
            log::warn!(
                "split validation: staged stem {} has {} frames, expected {}",
                stem_file.display(),
                info.frames(),
                expected_frames
            );
            return Err(IpcError::internal(
                "The separation produced an incomplete or invalid stem file. Please try again.",
            ));
        }
    }
    Ok(())
}

fn is_mtime_stale(meta: &fs::Metadata, now: SystemTime, max_age: Duration) -> bool {
    meta.modified()
        .ok()
        .and_then(|t| now.duration_since(t).ok())
        .is_some_and(|age| age > max_age)
}

fn is_dir_tree_stale(dir: &Path, now: SystemTime, max_age: Duration) -> bool {
    let Ok(dir_meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if !dir_meta.is_dir() || !is_mtime_stale(&dir_meta, now, max_age) {
        return false;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for entry in rd {
        let Ok(entry) = entry else {
            return false;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            return false;
        };
        if meta.is_dir() {
            if !is_dir_tree_stale(&path, now, max_age) {
                return false;
            }
        } else if !is_mtime_stale(&meta, now, max_age) {
            return false;
        }
    }
    true
}

#[cfg(test)]
#[path = "app_job_tests.rs"]
mod job_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::output::{AudioBackend, NoDeviceBackend};
    use crate::audio::wav::{WavWriter, WriteFormat, write_working};
    use crate::engine::EngineConfig;
    use crate::engine::mock::MockEngine;

    struct TestApp {
        root: PathBuf,
        core: Arc<AppCore>,
    }

    impl TestApp {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!("ss-app-{}", util::new_session_id()));
            let paths = AppPaths::under(&root);
            let engine: Arc<dyn Engine> = Arc::new(MockEngine::with_time_scale(
                EngineConfig {
                    models_dir: paths.models_dir.clone(),
                    cache_dir: paths.engine_cache_dir.clone(),
                    onnxruntime: None,
                },
                0.0,
            ));
            let core = AppCore::start(CoreOptions {
                paths,
                engine: Ok(engine),
                events: Arc::new(RecordingSink::default()),
                audio: Arc::new(|| Box::new(NoDeviceBackend) as Box<dyn AudioBackend>),
                default_export_dir: None,
                version: "0.0.0-test".into(),
            })
            .unwrap();
            Self { root, core }
        }

        fn insert_ready_session(&self, title: &str, samples: &[f32]) -> String {
            let id = util::new_session_id();
            let staging = self.core.library.staging_dir(&id).unwrap();
            fs::create_dir_all(staging.join("stems")).unwrap();
            write_working(&staging.join("mix.wav"), samples).unwrap();
            write_working(&staging.join("stems").join("vocals.wav"), samples).unwrap();
            let session = Session {
                id: id.clone(),
                created_at: now_iso8601(),
                track: TrackInfo {
                    path: "/music/test.wav".into(),
                    file_name: "test.wav".into(),
                    title: title.into(),
                    artist: None,
                    album: None,
                    duration_sec: (samples.len() / 2) as f64 / 44_100.0,
                    sample_rate: 44_100,
                    channels: 2,
                    codec: "WAV".into(),
                    bitrate_kbps: None,
                    file_size_bytes: 64,
                    has_artwork: false,
                },
                status: SessionStatus::Ready,
                analysis: AnalysisStatus::Done,
                detections: Vec::new(),
                suggested_mode: SplitMode::Vocals,
                split: Some(SplitSummary {
                    mode: SplitMode::Vocals,
                    quality: Quality::Fast,
                    finished_at: now_iso8601(),
                    elapsed_sec: 0.1,
                    model_ids: vec!["scnet_small".into()],
                }),
                stems: vec![StemInfo {
                    id: StemId::Vocals,
                    path: String::new(),
                    present: true,
                    active_fraction: 1.0,
                    peak_db: -6.0,
                    rms_db: -12.0,
                    activity: vec![],
                    contains: vec![],
                }],
                error: None,
            };
            self.core.library.insert(session, &staging).unwrap();
            id
        }
    }

    impl Drop for TestApp {
        fn drop(&mut self) {
            self.core.shutdown();
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[cfg(unix)]
    pub(super) fn set_path_mtime(path: &Path, time: SystemTime) {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let dur = time
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let tv = libc::timeval {
            tv_sec: dur.as_secs() as libc::time_t,
            tv_usec: dur.subsec_micros() as libc::suseconds_t,
        };
        let times = [tv, tv];
        let c_path = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is NUL-terminated and `times` points to a 2-element array.
        let rc = unsafe { libc::utimes(c_path.as_ptr(), times.as_ptr()) };
        assert_eq!(
            rc,
            0,
            "utimes({}) failed: {}",
            path.display(),
            io::Error::last_os_error()
        );
    }

    #[cfg(windows)]
    pub(super) fn set_path_mtime(path: &Path, time: SystemTime) {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0000_0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        let f = fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
            .unwrap();
        f.set_modified(time).unwrap();
    }

    #[test]
    fn validate_staged_stems_checks_format_frames_and_truncation() {
        let dir = std::env::temp_dir().join(format!("ss-stage-{}", util::new_session_id()));
        let partial = dir.join("stems.partial");
        fs::create_dir_all(&partial).unwrap();
        let samples = vec![0.25f32; 200]; // 100 stereo frames
        write_working(&dir.join("mix.wav"), &samples).unwrap();
        let vocals = partial.join("vocals.wav");
        let inst = partial.join("instrumental.wav");
        write_working(&vocals, &samples).unwrap();
        write_working(&inst, &samples).unwrap();

        let stems = &[StemId::Vocals, StemId::Instrumental];
        validate_staged_stems(&dir, &partial, stems).unwrap();

        // Wrong WAV format (16-bit PCM instead of 32-bit float) is rejected.
        let mut pcm = WavWriter::create(&vocals, WriteFormat::Pcm16, 2, 44_100).unwrap();
        pcm.write(&samples).unwrap();
        pcm.finish().unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Frame count mismatch is rejected.
        write_working(&vocals, &samples[..198]).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Truncated payload shorter than declared header length is rejected,
        // even when the surviving bytes still match `mix.wav`'s frame count.
        write_working(&vocals, &samples).unwrap();
        let mut bytes = fs::read(&vocals).unwrap();
        let data_size_off = bytes.len() - samples.len() * 4 - 4;
        let declared_plus_one_frame = ((samples.len() * 4) as u32) + 8;
        bytes[data_size_off..data_size_off + 4]
            .copy_from_slice(&declared_plus_one_frame.to_le_bytes());
        fs::write(&vocals, &bytes).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Unpatched streaming header (`data` chunk size == 0 with non-empty data)
        // is rejected even though `read_info` clamps it to the file length.
        bytes[data_size_off..data_size_off + 4].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&vocals, &bytes).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Valid `data` chunk size with RIFF size extending past EOF is rejected.
        write_working(&vocals, &samples).unwrap();
        let mut bad_riff = fs::read(&vocals).unwrap();
        let oversized_riff = (bad_riff.len() as u32) + 64;
        bad_riff[4..8].copy_from_slice(&oversized_riff.to_le_bytes());
        fs::write(&vocals, &bad_riff).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Unpatched RIFF chunk size (0) is rejected.
        bad_riff[4..8].copy_from_slice(&0u32.to_le_bytes());
        fs::write(&vocals, &bad_riff).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Truncated payload with fewer frames than mix is also rejected.
        write_working(&vocals, &samples).unwrap();
        let mut truncated = fs::read(&vocals).unwrap();
        truncated.truncate(truncated.len() - 32);
        fs::write(&vocals, truncated).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Truncated mix.wav (declared size exceeds file length) is rejected.
        write_working(&vocals, &samples).unwrap();
        let mut mix_bytes = fs::read(dir.join("mix.wav")).unwrap();
        let mix_size_off = mix_bytes.len() - samples.len() * 4 - 4;
        mix_bytes[mix_size_off..mix_size_off + 4]
            .copy_from_slice(&declared_plus_one_frame.to_le_bytes());
        fs::write(dir.join("mix.wav"), &mix_bytes).unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        // Corrupt mix.wav is rejected.
        fs::write(dir.join("mix.wav"), b"not a wav").unwrap();
        assert!(validate_staged_stems(&dir, &partial, stems).is_err());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prepare_drag_prunes_stale_folders_keeps_fresh_and_current_and_resplit_clears_drag() {
        let app = TestApp::new();
        let samples = vec![0.1f32; 512]; // 256 stereo frames
        let stale_id = app.insert_ready_session("Stale Song", &samples);
        let fresh_id = app.insert_ready_session("Fresh Song", &samples);
        let current_id = app.insert_ready_session("Current Song", &samples);

        let stale_drag = PathBuf::from(
            app.core
                .prepare_drag(&stale_id, &[StemId::Vocals])
                .unwrap()
                .pop()
                .unwrap(),
        );
        let fresh_drag = PathBuf::from(
            app.core
                .prepare_drag(&fresh_id, &[StemId::Vocals])
                .unwrap()
                .pop()
                .unwrap(),
        );
        let current_drag = PathBuf::from(
            app.core
                .prepare_drag(&current_id, &[StemId::Vocals])
                .unwrap()
                .pop()
                .unwrap(),
        );

        let old_time = SystemTime::now() - (DRAG_STALE_AFTER + Duration::from_secs(60));
        // Backdate stale session's drag file, generation dir, and session folder
        // beyond `DRAG_STALE_AFTER`.
        set_path_mtime(&stale_drag, old_time);
        set_path_mtime(stale_drag.parent().unwrap(), old_time);
        set_path_mtime(&app.core.paths.drag_dir.join(&stale_id), old_time);
        // Backdate current session's drag folder and an extra sibling file too:
        // current session's folder must never be pruned by prepare_drag.
        let current_dir = app.core.paths.drag_dir.join(&current_id);
        let current_gen_dir = current_drag.parent().unwrap().to_path_buf();
        let current_sentinel = current_gen_dir.join("other-stem.wav");
        fs::write(&current_sentinel, b"keep").unwrap();
        set_path_mtime(&current_drag, old_time);
        set_path_mtime(&current_sentinel, old_time);
        set_path_mtime(&current_gen_dir, old_time);
        set_path_mtime(&current_dir, old_time);
        // Another folder whose directory is old but contains a fresh file must be kept.
        let mixed_dir = app.core.paths.drag_dir.join(util::new_session_id());
        fs::create_dir_all(&mixed_dir).unwrap();
        fs::write(mixed_dir.join("recent.wav"), b"fresh").unwrap();
        set_path_mtime(&mixed_dir, old_time);

        let again = app
            .core
            .prepare_drag(&current_id, &[StemId::Vocals])
            .unwrap();
        assert_eq!(again.len(), 1);
        assert!(
            !app.core.paths.drag_dir.join(&stale_id).exists(),
            "stale drag folder should be pruned"
        );
        assert!(
            !lock(&app.core.handed_out).contains(&stale_drag),
            "pruned drag path should be removed from handed_out"
        );
        assert!(
            app.core
                .check_drag_paths(std::slice::from_ref(&stale_drag))
                .is_err()
        );
        assert!(
            fresh_drag.is_file(),
            "fresh other-session drag folder should be kept"
        );
        assert!(lock(&app.core.handed_out).contains(&fresh_drag));
        assert!(
            app.core
                .check_drag_paths(std::slice::from_ref(&fresh_drag))
                .is_ok()
        );
        assert!(
            mixed_dir.is_dir(),
            "folder with a fresh file should not be pruned"
        );
        assert!(
            current_drag.is_file() && current_sentinel.is_file(),
            "current session drag folder should not be pruned"
        );
        assert!(lock(&app.core.handed_out).contains(&current_drag));
        assert!(
            app.core
                .check_drag_paths(std::slice::from_ref(&current_drag))
                .is_ok()
        );

        // Freshness check recopies when source stem changes size or becomes newer.
        let current_src = stem_path(&app.core.library.dir(&current_id).unwrap(), StemId::Vocals);
        let bigger = vec![0.2f32; 1024];
        write_working(&current_src, &bigger).unwrap();
        app.core
            .prepare_drag(&current_id, &[StemId::Vocals])
            .unwrap();
        assert_eq!(
            fs::read(&current_drag).unwrap(),
            fs::read(&current_src).unwrap()
        );

        let same_size_newer = vec![0.3f32; 1024];
        write_working(&current_src, &same_size_newer).unwrap();
        set_path_mtime(&current_src, SystemTime::now() + Duration::from_secs(10));
        app.core
            .prepare_drag(&current_id, &[StemId::Vocals])
            .unwrap();
        assert_eq!(
            fs::read(&current_drag).unwrap(),
            fs::read(&current_src).unwrap()
        );

        // Re-splitting revokes prior drag authorization and advances generation
        // while keeping the recent prior-generation files on disk throughout
        // the retention window (so DAWs referencing them by path stay intact).
        let pre_resplit_bytes = fs::read(&current_drag).unwrap();
        app.core
            .split_inner(
                &SplitJob {
                    session_id: current_id.clone(),
                    options: SplitOptions {
                        mode: SplitMode::Vocals,
                        quality: Quality::Fast,
                    },
                    accept_restricted: false,
                },
                &CancelToken::new(),
            )
            .unwrap();
        assert!(
            current_drag.is_file(),
            "re-split should retain recent prior-generation drag files for DAWs"
        );
        assert_eq!(
            fs::read(&current_drag).unwrap(),
            pre_resplit_bytes,
            "prior-generation drag file should remain unmodified after re-split"
        );
        assert!(
            !lock(&app.core.handed_out).contains(&current_drag),
            "re-split should revoke prior-generation paths from handed_out"
        );
        assert!(
            app.core
                .check_drag_paths(std::slice::from_ref(&current_drag))
                .is_err()
        );

        // Even with a fresh prior-generation copy matching the new stem's byte
        // length and having a newer mtime, prepare_drag must emit a fresh
        // generation path with the new audio and keep the recent prior
        // generation on disk until it ages past `DRAG_STALE_AFTER`.
        let new_src = stem_path(&app.core.library.dir(&current_id).unwrap(), StemId::Vocals);
        let new_bytes = fs::read(&new_src).unwrap();
        let stale_payload = vec![0xAAu8; new_bytes.len()];
        fs::write(&current_drag, &stale_payload).unwrap();
        set_path_mtime(&current_drag, SystemTime::now() + Duration::from_secs(60));
        set_path_mtime(&current_gen_dir, SystemTime::now());

        let next_drag = PathBuf::from(
            app.core
                .prepare_drag(&current_id, &[StemId::Vocals])
                .unwrap()
                .pop()
                .unwrap(),
        );
        assert_ne!(
            next_drag, current_drag,
            "re-split must move drag copies to a fresh generation directory"
        );
        assert_eq!(
            fs::read(&next_drag).unwrap(),
            new_bytes,
            "prepare_drag must serve the new split audio, never the prior generation copy"
        );
        assert!(
            current_gen_dir.is_dir(),
            "recent prior generation directory should be retained until DRAG_STALE_AFTER"
        );

        // Once the older generation ages past `DRAG_STALE_AFTER`, prepare_drag prunes it.
        set_path_mtime(&current_drag, old_time);
        set_path_mtime(&current_sentinel, old_time);
        set_path_mtime(&current_gen_dir, old_time);
        app.core
            .prepare_drag(&current_id, &[StemId::Vocals])
            .unwrap();
        assert!(
            !current_gen_dir.exists(),
            "stale prior generation directory should be age-pruned by prepare_drag"
        );
    }
}
