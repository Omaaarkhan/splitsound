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
type DownloadHook =
    dyn Fn(&[String], &mut Progress, &CancelToken) -> Option<EngineResult<()>> + Send + Sync;
type Progress<'a> = dyn FnMut(ModelDownloadProgress) + Send + 'a;
type ExportHook =
    dyn Fn(&ExportJob, &CancelToken) -> Option<EngineResult<Vec<PathBuf>>> + Send + Sync;
type SplitHook = dyn Fn(&SplitRequest, &CancelToken) -> Option<EngineError> + Send + Sync;

/// What to do instead of (or before) a step of the mock engine. A hook that
/// returns `None` lets the mock carry on.
#[derive(Default)]
struct Hooks {
    scan: Option<Box<ScanHook>>,
    split: Option<Box<SplitHook>>,
    download: Option<Box<DownloadHook>>,
    export: Option<Box<ExportHook>>,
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
        self.hooks
            .export
            .as_ref()
            .and_then(|hook| hook(j, c))
            .unwrap_or_else(|| self.mock.export(j, c))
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
        self.hooks
            .download
            .as_ref()
            .and_then(|hook| hook(ids, p, c))
            .unwrap_or_else(|| self.mock.download_models(ids, a, p, c))
    }
    fn remove_model(&self, id: &str) -> EngineResult<()> {
        self.mock.remove_model(id)
    }
    fn import_model_file(&self, p: &Path, a: bool) -> EngineResult<Option<String>> {
        self.mock.import_model_file(p, a)
    }
    fn hardware(&self) -> HardwareInfo {
        self.mock.hardware()
    }
}

struct Fixture {
    root: PathBuf,
    core: Arc<AppCore>,
    sink: Arc<RecordingSink>,
}

impl Fixture {
    fn new(hooks: Hooks) -> Self {
        let root = std::env::temp_dir().join(format!("ss-jobs-{}", util::new_session_id()));
        fs::create_dir(&root).unwrap();
        let sink = Arc::new(RecordingSink::default());
        let core = Self::start(&root, &sink, hooks);
        Fixture { root, core, sink }
    }

    fn start(root: &Path, sink: &Arc<RecordingSink>, hooks: Hooks) -> Arc<AppCore> {
        let paths = AppPaths::under(root);
        let config = EngineConfig {
            models_dir: paths.models_dir.clone(),
            cache_dir: paths.engine_cache_dir.clone(),
            onnxruntime: None,
        };
        AppCore::start(CoreOptions {
            paths,
            engine: Ok(Arc::new(HookedEngine {
                mock: MockEngine::with_time_scale(config, 0.0),
                hooks,
            })),
            events: sink.clone(),
            audio: Arc::new(|| Box::new(NoDeviceBackend) as Box<dyn AudioBackend>),
            default_export_dir: default_export_dir([root.to_path_buf()]),
            version: "0.0.0-test".into(),
        })
        .unwrap()
    }

    /// Quits and starts the app again on the same data.
    fn restart(&mut self) {
        self.core.shutdown();
        self.core = Self::start(&self.root, &self.sink, Hooks::default());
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

    /// `downloadProgress` of a model, as the UI sees it.
    fn progress(&self, model: &str) -> Option<f64> {
        let models = self.core.list_models().unwrap();
        models
            .iter()
            .find(|m| m.id == model)
            .unwrap()
            .download_progress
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

/// A download that reports a little progress and then runs until cancelled.
fn endless_download(ids: &[String], progress: &mut Progress, cancel: &CancelToken) {
    progress(ModelDownloadProgress {
        model_id: ids[0].clone(),
        received_bytes: 25,
        total_bytes: 100,
    });
    while !cancel.is_cancelled() {
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn hooks_with_endless_downloads() -> Hooks {
    Hooks {
        download: Some(Box::new(|ids, progress, cancel| {
            endless_download(ids, progress, cancel);
            Some(Err(EngineError::cancelled()))
        })),
        ..Default::default()
    }
}

#[test]
fn queued_downloads_report_progress_until_cancelled() {
    let f = Fixture::new(hooks_with_endless_downloads());
    let downloads = |ids: &[&str]| {
        let ids = ids.iter().map(|id| id.to_string()).collect();
        f.core.download_models(ids, false).unwrap();
    };
    downloads(&["scnet_small", "scnet_large"]);
    f.sink.take();
    downloads(&["melband_roformer_vocals"]);
    let announced = f.sink.take().into_iter().any(|event| match event {
        AppEvent::ModelsChanged(models) => models
            .iter()
            .any(|m| m.id == "melband_roformer_vocals" && m.download_progress == Some(0.0)),
        _ => false,
    });
    assert!(announced, "the queued download was not announced");
    wait_until("the first download", || {
        f.progress("scnet_small") == Some(0.25)
    });
    assert_eq!(f.progress("scnet_large"), Some(0.0), "next in the request");
    assert_eq!(f.progress("melband_roformer_vocals"), Some(0.0));
    assert_eq!(f.progress("htdemucs_6s"), None);

    f.core.cancel_model_downloads();
    assert_eq!(f.progress("melband_roformer_vocals"), None);
    wait_until("the first download to stop", || {
        f.progress("scnet_small").is_none() && f.progress("scnet_large").is_none()
    });
}

#[test]
fn a_finished_download_leaves_the_next_request_waiting() {
    let release = Arc::new(AtomicBool::new(false));
    let release_hook = release.clone();
    let f = Fixture::new(Hooks {
        download: Some(Box::new(move |ids, progress, cancel| {
            if ids[0] == "scnet_small" {
                return None;
            }
            wait_for_flag(&release_hook);
            endless_download(ids, progress, cancel);
            Some(Err(EngineError::cancelled()))
        })),
        ..Default::default()
    });
    f.core
        .download_models(vec!["scnet_small".into()], false)
        .unwrap();
    f.core
        .download_models(vec!["scnet_large".into()], false)
        .unwrap();
    wait_until("the first model", || {
        let models = f.core.list_models().unwrap();
        models.iter().any(|m| m.id == "scnet_small" && m.installed)
    });
    assert_eq!(f.progress("scnet_small"), None);
    assert_eq!(f.progress("scnet_large"), Some(0.0));
    release.store(true, Ordering::SeqCst);
}

#[test]
fn cancelling_downloads_stops_those_made_by_scans_and_splits() {
    let f = Fixture::new(hooks_with_endless_downloads());
    // The scan needs its model again.
    f.core.remove_model("instrument_tagger").unwrap();
    let scanned = f.import("scanned.wav");
    let waiting = f.import("waiting.wav");
    f.start_split(&scanned);
    wait_until("both downloads", || {
        f.progress("instrument_tagger") == Some(0.25) && f.progress("scnet_small") == Some(0.25)
    });

    f.core.cancel_model_downloads();
    let s = f.wait_for("the cancelled jobs", &scanned, |s| {
        s.analysis != AnalysisStatus::Pending && s.status != SessionStatus::Splitting
    });
    assert_eq!(s.analysis, AnalysisStatus::Unavailable);
    assert_eq!(s.status, SessionStatus::Imported);
    assert_eq!(s.error, None);
    // The scan behind it must not start the same download again.
    f.wait_for("the queued scan", &waiting, |s| {
        s.analysis == AnalysisStatus::Unavailable
    });
    assert_eq!(f.progress("instrument_tagger"), None);
    assert_eq!(f.progress("scnet_small"), None);
}

#[test]
fn quitting_cancels_every_job_before_waiting_for_any() {
    // Like a store that lets one thread in at a time and doesn't notice a
    // cancel while it waits.
    let store = Mutex::new(());
    let waiting = Arc::new(AtomicBool::new(false));
    let waiting_hook = waiting.clone();
    let f = Fixture::new(Hooks {
        download: Some(Box::new(move |ids, progress, cancel| {
            if ids[0] == "scnet_small" {
                waiting_hook.store(true, Ordering::SeqCst);
            }
            let _busy = lock(&store);
            endless_download(ids, progress, cancel);
            Some(Err(EngineError::cancelled()))
        })),
        ..Default::default()
    });
    f.core.remove_model("instrument_tagger").unwrap();
    let id = f.import("song.wav");
    wait_until("the scan's download", || {
        f.progress("instrument_tagger") == Some(0.25)
    });
    f.start_split(&id);
    wait_for_flag(&waiting);

    let started = Instant::now();
    f.core.shutdown_within(Duration::from_secs(10));
    assert!(started.elapsed() < Duration::from_secs(5));
    // The scan was interrupted rather than declined: it is due next time.
    assert_eq!(
        f.core.get_session(&id).unwrap().analysis,
        AnalysisStatus::Pending
    );
}

#[test]
fn quitting_gives_up_on_a_job_that_ignores_the_cancel() {
    let release = Arc::new(AtomicBool::new(false));
    let release_hook = release.clone();
    let f = Fixture::new(Hooks {
        scan: Some(Box::new(move |_| {
            wait_for_flag(&release_hook);
            Some(silent_scan())
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    wait_until("the scan", || f.core.scans.is_running(&id));
    let started = Instant::now();
    f.core.shutdown_within(Duration::from_millis(100));
    assert!(started.elapsed() < Duration::from_secs(5));
    release.store(true, Ordering::SeqCst);
}

fn export_options(dir: &Path, stem_ids: &[StemId], include_mixdown: bool) -> ExportOptions {
    ExportOptions {
        stem_ids: stem_ids.to_vec(),
        format: ExportFormat::Wav32f,
        destination_dir: path_string(dir),
        include_mixdown,
    }
}

fn file_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

const BOTH: &[StemId] = &[StemId::Vocals, StemId::Instrumental];

#[test]
fn a_cancelled_export_leaves_only_what_was_there_before() {
    let writing = Arc::new(AtomicBool::new(false));
    let writing_hook = writing.clone();
    let f = Fixture::new(Hooks {
        // Finishes every file, but only notices the cancel afterwards.
        export: Some(Box::new(move |job, cancel| {
            for item in &job.items {
                fs::write(&item.dest, b"audio").unwrap();
            }
            writing_hook.store(true, Ordering::SeqCst);
            while !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Some(Ok(job.items.iter().map(|item| item.dest.clone()).collect()))
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    f.split_and_wait(&id);
    let out = f.root.join("exports");
    fs::create_dir(&out).unwrap();
    fs::write(out.join("song (Vocals).wav"), b"mine").unwrap();

    std::thread::scope(|scope| {
        let export = scope.spawn(|| {
            f.core.export_stems(
                &id,
                export_options(&out, BOTH, true),
                f.core.begin_export().token(),
            )
        });
        wait_for_flag(&writing);
        assert_eq!(file_names(&out).len(), 4);
        // A second export is waiting for the first. Cancel stops both.
        let second = scope.spawn(|| {
            f.core.export_stems(
                &id,
                export_options(&out, BOTH, true),
                f.core.begin_export().token(),
            )
        });
        std::thread::sleep(Duration::from_millis(50));
        f.core.cancel_export();
        for export in [export, second] {
            assert_eq!(
                export.join().unwrap().unwrap_err().code,
                ErrorCode::Cancelled
            );
        }
    });
    assert_eq!(file_names(&out), vec!["song (Vocals).wav"]);
    assert_eq!(fs::read(out.join("song (Vocals).wav")).unwrap(), b"mine");
    assert_eq!(f.core.get_settings().export_dir, None);
}

#[test]
fn quitting_cancels_the_export_and_waits_for_it() {
    let writing = Arc::new(AtomicBool::new(false));
    let writing_hook = writing.clone();
    let f = Fixture::new(Hooks {
        export: Some(Box::new(move |job, cancel| {
            fs::write(&job.items[0].dest, b"audio").unwrap();
            writing_hook.store(true, Ordering::SeqCst);
            while !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Some(Ok(vec![job.items[0].dest.clone()]))
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    f.split_and_wait(&id);
    let out = f.root.join("exports");
    fs::create_dir(&out).unwrap();
    std::thread::scope(|scope| {
        let export = scope.spawn(|| {
            f.core.export_stems(
                &id,
                export_options(&out, BOTH, false),
                f.core.begin_export().token(),
            )
        });
        wait_for_flag(&writing);
        f.core.shutdown();
        assert!(file_names(&out).is_empty(), "shutdown waits for the export");
        assert!(export.join().unwrap().is_err());
    });
    // Nothing new can start any more.
    let error = f
        .core
        .export_stems(
            &id,
            export_options(&out, BOTH, false),
            f.core.begin_export().token(),
        )
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Cancelled);
}

#[test]
fn a_mixdown_alone_contains_every_stem_at_the_mixer_levels() {
    let f = Fixture::new(Hooks::default());
    let id = f.import("song.wav");
    f.split_and_wait(&id);
    let out = f.root.join("exports");
    fs::create_dir(&out).unwrap();

    assert!(
        f.core
            .export_stems(
                &id,
                export_options(&out, &[], false),
                f.core.begin_export().token()
            )
            .is_err()
    );
    let peak = |path: &str| {
        let wav = crate::audio::mapped::MappedWav::open(Path::new(path)).unwrap();
        wav.samples().iter().fold(0f32, |a, b| a.max(b.abs()))
    };
    let all = f
        .core
        .export_stems(
            &id,
            export_options(&out, &[], true),
            f.core.begin_export().token(),
        )
        .unwrap();
    assert_eq!(all.files.len(), 1);
    assert!(all.files[0].ends_with("song (Mix).wav"));
    // The stems add up to the original.
    assert!((peak(&all.files[0]) - 0.2).abs() < 1e-3);

    f.core.playback_load(&id).unwrap();
    for stem in [SourceId::Vocals, SourceId::Instrumental] {
        f.core
            .player
            .set_channel(stem, None, Some(true), None)
            .unwrap();
    }
    let muted = f
        .core
        .export_stems(
            &id,
            export_options(&out, &[], true),
            f.core.begin_export().token(),
        )
        .unwrap();
    assert_eq!(peak(&muted.files[0]), 0.0);
}

#[test]
fn the_default_export_folder_needs_no_picking_and_is_created_by_the_export() {
    let fail = Arc::new(AtomicBool::new(true));
    let fail_export = fail.clone();
    let f = Fixture::new(Hooks {
        export: Some(Box::new(move |_, _| {
            fail_export
                .load(Ordering::SeqCst)
                .then(|| Err(EngineError::new(ErrorCode::DiskFull, "The disk is full.")))
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    f.split_and_wait(&id);
    let default = PathBuf::from(f.core.get_app_info().default_export_dir.unwrap());
    assert_eq!(default, f.root.join("SplitSound"));
    assert!(!default.exists());

    // Only that exact folder is trusted.
    let picked = crate::picker::PickedPaths::default();
    let check =
        |dir: &Path| crate::commands::check_export_dir(&f.core, &picked, &dir.to_string_lossy());
    assert_eq!(check(&default).unwrap(), default);
    fs::create_dir_all(f.root.join("elsewhere")).unwrap();
    for denied in [
        f.root.clone(),
        default.join("inside"),
        f.root.join("elsewhere"),
        default.join("..").join("elsewhere"),
    ] {
        assert!(check(&denied).is_err(), "{}", denied.display());
    }

    // A failed export doesn't leave the new folder behind.
    let error = f
        .core
        .export_stems(
            &id,
            export_options(&default, BOTH, false),
            f.core.begin_export().token(),
        )
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::DiskFull);
    assert!(!default.exists());

    fail.store(false, Ordering::SeqCst);
    let result = f
        .core
        .export_stems(
            &id,
            export_options(&default, BOTH, false),
            f.core.begin_export().token(),
        )
        .unwrap();
    assert_eq!(file_names(&default).len(), 2);
    // The path that comes back is accepted for the next export.
    assert!(check(Path::new(&result.destination_dir)).is_ok());
    for denied in [default.join("inside"), f.root.join("elsewhere")] {
        fs::create_dir_all(&denied).unwrap();
        assert!(check(&denied).is_err(), "{}", denied.display());
    }
}

#[test]
fn the_default_export_folder_is_in_the_first_parent_that_exists() {
    let root = std::env::temp_dir();
    let missing = root.join(util::new_session_id());
    assert_eq!(
        default_export_dir([missing.clone(), root.clone()]),
        Some(root.join("SplitSound"))
    );
    assert_eq!(default_export_dir([missing]), None);
    assert_eq!(default_export_dir([]), None);
}

#[test]
fn importing_models_installs_what_it_can_and_asks_for_consent() {
    let f = Fixture::new(Hooks::default());
    let model = |name: &str| {
        let path = f.root.join(name);
        fs::write(&path, b"weights").unwrap();
        path_string(&path)
    };
    let missing = path_string(&f.root.join("missing.onnx"));
    let paths = [
        missing.clone(),
        model("htdemucs_6s.onnx"),
        model("scnet_small.onnx"),
        model("something else.onnx"),
    ];
    let installed = |id: &str| {
        let models = f.core.list_models().unwrap();
        models.iter().any(|m| m.id == id && m.installed)
    };
    f.sink.take();
    let error = f.core.import_model_files(&paths, false).unwrap_err();
    assert_eq!(error.code, ErrorCode::TermsRequired);
    assert!(installed("scnet_small"));
    assert!(!installed("htdemucs_6s"));
    let events = f.sink.take();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, AppEvent::ModelsChanged(_)))
    );

    assert_eq!(
        f.core.import_model_files(&paths[1..], true).unwrap(),
        vec!["htdemucs_6s", "scnet_small"]
    );
    assert!(installed("htdemucs_6s"));
    assert_eq!(
        f.core
            .import_model_files(&[missing], true)
            .unwrap_err()
            .code,
        ErrorCode::FileNotFound
    );
}

#[test]
fn drag_copies_survive_a_restart_until_they_are_old_or_their_song_is_gone() {
    let mut f = Fixture::new(Hooks::default());
    let drag = |f: &Fixture, id: &str| {
        let paths = f.core.prepare_drag(id, &[StemId::Vocals]).unwrap();
        PathBuf::from(&paths[0])
    };
    let kept = f.import("kept.wav");
    let old = f.import("old.wav");
    for id in [&kept, &old] {
        f.split_and_wait(id);
    }
    let kept_copy = drag(&f, &kept);
    let old_copy = drag(&f, &old);
    let drag_dir = f.core.paths.drag_dir.clone();
    assert!(drag_dir.starts_with(&f.core.paths.data_dir));

    let long_ago = SystemTime::now() - (DRAG_STALE_AFTER + Duration::from_secs(60));
    for path in [&old_copy, old_copy.parent().unwrap(), &drag_dir.join(&old)] {
        super::tests::set_path_mtime(path, long_ago);
    }
    let orphan = drag_dir.join(util::new_session_id());
    // Earlier versions kept the copies in the cache.
    let cached = f.core.paths.cache_dir.join("drag");
    let cached_orphan = cached.join(util::new_session_id());
    for dir in [&orphan, &cached_orphan] {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("song (Vocals).wav"), b"audio").unwrap();
    }

    f.restart();
    wait_until("the clean-up", || {
        !drag_dir.join(&old).exists() && !orphan.exists() && !cached.exists()
    });
    assert!(kept_copy.is_file());
    // The same copy is used again instead of piling up new ones.
    assert_eq!(drag(&f, &kept), kept_copy);

    f.core.delete_session(&kept).unwrap();
    assert!(!drag_dir.join(&kept).exists());
}

#[test]
fn starting_removes_what_an_earlier_run_was_still_deleting() {
    let mut f = Fixture::new(Hooks::default());
    let cache = f.core.paths.cache_dir.clone();
    let trash = [".stems-trash-1", ".lib-gc-2", ".drag-trash-3"].map(|name| cache.join(name));
    for dir in &trash {
        fs::create_dir_all(dir.join("stems")).unwrap();
        fs::write(dir.join("stems").join("vocals.wav"), b"audio").unwrap();
    }
    let engine = cache.join("engine");
    fs::create_dir_all(&engine).unwrap();
    f.restart();
    wait_until("the clean-up", || trash.iter().all(|dir| !dir.exists()));
    assert!(engine.is_dir());
}

#[test]
fn quitting_is_only_questioned_while_there_is_work_to_lose() {
    let release = Arc::new(AtomicBool::new(false));
    let release_hook = release.clone();
    let exporting = Arc::new(AtomicBool::new(false));
    let exporting_hook = exporting.clone();
    let f = Fixture::new(Hooks {
        split: Some(Box::new(move |_, cancel| {
            while !release_hook.load(Ordering::SeqCst) && !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            None
        })),
        export: Some(Box::new(move |_, cancel| {
            exporting_hook.store(true, Ordering::SeqCst);
            while !cancel.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            Some(Err(EngineError::cancelled()))
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    let queued = f.import("queued.wav");
    // An instrument scan is redone at the next start, so it doesn't count.
    assert!(!f.core.has_active_work());

    f.start_split(&id);
    assert!(f.core.has_active_work());
    f.start_split(&queued);
    f.core.cancel_split(&queued).unwrap();
    release.store(true, Ordering::SeqCst);
    f.wait_for("the split", &id, |s| s.status == SessionStatus::Ready);
    wait_until("the worker to rest", || !f.core.has_active_work());

    let out = f.root.join("exports");
    fs::create_dir(&out).unwrap();
    std::thread::scope(|scope| {
        let export = scope.spawn(|| {
            f.core.export_stems(
                &id,
                export_options(&out, BOTH, false),
                f.core.begin_export().token(),
            )
        });
        wait_for_flag(&exporting);
        assert!(f.core.has_active_work());
        // An update restarts the app: only once the user agreed to that.
        assert_eq!(
            f.core.check_restart(false).unwrap_err().code,
            ErrorCode::Busy
        );
        assert!(f.core.check_restart(true).is_ok());
        f.core.cancel_export();
        assert!(export.join().unwrap().is_err());
    });
    assert!(!f.core.has_active_work());
    assert!(f.core.check_restart(false).is_ok());
}

#[test]
fn an_export_can_be_cancelled_before_it_has_started() {
    let f = Fixture::new(Hooks::default());
    let id = f.import("song.wav");
    f.start_split(&id);
    f.wait_for("the split", &id, |s| s.status == SessionStatus::Ready);
    let out = f.root.join("exports");
    fs::create_dir(&out).unwrap();

    let first = f.core.begin_export();
    f.core.cancel_export();
    let error = f
        .core
        .export_stems(&id, export_options(&out, BOTH, false), first.token())
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Cancelled);
    assert!(file_names(&out).is_empty());

    // The next export is not affected.
    let second = f.core.begin_export();
    f.core
        .export_stems(&id, export_options(&out, BOTH, false), second.token())
        .unwrap();
    assert_eq!(file_names(&out).len(), 2);
}

#[cfg(target_os = "macos")]
#[test]
fn a_split_keeps_the_computer_awake() {
    let (awake, awake_hook) = {
        let flag = Arc::new(AtomicBool::new(false));
        (flag.clone(), flag)
    };
    let f = Fixture::new(Hooks {
        split: Some(Box::new(move |_, _| {
            let assertion = format!("caffeinate -i -w {}", std::process::id());
            let found = std::process::Command::new("/usr/bin/pgrep")
                .args(["-f", &assertion])
                .output()
                .unwrap();
            awake_hook.store(found.status.success(), Ordering::SeqCst);
            None
        })),
        ..Default::default()
    });
    let id = f.import("song.wav");
    f.split_and_wait(&id);
    assert!(awake.load(Ordering::SeqCst));
}

#[test]
fn time_left_measures_the_download_and_the_split_separately() {
    // A download five times slower than planned: it takes up 40% of the bar
    // and 100 s, the split the other 60% and 60 s.
    let start = Instant::now();
    let at = |secs: f64| start + Duration::from_secs_f64(secs);
    let mut left = TimeLeft::new(start, 0.4, 60.0);
    assert_eq!(left.update(at(0.0), SplitStage::Downloading, 0.0), None);
    let mut last = None;
    for second in 1..=100 {
        let t = f64::from(second);
        last = left.update(at(t), SplitStage::Downloading, 0.4 * t / 100.0);
        if let Some(estimate) = last {
            let actual = 160.0 - t;
            assert!((estimate - actual).abs() < 5.0, "{estimate} at {t} s");
        }
    }
    assert!(last.is_some());

    // The download says nothing about the speed of the split.
    assert_eq!(left.update(at(100.0), SplitStage::Preparing, 0.4), None);
    let mut first = None;
    for second in 1..=60 {
        let t = f64::from(second);
        let fraction = 0.4 + 0.6 * t / 60.0;
        let estimate = left.update(at(100.0 + t), SplitStage::Separating, fraction);
        if let (None, Some(estimate)) = (first, estimate) {
            let actual = 60.0 - t;
            assert!(
                (estimate - actual).abs() <= actual * 0.25,
                "{estimate} with {actual} s left"
            );
            first = Some(estimate);
        }
    }
    assert!(first.is_some());

    // Without a download, the rate counts from the start.
    let mut left = TimeLeft::new(start, 0.0, 60.0);
    let estimate = left.update(at(10.0), SplitStage::Separating, 0.25).unwrap();
    assert!((estimate - 30.0).abs() < 1e-6);
}
