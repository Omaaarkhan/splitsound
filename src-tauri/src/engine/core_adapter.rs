//! Adapts the desktop shell's engine trait to splitsound-core.
//!
//! Debug builds can set `SPLITSOUND_MODELS_DIR` to an absolute path to an
//! existing model store (for example `vendor/models` in this checkout).
//! `SPLITSOUND_MODELS_BASE_URL` overrides the HTTPS project download base
//! URL; the core still enforces its host allowlist and manifest digests.
//! Release builds ignore both variables and use the app's own model store.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use splitsound_core as core;

use super::{
    CancelToken, DecodedTrack, Engine, EngineConfig, EngineError, EngineProgress, EngineResult,
    ExportItem, ExportJob, HardwareInfo, ScanOutcome, ScanResult, SplitOutput, SplitPlan,
    SplitRequest, StemAnalysis, discard_exported,
};
use crate::ipc::{
    Detection, ErrorCode, ExportFormat, GpuInfo, ModelDownloadProgress, ModelStatus, Peaks,
    Quality, SplitMode, SplitOptions, SplitStage, StemId, TrackInfo,
};
use crate::util::lock;

/// How long loaded separator/tagger ONNX sessions stay warm after the last
/// split or scan completes before being released to reclaim 0.8–2.1 GiB RSS.
const IDLE_UNLOAD_AFTER: Duration = Duration::from_secs(45);

struct InferenceState {
    busy: bool,
    applied_threads: u32,
    waiting_splits: usize,
    models_loaded: bool,
    last_finished: Option<Instant>,
    shutdown: bool,
}

struct InferenceGuard {
    state: Arc<(Mutex<InferenceState>, Condvar)>,
}

impl Drop for InferenceGuard {
    fn drop(&mut self) {
        let mut st = lock(&self.state.0);
        st.busy = false;
        st.models_loaded = true;
        st.last_finished = Some(Instant::now());
        self.state.1.notify_all();
    }
}

pub struct CoreEngine {
    engine: Arc<core::Engine>,
    requested_threads: AtomicU32,
    // The core's preview and split both use the separator. Let either wait
    // for the other without holding up import, playback, or downloads, while
    // giving user-initiated splits priority over background scans and
    // unloading idle ONNX sessions after IDLE_UNLOAD_AFTER.
    inference_sync: Arc<(Mutex<InferenceState>, Condvar)>,
    idle_reaper: Mutex<Option<thread::JoinHandle<()>>>,
}

impl Drop for CoreEngine {
    fn drop(&mut self) {
        {
            let mut st = lock(&self.inference_sync.0);
            st.shutdown = true;
        }
        self.inference_sync.1.notify_all();
        if let Some(h) = lock(&self.idle_reaper).take()
            && h.thread().id() != thread::current().id()
        {
            let _ = h.join();
        }
    }
}

#[cfg(debug_assertions)]
pub(crate) fn models_dir_override() -> Option<PathBuf> {
    std::env::var_os("SPLITSOUND_MODELS_DIR")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

impl CoreEngine {
    pub fn new(config: EngineConfig) -> EngineResult<Self> {
        let runtime_path = config
            .onnxruntime
            .filter(|p| p.is_absolute())
            .ok_or_else(|| {
                EngineError::new(
                    ErrorCode::Internal,
                    "The bundled ONNX Runtime library is missing.",
                )
            })?;
        // Validate presence/non-placeholder size synchronously, deferring actual
        // dynamic library loading and session initialization until first inference.
        let meta = std::fs::metadata(&runtime_path).map_err(|_| {
            EngineError::new(
                ErrorCode::Internal,
                "The bundled ONNX Runtime library is missing.",
            )
        })?;
        if !meta.is_file() || meta.len() < 64 * 1024 {
            return Err(EngineError::new(
                ErrorCode::Internal,
                "The bundled ONNX Runtime library is missing.",
            ));
        }
        let mut engine_config = core::EngineConfig::new(config.models_dir);
        engine_config.onnxruntime_path = Some(runtime_path);
        engine_config.acceleration = core::Acceleration::Cpu;
        engine_config.cache_dir = Some(config.cache_dir);
        #[cfg(debug_assertions)]
        if let Ok(url) = std::env::var("SPLITSOUND_MODELS_BASE_URL")
            && !url.is_empty()
        {
            engine_config.model_source = core::ModelSource::Release {
                base_url: format!("{}/", url.trim_end_matches('/')),
            };
        }
        let engine = Arc::new(core::Engine::new(engine_config)?);
        engine.models().clean_temp_files();
        let inference_sync = Arc::new((
            Mutex::new(InferenceState {
                busy: false,
                applied_threads: 0,
                waiting_splits: 0,
                models_loaded: false,
                last_finished: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let reaper_engine = Arc::clone(&engine);
        let reaper_sync = Arc::clone(&inference_sync);
        let reaper = thread::Builder::new()
            .name("splitsound-model-gc".into())
            .spawn(move || {
                let (mtx, cv) = &*reaper_sync;
                let mut st = lock(mtx);
                loop {
                    if st.shutdown {
                        return;
                    }
                    if st.busy || !st.models_loaded || st.waiting_splits > 0 {
                        // Zero wakeups while unloaded or actively running.
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    let elapsed = st.last_finished.map_or(IDLE_UNLOAD_AFTER, |t| t.elapsed());
                    if elapsed >= IDLE_UNLOAD_AFTER {
                        st.models_loaded = false;
                        st.last_finished = None;
                        drop(st);
                        reaper_engine.unload();
                        log::info!("unloaded idle model sessions to reclaim memory");
                        st = lock(mtx);
                        continue;
                    }
                    let remaining = IDLE_UNLOAD_AFTER - elapsed;
                    st = cv
                        .wait_timeout(st, remaining)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
            })
            .ok();
        Ok(Self {
            engine,
            requested_threads: AtomicU32::new(0),
            inference_sync,
            idle_reaper: Mutex::new(reaper),
        })
    }

    fn apply_threads(&self, applied: &mut u32) {
        let requested = self.requested_threads.load(Ordering::Relaxed);
        if *applied != requested {
            self.engine
                .configure(core::Acceleration::Cpu, requested as usize);
            *applied = requested;
        }
    }

    fn acquire_inference(
        &self,
        is_split: bool,
        cancel: &CancelToken,
    ) -> EngineResult<InferenceGuard> {
        let (mtx, cv) = &*self.inference_sync;
        let mut st = lock(mtx);
        if is_split {
            st.waiting_splits += 1;
        }
        loop {
            if cancel.is_cancelled() {
                if is_split {
                    st.waiting_splits = st.waiting_splits.saturating_sub(1);
                    cv.notify_all();
                }
                return Err(EngineError::cancelled());
            }
            let can_run = !st.busy && (is_split || st.waiting_splits == 0);
            if can_run {
                if is_split {
                    st.waiting_splits = st.waiting_splits.saturating_sub(1);
                }
                st.busy = true;
                self.apply_threads(&mut st.applied_threads);
                return Ok(InferenceGuard {
                    state: Arc::clone(&self.inference_sync),
                });
            }
            let (guard, _) = cv
                .wait_timeout(st, Duration::from_millis(25))
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
    }
}

impl From<core::Error> for EngineError {
    fn from(error: core::Error) -> Self {
        use core::ErrorCode as E;
        let code = match error.code() {
            E::FileNotFound => ErrorCode::FileNotFound,
            E::UnsupportedFormat => ErrorCode::UnsupportedFormat,
            E::DecodeFailed => ErrorCode::DecodeFailed,
            E::ModelMissing => ErrorCode::ModelMissing,
            E::TermsRequired => ErrorCode::TermsRequired,
            E::ModelDownloadFailed => ErrorCode::ModelDownloadFailed,
            E::Offline => ErrorCode::Offline,
            E::Cancelled => ErrorCode::Cancelled,
            E::Busy => ErrorCode::Busy,
            E::OutOfMemory => ErrorCode::OutOfMemory,
            E::DiskFull => ErrorCode::DiskFull,
            E::AudioDevice => ErrorCode::AudioDevice,
            E::NotFound => ErrorCode::NotFound,
            E::Internal => ErrorCode::Internal,
        };
        if let Some(detail) = error.detail() {
            log::warn!("engine {code:?}: {detail}");
        }
        Self::new(code, error.message())
    }
}

fn split_mode(mode: core::SplitMode) -> SplitMode {
    match mode {
        core::SplitMode::Vocals => SplitMode::Vocals,
        core::SplitMode::Band => SplitMode::Band,
        core::SplitMode::All => SplitMode::All,
    }
}

fn options(options: &SplitOptions) -> core::SplitOptions {
    core::SplitOptions {
        mode: match options.mode {
            SplitMode::Vocals => core::SplitMode::Vocals,
            SplitMode::Band => core::SplitMode::Band,
            SplitMode::All => core::SplitMode::All,
        },
        quality: match options.quality {
            Quality::Fast => core::Quality::Fast,
            Quality::Best => core::Quality::Best,
            Quality::Studio => core::Quality::Studio,
        },
    }
}

fn stem_id(stem: core::StemId) -> StemId {
    match stem {
        core::StemId::Vocals => StemId::Vocals,
        core::StemId::Drums => StemId::Drums,
        core::StemId::Bass => StemId::Bass,
        core::StemId::Guitar => StemId::Guitar,
        core::StemId::Piano => StemId::Piano,
        core::StemId::Other => StemId::Other,
        core::StemId::Instrumental => StemId::Instrumental,
    }
}

fn detection(d: core::Detection) -> Detection {
    Detection {
        label: d.label,
        family: stem_id(d.family),
        confidence: f64::from(d.confidence),
    }
}

fn model(m: core::ModelStatus) -> ModelStatus {
    ModelStatus {
        id: m.id,
        name: m.name,
        description: m.description,
        size_bytes: m.size_bytes,
        download_bytes: m.download_bytes,
        installed: m.installed,
        download_progress: m.download_progress.map(f64::from),
        license: m.license,
        attribution: m.attribution,
        source: m.source,
        restricted: m.restricted,
        terms: m.terms,
    }
}

type Callback<'a, T> = Mutex<&'a mut (dyn FnMut(T) + Send)>;

struct ProgressBridge<'a> {
    cancel: &'a CancelToken,
    callback: Option<Callback<'a, EngineProgress>>,
}

impl<'a> ProgressBridge<'a> {
    fn silent(cancel: &'a CancelToken) -> Self {
        Self {
            cancel,
            callback: None,
        }
    }
}

impl core::Progress for ProgressBridge<'_> {
    fn report(&self, update: &core::ProgressUpdate) {
        let Some(callback) = &self.callback else {
            return;
        };
        lock(callback)(EngineProgress {
            stage: match update.stage {
                core::Stage::Downloading => SplitStage::Downloading,
                core::Stage::Preparing => SplitStage::Preparing,
                core::Stage::Separating => SplitStage::Separating,
                core::Stage::Analyzing => SplitStage::Analyzing,
                core::Stage::Writing => SplitStage::Writing,
            },
            fraction: f64::from(update.fraction),
            label: update.label.clone(),
            step: update.step,
            step_count: update.step_count,
        });
    }

    fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

struct DownloadBridge<'a> {
    cancel: &'a CancelToken,
    callback: Callback<'a, ModelDownloadProgress>,
}

impl core::DownloadObserver for DownloadBridge<'_> {
    fn progress(&self, id: &str, received_bytes: u64, total_bytes: u64) {
        lock(&self.callback)(ModelDownloadProgress {
            model_id: id.to_string(),
            received_bytes,
            total_bytes,
        });
    }

    fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

impl Engine for CoreEngine {
    fn name(&self) -> &'static str {
        "core"
    }

    fn decode(
        &self,
        input: &Path,
        mix_out: &Path,
        cancel: &CancelToken,
    ) -> EngineResult<DecodedTrack> {
        let wav = core::decode::decode_to_wav(
            input,
            mix_out,
            core::audio::SAMPLE_RATE,
            &core::decode::DecodeLimits::default(),
            false,
            &ProgressBridge::silent(cancel),
        )?;
        let info = wav.info;
        Ok(DecodedTrack {
            info: TrackInfo {
                path: String::new(),
                file_name: String::new(),
                title: info.title.unwrap_or_default(),
                artist: info.artist,
                album: info.album,
                duration_sec: info.duration_sec,
                sample_rate: info.sample_rate,
                channels: u32::from(info.channels),
                codec: info.codec,
                bitrate_kbps: info.bitrate_kbps,
                file_size_bytes: info.file_size_bytes,
                has_artwork: info.has_artwork,
            },
            artwork: wav.artwork.map(|art| art.data),
        })
    }

    fn scan_instruments(&self, wav: &Path, cancel: &CancelToken) -> EngineResult<ScanOutcome> {
        let _guard = self.acquire_inference(false, cancel)?;
        let mix = core::wav::MappedWav::open(wav)?;
        mix.advise_sequential();
        Ok(
            match self
                .engine
                .detect_mapped(&mix, &ProgressBridge::silent(cancel))?
            {
                core::DetectOutcome::Done(report) => ScanOutcome::Done(ScanResult {
                    detections: report.detections.into_iter().map(detection).collect(),
                    suggested_mode: split_mode(report.suggested_mode),
                }),
                core::DetectOutcome::Unavailable { missing } => ScanOutcome::MissingModels(missing),
            },
        )
    }

    fn plan_split(&self, duration_sec: f64, settings: &SplitOptions) -> EngineResult<SplitPlan> {
        let options = options(settings);
        let plan = self.engine.plan(options)?;
        Ok(SplitPlan {
            models: plan.models.into_iter().map(model).collect(),
            estimated_sec: self.engine.estimate_seconds(options, duration_sec)?,
            // The core plan lists separation passes. The job adds analysis
            // and writing after the last pass.
            step_count: plan.steps.len() as u32 + 2,
        })
    }

    fn split(
        &self,
        req: &SplitRequest,
        progress: &mut (dyn FnMut(EngineProgress) + Send),
        cancel: &CancelToken,
    ) -> EngineResult<SplitOutput> {
        let _guard = self.acquire_inference(true, cancel)?;
        let mix = core::wav::MappedWav::open(&req.mix)?;
        mix.advise_sequential();
        let mut request = core::SplitRequest::new(options(&req.options));
        request.accept_restricted = req.accept_restricted;
        // The shell owns downloads so it can also emit per-model progress.
        let bridge = ProgressBridge {
            cancel,
            callback: Some(Mutex::new(progress)),
        };
        let result = self.engine.split_mapped_to_dir_with_sync(
            &mix,
            request,
            &req.out_dir,
            false,
            &bridge,
        )?;
        let stems = result
            .stems
            .into_iter()
            .map(|stem| {
                let stats = stem.stats;
                (
                    stem_id(stem.id),
                    StemAnalysis {
                        present: stats.present,
                        active_fraction: f64::from(stats.active_fraction),
                        peak_db: f64::from(stats.peak_db),
                        rms_db: f64::from(stats.rms_db),
                        activity: stats
                            .activity
                            .into_iter()
                            .map(|v| (f64::from(v) * 100.0).round() / 100.0)
                            .collect(),
                        contains: stem.contains.into_iter().map(detection).collect(),
                        peaks_960: stem.peaks_960,
                    },
                )
            })
            .collect();
        Ok(SplitOutput {
            stems,
            model_ids: result.model_ids,
        })
    }

    fn peaks(&self, wav: &Path, buckets: u32) -> EngineResult<Peaks> {
        let peaks = core::engine::peaks_for_file(wav, buckets as usize)?;
        Ok(Peaks {
            buckets: peaks.buckets as u32,
            data: peaks.to_base64(),
        })
    }

    fn export(&self, job: &ExportJob, cancel: &CancelToken) -> EngineResult<Vec<PathBuf>> {
        let format = match job.format {
            ExportFormat::Wav16 => core::ExportFormat::Wav16,
            ExportFormat::Wav24 => core::ExportFormat::Wav24,
            ExportFormat::Wav32f => core::ExportFormat::Wav32f,
            ExportFormat::Flac => core::ExportFormat::Flac,
            ExportFormat::Mp3 => core::ExportFormat::Mp3,
        };
        // Stops every worker: on a cancel, or when one of the items fails.
        let stop = cancel.child();
        let export_one = |item: &ExportItem| -> EngineResult<()> {
            let progress = ProgressBridge::silent(&stop);
            if let [(path, 1.0)] = item.sources.as_slice() {
                core::engine::export_file(path, format, &item.dest, &progress)?;
            } else {
                let sources: Vec<_> = item
                    .sources
                    .iter()
                    .map(|(path, gain)| {
                        let db = if *gain > 0.0 {
                            20.0 * gain.log10()
                        } else {
                            core::audio::SILENCE_DB
                        };
                        (path.as_path(), db)
                    })
                    .collect();
                core::engine::export_mixdown(&sources, format, &item.dest, &progress)?;
            }
            Ok(())
        };
        let workers = self.engine.threads().clamp(2, 4).min(job.items.len());
        let next = AtomicUsize::new(0);
        let finished: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
        // The first error is the cause; later ones only say "cancelled".
        let failure: Mutex<Option<EngineError>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while !stop.is_cancelled() {
                        let Some(item) = job.items.get(next.fetch_add(1, Ordering::Relaxed)) else {
                            break;
                        };
                        match export_one(item) {
                            Ok(()) => lock(&finished).push(item.dest.clone()),
                            Err(error) => {
                                lock(&failure).get_or_insert(error);
                                stop.cancel();
                            }
                        }
                    }
                });
            }
        });
        let mut failure = failure.into_inner().unwrap_or_else(|e| e.into_inner());
        if failure.is_none() && cancel.is_cancelled() {
            failure = Some(EngineError::cancelled());
        }
        if let Some(error) = failure {
            discard_exported(&lock(&finished));
            return Err(error);
        }
        Ok(job.items.iter().map(|item| item.dest.clone()).collect())
    }

    fn list_models(&self) -> Vec<ModelStatus> {
        self.engine.models().list().into_iter().map(model).collect()
    }

    fn download_models(
        &self,
        ids: &[String],
        accept_restricted: bool,
        progress: &mut (dyn FnMut(ModelDownloadProgress) + Send),
        cancel: &CancelToken,
    ) -> EngineResult<()> {
        let store = self.engine.models();
        // Preflight the whole request so an unaccepted model cannot cause a
        // partial install, even when it was installed at the time of the call.
        for id in ids {
            let model = store.status(id)?;
            if model.restricted && !accept_restricted {
                return Err(EngineError::new(
                    ErrorCode::TermsRequired,
                    format!(
                        "{} needs your agreement to its terms before downloading.",
                        model.name
                    ),
                ));
            }
        }
        let ids: Vec<_> = ids.iter().map(String::as_str).collect();
        let bridge = DownloadBridge {
            cancel,
            callback: Mutex::new(progress),
        };
        store.ensure(&ids, accept_restricted, &bridge)?;
        Ok(())
    }

    fn remove_model(&self, id: &str) -> EngineResult<()> {
        self.engine.remove_model(id)?;
        Ok(())
    }

    fn import_model_files(&self, paths: &[PathBuf]) -> EngineResult<Vec<String>> {
        let mut imported = Vec::new();
        for path in paths {
            // The frozen import command has no consent argument.
            if let Some(id) = self.engine.models().import_file(path, false)?
                && !imported.contains(&id)
            {
                imported.push(id);
            }
        }
        Ok(imported)
    }

    fn configure_threads(&self, threads: u32) {
        self.requested_threads.store(threads, Ordering::Relaxed);
        if let Ok(mut st) = self.inference_sync.0.try_lock()
            && !st.busy
        {
            self.apply_threads(&mut st.applied_threads);
            st.models_loaded = false;
            st.last_finished = None;
        }
    }

    fn unload_models(&self) {
        if let Ok(mut st) = self.inference_sync.0.try_lock()
            && !st.busy
        {
            st.models_loaded = false;
            st.last_finished = None;
            drop(st);
            self.engine.unload();
        }
    }

    fn hardware(&self) -> HardwareInfo {
        HardwareInfo {
            gpu: GpuInfo {
                available: false,
                name: None,
            },
            // What the machine has, not what is in use: it is the upper end
            // of the thread setting.
            cpu_threads: thread::available_parallelism().map_or(1, |n| n.get() as u32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::write_working;

    /// The real engine, without a usable ONNX Runtime. Enough for
    /// everything but inference.
    fn engine() -> (CoreEngine, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ss-core-{}", crate::util::new_session_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let runtime = dir.join("onnxruntime");
        std::fs::write(&runtime, vec![0u8; 64 * 1024]).unwrap();
        let engine = CoreEngine::new(EngineConfig {
            models_dir: dir.join("models"),
            cache_dir: dir.join("cache"),
            onnxruntime: Some(runtime),
        })
        .unwrap();
        (engine, dir)
    }

    #[test]
    fn the_thread_setting_does_not_change_what_the_machine_has() {
        let (engine, dir) = engine();
        let available = thread::available_parallelism().unwrap().get() as u32;
        assert_eq!(engine.hardware().cpu_threads, available);
        engine.configure_threads(1);
        assert_eq!(engine.hardware().cpu_threads, available);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_or_cancelled_export_leaves_no_files() {
        let (engine, dir) = engine();
        let stem = dir.join("stem.wav");
        write_working(&stem, &vec![0.1f32; 88_200]).unwrap();
        let out = dir.join("out");
        std::fs::create_dir(&out).unwrap();
        std::fs::write(out.join("existing.wav"), b"mine").unwrap();
        let job = |sources: &[&Path]| ExportJob {
            format: ExportFormat::Wav16,
            items: sources
                .iter()
                .enumerate()
                .map(|(i, source)| ExportItem {
                    sources: vec![(source.to_path_buf(), 1.0)],
                    dest: out.join(format!("{i}.wav")),
                })
                .collect(),
        };
        let count = || std::fs::read_dir(&out).unwrap().count();

        // The last item fails after others have been finished.
        let missing = dir.join("missing.wav");
        let mut sources = vec![stem.as_path(); 9];
        sources.push(&missing);
        let error = engine
            .export(&job(&sources), &CancelToken::new())
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::FileNotFound);
        assert_eq!(count(), 1);

        let cancelled = CancelToken::new();
        cancelled.cancel();
        let error = engine.export(&job(&sources[..3]), &cancelled).unwrap_err();
        assert!(error.is_cancelled());
        assert_eq!(count(), 1);

        let files = engine
            .export(&job(&sources[..3]), &CancelToken::new())
            .unwrap();
        assert_eq!(
            files,
            vec![out.join("0.wav"), out.join("1.wav"), out.join("2.wav")]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
