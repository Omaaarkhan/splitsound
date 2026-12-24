//! The engine: one object the app shell (and the CLI) talks to.
//!
//! An [`Engine`] is cheap to create and to keep alive: it owns the model
//! store and the runtime settings, and loads ONNX Runtime and model
//! sessions lazily, on first use. Every method is blocking and
//! thread-safe; long ones take a [`Progress`] for reporting and
//! cancellation. See the crate README for a tour.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::Instant;

use crate::analyze::{
    StemStats, StreamingStemAnalyzer, analyze_stereo, precompute_mix_rms,
    precompute_mix_rms_interleaved,
};
use crate::audio::{SAMPLE_RATE, Stereo, TAGGER_SAMPLE_RATE};
use crate::decode::{Artwork, DecodeLimits, SourceInfo, decode_file};
use crate::error::{Error, ErrorCode, Result};
use crate::export::{ExportFormat, export_audio, export_mixdown_streaming};
use crate::manifest::ModelKind;
use crate::peaks::{Peaks, StreamingPeaks, compute_peaks};
use crate::progress::{PlannedStep, Progress, Stage, Tracker, check_cancelled};
use crate::resample::StreamResampler;
use crate::runtime::{Acceleration, Provider, Runtime, RuntimeConfig, SessionConfig};
use crate::separate::chunk::{
    FrameSink, SegmentModel, TrackSource, count_segments, normalize_params_stereo,
    separate_track_source, separate_track_streaming,
};
use crate::separate::models::{SeparatorKind, open_segment_model_with_threads};
use crate::separate::pipeline::{Pass, PassInput, SplitOptions, passes, remainder_stem};
use crate::store::{DownloadObserver, ModelSource, ModelStatus, ModelStore};
use crate::tagger::{
    Detection, InstrumentMap, SplitMode, StemId, StreamingWindowBuffer, Tagger, suggest_mode,
};
use crate::wav::{MappedWav, TempFile, WavWriter};

/// Id of the tagger model in the manifest.
pub const TAGGER_MODEL: &str = "efficientat_mn10_as";

/// How to build an [`Engine`].
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Folder models are installed in (the app's data folder). Created if
    /// missing.
    pub models_dir: PathBuf,
    /// Absolute path of the ONNX Runtime library (or the folder holding
    /// it). The app passes the copy inside its bundle. `None` falls back to
    /// `ORT_DYLIB_PATH`, then `vendor/onnxruntime/<host>/` (tests, CLI).
    pub onnxruntime_path: Option<PathBuf>,
    /// `Settings.acceleration`.
    pub acceleration: Acceleration,
    /// `Settings.threads`; 0 picks automatically.
    pub threads: usize,
    /// Where models are downloaded from. Leave at the default.
    pub model_source: ModelSource,
    /// Optional folder for the GPU provider's compiled-model cache.
    pub cache_dir: Option<PathBuf>,
}

impl EngineConfig {
    /// Defaults: CPU/auto acceleration, automatic threads, the project's
    /// model release.
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        EngineConfig {
            models_dir: models_dir.into(),
            onnxruntime_path: None,
            acceleration: Acceleration::Auto,
            threads: 0,
            model_source: ModelSource::default(),
            cache_dir: None,
        }
    }
}

/// A decoded file ready to become a session.
#[derive(Debug, Clone)]
pub struct ImportedTrack {
    /// The mix: stereo, 44.1 kHz.
    pub audio: Stereo,
    /// Facts about the source file.
    pub info: SourceInfo,
    /// Cover art, if any.
    pub artwork: Option<Artwork>,
}

/// What the preview heard.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectionReport {
    /// Instruments heard, strongest first.
    pub detections: Vec<Detection>,
    /// The split the engine suggests: `all` when a guitar or piano was
    /// heard in what is left after vocals, drums and bass, else `band`.
    pub suggested_mode: SplitMode,
    /// Whether vocals were heard. Worth showing ("this sounds
    /// instrumental"); it does not change the suggestion.
    pub vocals_heard: bool,
    /// Whether drums were heard.
    pub drums_heard: bool,
    /// Whether bass was heard.
    pub bass_heard: bool,
    /// How many 11 second segments were analysed (0 for a silent track).
    pub segments: usize,
}

/// Outcome of [`Engine::detect`]; `AnalysisStatus` in the UI contract is
/// `done` for [`DetectOutcome::Done`] and `unavailable` for
/// [`DetectOutcome::Unavailable`].
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(tag = "status", rename_all = "camelCase")]
pub enum DetectOutcome {
    /// The preview ran.
    Done(DetectionReport),
    /// A model the preview needs is not installed. Nothing was analysed;
    /// this is not an error. Fetch `missing` and call again.
    Unavailable {
        /// Ids of the missing models.
        missing: Vec<String>,
    },
}

/// What a split needs before it can start; feeds `SplitEstimate` and the
/// consent prompt for restricted models.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitPlan {
    /// The options this plan is for.
    pub options: SplitOptions,
    /// Models the split uses, in the order they run, with install state,
    /// sizes, licence and (for restricted ones) terms.
    pub models: Vec<ModelStatus>,
    /// Bytes still to download. 0 when everything is installed.
    pub download_bytes: u64,
    /// Ids of models that are restricted **and not installed yet**: the
    /// split must be started with `accept_restricted` (after showing their
    /// `terms`) or it fails with `terms_required`.
    pub needs_consent: Vec<String>,
    /// User-facing labels of the separation steps, in order.
    pub steps: Vec<String>,
}

/// A request to split and store the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitRequest {
    /// Mode and quality.
    pub options: SplitOptions,
    /// Download missing models as the first stage instead of failing with
    /// `model_missing`.
    pub download_missing: bool,
    /// The user agreed to the terms of the restricted models this split
    /// needs. Without it a missing restricted model is `terms_required`.
    pub accept_restricted: bool,
    /// Run the tagger on every stem that has something in it, to name what
    /// is inside (`StemResult::contains`). Skipped quietly if the tagger is
    /// not installed.
    pub tag_stems: bool,
}

impl SplitRequest {
    /// A request with downloads off, no consent, and stem tagging on.
    pub fn new(options: SplitOptions) -> Self {
        SplitRequest {
            options,
            download_missing: false,
            accept_restricted: false,
            tag_stems: true,
        }
    }
}

/// Stems in memory.
#[derive(Debug, Clone)]
pub struct Split {
    /// One entry per stem of the mode, in lane order. They sum to the mix.
    pub stems: Vec<(StemId, Stereo)>,
    /// Ids of the models that ran, in order.
    pub model_ids: Vec<String>,
}

/// One stored stem; the engine half of `StemInfo` in the UI contract.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StemResult {
    /// Which stem.
    pub id: StemId,
    /// The working file: 32-bit float WAV, 44.1 kHz stereo.
    pub path: PathBuf,
    /// Level, activity and presence.
    #[serde(flatten)]
    pub stats: StemStats,
    /// Instruments heard inside this stem, among the families that can be
    /// in it. Most interesting for "other".
    pub contains: Vec<Detection>,
    /// Precomputed 960-bucket waveform peaks (`2 * 960` signed bytes) computed
    /// while the stem is still in RAM, avoiding a full-file re-read afterwards.
    #[serde(skip)]
    pub peaks_960: Option<Vec<u8>>,
}

/// The result of [`Engine::split_to_dir`].
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitResult {
    /// The stems, in lane order.
    pub stems: Vec<StemResult>,
    /// Ids of the models that ran.
    pub model_ids: Vec<String>,
    /// Wall-clock seconds, downloads included.
    pub elapsed_sec: f64,
    /// Why `contains` is empty for some stems even though tagging was asked
    /// for; for logs. The stems themselves are not affected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tagging_failure: Option<String>,
}

/// GPU path of this machine; `AppInfo.gpu` in the UI contract.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct GpuInfo {
    /// Whether a GPU execution path exists.
    pub available: bool,
    /// Its display name.
    pub name: Option<String>,
}

struct LoadedSeparator {
    id: String,
    model: Box<dyn SegmentModel + Send>,
}

struct TaggerSlot {
    tagger: Tagger,
    resampler: StreamResampler,
    resampled: Vec<f32>,
}

/// The engine. See the module docs.
pub struct Engine {
    store: ModelStore,
    runtime_config: Mutex<RuntimeConfig>,
    instrument_map: InstrumentMap,
    /// The most recently used separator. Holding this lock is also what
    /// makes "one split at a time" true.
    separator: Mutex<Option<LoadedSeparator>>,
    tagger: Mutex<Option<TaggerSlot>>,
}

/// Compute seconds per second of audio on an Apple M4 with four threads
/// (segment times from `ml/BENCHMARKS.md` divided by the stride). Only used
/// for the estimate and for weighting progress.
fn cost_per_audio_sec(model_id: &str) -> f64 {
    match model_id {
        "scnet_small" => 0.145,
        "scnet_large" => 0.54,
        "melband_roformer_vocals" => 1.32,
        "htdemucs_6s" => 0.19,
        _ => 0.3,
    }
}

fn pass_cost(pass: &Pass, audio_sec: f64) -> f64 {
    audio_sec * cost_per_audio_sec(pass.model_id)
}

/// The model the preview separation uses.
pub const PREVIEW_MODEL: &str = "scnet_small";
/// Most segments the preview looks at.
const PREVIEW_SEGMENTS: usize = 3;
/// A candidate segment quieter than this is not worth analysing.
const PREVIEW_MIN_RMS_DB: f32 = -50.0;
/// A stem this far below the mix (energy, in dB) or further counts as not
/// heard: separation models leave bleed around this level for sources that
/// are absent.
const HEARD_FLOOR_DB: f32 = -30.0;
/// At this level relative to the mix, or above, the energy evidence alone
/// is full confidence.
const HEARD_FULL_DB: f32 = -12.0;

fn energy(audio: &Stereo) -> f64 {
    audio
        .left
        .iter()
        .chain(&audio.right)
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum()
}

fn preview_starts_by_rms(len: usize, n: usize, rms_db: impl Fn(usize, usize) -> f32) -> Vec<usize> {
    if len == 0 || n == 0 {
        return Vec::new();
    }
    if len <= n {
        return if rms_db(0, len) > PREVIEW_MIN_RMS_DB {
            vec![0]
        } else {
            Vec::new()
        };
    }
    let fractions: &[f64] = match (len / n).min(PREVIEW_SEGMENTS) {
        0 | 1 => &[0.5],
        2 => &[0.33, 0.67],
        _ => &[0.25, 0.5, 0.75],
    };
    let last = len - n;
    let mut chosen: Vec<usize> = Vec::new();
    for f in fractions {
        let centre = (*f * len as f64) as isize - (n / 2) as isize;
        let mut best: Option<(f32, usize)> = None;
        for k in -2isize..=2 {
            let start = (centre + k * (n / 2) as isize).clamp(0, last as isize) as usize;
            if chosen.iter().any(|c| c.abs_diff(start) < n / 2) {
                continue;
            }
            let level = rms_db(start, start + n);
            // Prefer the planned spot unless another is clearly louder.
            let score = level - 1.5 * k.unsigned_abs() as f32;
            if level > PREVIEW_MIN_RMS_DB && best.is_none_or(|(b, _)| score > b) {
                best = Some((score, start));
            }
        }
        if let Some((_, start)) = best {
            chosen.push(start);
        }
    }
    chosen.sort_unstable();
    chosen
}

/// Where the preview listens: up to three segments of `n` samples around
/// 25 %, 50 % and 75 % of the track (fewer for short tracks), each moved by
/// up to one segment either way to the loudest spot nearby, skipping spots
/// that are near-silent and spots that overlap one already chosen.
pub(crate) fn preview_starts(mix: &Stereo, n: usize) -> Vec<usize> {
    // Loudness on every 16th sample is plenty for choosing a spot.
    preview_starts_by_rms(mix.len(), n, |start, end| {
        let mut sum = 0f64;
        let mut count = 0usize;
        for i in (start..end).step_by(16) {
            let m = 0.5 * (f64::from(mix.left[i]) + f64::from(mix.right[i]));
            sum += m * m;
            count += 1;
        }
        crate::audio::amplitude_to_db((sum / count.max(1) as f64).sqrt() as f32)
    })
}

fn preview_starts_mapped(mix: &MappedWav, n: usize) -> Result<Vec<usize>> {
    let ch = usize::from(mix.channels());
    if ch != 1 && ch != 2 {
        return Err(Error::unsupported(
            "This WAV file has more than two channels",
        ));
    }
    let samples = mix.samples();
    Ok(preview_starts_by_rms(mix.frames(), n, |start, end| {
        let mut sum = 0f64;
        let mut count = 0usize;
        if ch == 2 {
            for i in (start..end).step_by(16) {
                let m = 0.5 * (f64::from(samples[2 * i]) + f64::from(samples[2 * i + 1]));
                sum += m * m;
                count += 1;
            }
        } else {
            for i in (start..end).step_by(16) {
                let m = f64::from(samples[i]);
                sum += m * m;
                count += 1;
            }
        }
        crate::audio::amplitude_to_db((sum / count.max(1) as f64).sqrt() as f32)
    }))
}

/// Confidence in `0..=1` from a stem's level relative to the mix.
pub(crate) fn energy_confidence(ratio_db: f32) -> f32 {
    ((ratio_db - HEARD_FLOOR_DB) / (HEARD_FULL_DB - HEARD_FLOOR_DB)).clamp(0.0, 1.0)
}

/// Builds the report from the preview's evidence: for each of vocals,
/// drums, bass and other, the best level relative to the mix over the
/// segments and the tagger's per-class maxima on that stem (`None` when
/// the stem was never loud enough to tag).
pub(crate) fn report_from_evidence(
    map: &InstrumentMap,
    evidence: &[(StemId, f32, Option<Vec<f32>>)],
    segments: usize,
) -> DetectionReport {
    let mut detections: Vec<Detection> = Vec::new();
    let mut heard = [false; 3];
    for (stem, ratio_db, scores) in evidence {
        let tagged = scores
            .as_ref()
            .map(|s| map.detect_in_stem(s, *stem, SplitMode::Band))
            .unwrap_or_default();
        if *stem == StemId::Other {
            detections.extend(tagged);
            continue;
        }
        // Vocals, drums and bass: presence is decided by energy alone.
        let from_energy = energy_confidence(*ratio_db);
        if from_energy <= 0.0 {
            continue;
        }
        match stem {
            StemId::Vocals => heard[0] = true,
            StemId::Drums => heard[1] = true,
            StemId::Bass => heard[2] = true,
            _ => {}
        }
        if tagged.is_empty() {
            // Heard, but the tagger could not name it: report the family.
            detections.push(Detection {
                label: stem.display_name().to_string(),
                family: *stem,
                confidence: from_energy,
            });
        } else {
            for (i, mut d) in tagged.into_iter().enumerate() {
                if i == 0 {
                    // Either kind of evidence is enough on its own; both
                    // together are stronger than each.
                    d.confidence = 1.0 - (1.0 - d.confidence) * (1.0 - from_energy);
                }
                detections.push(d);
            }
        }
    }
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    DetectionReport {
        suggested_mode: suggest_mode(&detections),
        detections,
        vocals_heard: heard[0],
        drums_heard: heard[1],
        bass_heard: heard[2],
        segments,
    }
}

impl Engine {
    /// Creates an engine. Nothing heavy happens here: ONNX Runtime and the
    /// models are loaded on first use.
    pub fn new(config: EngineConfig) -> Result<Engine> {
        let store = ModelStore::with_source(
            &config.models_dir,
            crate::manifest::Manifest::builtin().clone(),
            config.model_source.clone(),
        )?;
        Ok(Engine {
            store,
            runtime_config: Mutex::new(RuntimeConfig {
                library_path: config.onnxruntime_path,
                acceleration: config.acceleration,
                threads: config.threads,
                cache_dir: config.cache_dir,
            }),
            instrument_map: InstrumentMap::builtin()?,
            separator: Mutex::new(None),
            tagger: Mutex::new(None),
        })
    }

    /// The model store: list, install, remove, verify and import models.
    pub fn models(&self) -> &ModelStore {
        &self.store
    }

    /// The curated instrument map the detections come from.
    pub fn instrument_map(&self) -> &InstrumentMap {
        &self.instrument_map
    }

    fn runtime(&self) -> Result<Arc<Runtime>> {
        let config = self
            .runtime_config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Runtime::load(config)
    }

    /// Applies new `acceleration` / `threads` settings. Loaded models are
    /// dropped so the next use picks the settings up.
    pub fn configure(&self, acceleration: Acceleration, threads: usize) {
        {
            let mut cfg = self
                .runtime_config
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cfg.acceleration = acceleration;
            cfg.threads = threads;
        }
        self.unload();
    }

    /// Frees the loaded model sessions (several hundred MB). They are
    /// loaded again on next use. Does nothing while a split is running.
    pub fn unload(&self) {
        if let Ok(mut s) = self.separator.try_lock() {
            *s = None;
        }
        if let Ok(mut t) = self.tagger.try_lock() {
            *t = None;
        }
    }

    /// Unloads cached model sessions and deletes model `id` from disk.
    ///
    /// Releases loaded sessions *before* deleting the files so no runtime
    /// handle or mapping can block removal on Windows, and refuses (`busy`)
    /// while a split or instrument scan holds the model locks.
    pub fn remove_model(&self, id: &str) -> Result<()> {
        self.store.manifest().get(id)?;
        let busy = || {
            Error::new(
                ErrorCode::Busy,
                "A split or instrument scan is running; wait for it to finish before removing models",
            )
        };
        let mut sep = match self.separator.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(busy()),
        };
        let mut tag = match self.tagger.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(busy()),
        };
        *sep = None;
        *tag = None;
        self.store.remove(id)
    }

    /// The GPU path on this machine. Loads ONNX Runtime to find out; if
    /// that fails the answer is "none".
    pub fn gpu_info(&self) -> GpuInfo {
        let provider = self.runtime().ok().and_then(|rt| rt.gpu_provider());
        GpuInfo {
            available: provider.is_some(),
            name: provider.map(|p| p.display_name().to_string()),
        }
    }

    /// Threads inference will use with the current settings.
    pub fn threads(&self) -> usize {
        let cfg = self
            .runtime_config
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cfg.threads == 0 {
            crate::runtime::auto_threads()
        } else {
            cfg.threads
        }
    }

    /// Decodes a file to the stereo 44.1 kHz mix plus its tags and cover.
    ///
    /// # Errors
    /// `file_not_found`, `unsupported_format`, `decode_failed`, `cancelled`.
    pub fn import(&self, path: &Path, progress: &dyn Progress) -> Result<ImportedTrack> {
        let decoded = decode_file(path, SAMPLE_RATE, &DecodeLimits::default(), progress)?;
        Ok(ImportedTrack {
            audio: decoded.audio,
            info: decoded.info,
            artwork: decoded.artwork,
        })
    }

    fn with_tagger<T>(&self, work: impl FnOnce(&mut TaggerSlot) -> Result<T>) -> Result<T> {
        let mut slot = self.tagger.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            let verified = self.store.load(TAGGER_MODEL)?;
            let (session, _) = self.runtime()?.session_from_verified_with(
                &verified.graph,
                None,
                SessionConfig {
                    allow_gpu: false,
                    memory_pattern: true,
                },
            )?;
            drop(verified);
            let resampler = StreamResampler::new(SAMPLE_RATE, TAGGER_SAMPLE_RATE, 1)?;
            *slot = Some(TaggerSlot {
                tagger: Tagger::new(session),
                resampler,
                resampled: Vec::new(),
            });
        }
        match slot.as_mut() {
            Some(t) => work(t),
            None => Err(Error::internal("tagger slot empty")),
        }
    }

    /// Bounded-RAM (`<= 2.6 MiB`) streaming tagger for non-overlapping
    /// (`hop == WINDOW`) windows. Folds stereo input to mono in 16k-frame
    /// chunks, resamples incrementally to 32 kHz, and scores kept 10 s windows
    /// on the fly without allocating a full-track resampled buffer.
    fn tag_frames_streaming(
        &self,
        total_frames: usize,
        active_mask: Option<&[bool]>,
        progress: &dyn Progress,
        mut fill_mono: impl FnMut(usize, usize, &mut Vec<f32>),
    ) -> Result<Vec<f32>> {
        // 16,384 stereo frames -> 64 KiB mono chunk (fits in L1/L2 cache).
        const MONO_CHUNK: usize = 16_384;

        let expected_32k = (total_frames as u64 * u64::from(TAGGER_SAMPLE_RATE))
            .div_ceil(u64::from(SAMPLE_RATE)) as usize;
        let mut mono_chunk = Vec::with_capacity(MONO_CHUNK.min(total_frames));

        self.with_tagger(|slot| {
            slot.resampler.reset();
            let mut rs_out = [Vec::with_capacity(
                slot.resampler.max_output_for(MONO_CHUNK) + 64,
            )];
            let mut win_buf = StreamingWindowBuffer::new(expected_32k);
            let mut max = vec![0f32; crate::tagger::NUM_CLASSES];
            let mut sum = vec![0f64; crate::tagger::NUM_CLASSES];

            let mut keep_window = |start: usize| window_active_in_mask(start, active_mask);

            let tagger = &mut slot.tagger;
            let mut score_window = |samples: &[f32], idx: usize| -> Result<()> {
                check_cancelled(progress)?;
                tagger.run_window_into(samples, &mut max, &mut sum, idx == 0)?;
                check_cancelled(progress)
            };

            let mut pos = 0usize;
            while pos < total_frames {
                check_cancelled(progress)?;
                let end = (pos + MONO_CHUNK).min(total_frames);
                mono_chunk.clear();
                fill_mono(pos, end, &mut mono_chunk);
                rs_out[0].clear();
                slot.resampler.push(&[&mono_chunk], &mut rs_out)?;
                win_buf.push(&rs_out[0], &mut keep_window, &mut score_window)?;
                pos = end;
            }
            rs_out[0].clear();
            slot.resampler.finish(&mut rs_out)?;
            win_buf.push(&rs_out[0], &mut keep_window, &mut score_window)?;
            win_buf.finish(&mut keep_window, &mut score_window)?;
            Ok(max)
        })
    }

    /// Tagger maxima for stereo slices `left`/`right`, with `hop` samples (at
    /// 32 kHz) between windows. Uses O(WINDOW) streaming for `hop == WINDOW`
    /// and bounded chunked mono fold-down otherwise.
    fn tag_slice_scores(
        &self,
        left: &[f32],
        right: &[f32],
        hop: usize,
        active_mask: Option<&[bool]>,
        progress: &dyn Progress,
    ) -> Result<Vec<f32>> {
        let len = left.len().min(right.len());
        if hop == crate::tagger::WINDOW {
            return self.tag_frames_streaming(len, active_mask, progress, |start, end, dst| {
                dst.extend(
                    left[start..end]
                        .iter()
                        .zip(&right[start..end])
                        .map(|(l, r)| 0.5 * (l + r)),
                );
            });
        }
        // Buffered window path (hop != WINDOW).
        const MONO_CHUNK: usize = 16_384;
        const MAX_RETAINED_FLOATS: usize = 1_048_576;

        let mut mono_chunk = Vec::with_capacity(MONO_CHUNK.min(len));
        self.with_tagger(|slot| {
            slot.resampler.reset();
            slot.resampled.clear();
            let reserve = slot.resampler.max_output_for(len) + 64;
            slot.resampled.reserve(reserve);
            let mut out = [std::mem::take(&mut slot.resampled)];
            let mut pos = 0usize;
            while pos < len {
                check_cancelled(progress)?;
                let end = (pos + MONO_CHUNK).min(len);
                mono_chunk.clear();
                mono_chunk.extend(
                    left[pos..end]
                        .iter()
                        .zip(&right[pos..end])
                        .map(|(l, r)| 0.5 * (l + r)),
                );
                slot.resampler.push(&[&mono_chunk], &mut out)?;
                pos = end;
            }
            slot.resampler.finish(&mut out)?;
            let mono_32k = out.into_iter().next().unwrap_or_default();
            let res = slot.tagger.score_with_hop_filtered(
                &mono_32k,
                hop,
                |start| window_active_in_mask(start, active_mask),
                &mut |_, _| check_cancelled(progress),
            );
            slot.resampled = if mono_32k.capacity() > MAX_RETAINED_FLOATS {
                Vec::new()
            } else {
                mono_32k
            };
            Ok(res?.max)
        })
    }

    /// Streaming zero-full-copy post-split stem tagging directly from a
    /// memory-mapped finished stem WAV file (O(WINDOW) RAM).
    fn detect_in_mapped_stem(
        &self,
        stem_wav: &MappedWav,
        stem: StemId,
        mode: SplitMode,
        active_mask: &[bool],
        progress: &dyn Progress,
    ) -> Result<Vec<Detection>> {
        let ch = stem_wav.channels();
        let frames = stem_wav.frames();
        let samples = stem_wav.samples();
        let scores =
            self.tag_frames_streaming(frames, Some(active_mask), progress, |s, e, dst| {
                if ch == 2 {
                    dst.extend(
                        samples[s * 2..e * 2]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|pair| 0.5 * (pair[0] + pair[1])),
                    );
                } else {
                    dst.extend_from_slice(&samples[s..e]);
                }
            })?;
        Ok(self.instrument_map.detect_in_stem(&scores, stem, mode))
    }

    /// Tagger maxima for `audio`, with `hop` samples (at 32 kHz) between
    /// windows.
    fn tag_scores(&self, audio: &Stereo, hop: usize, progress: &dyn Progress) -> Result<Vec<f32>> {
        self.tag_slice_scores(&audio.left, &audio.right, hop, None, progress)
    }

    /// The scan run after import: says which instruments are in the song
    /// and suggests a split, in a few seconds, without splitting it.
    ///
    /// The tagger is unreliable on a full mix (it hears "Music" and little
    /// else: 7 % recall for drums), so this does a **preview separation**
    /// instead. Up to three 11 second segments spread through the track
    /// are run through `scnet_small` once each. Vocals, drums and bass are
    /// then judged by how loud each separated stem is relative to the mix
    /// (heard above -30 dB, full confidence from -12 dB), and every stem
    /// loud enough is given to the tagger, restricted to the instrument
    /// families that stem can hold; that is what names guitars, pianos,
    /// synthesizers, strings and so on in "other". Where the tagger also
    /// names the vocals, drums or bass, the two confidences are combined.
    ///
    /// Needs `scnet_small` and the tagger. If either is not installed the
    /// result is [`DetectOutcome::Unavailable`], not an error. There is no
    /// mix-only fallback: its answers were not good enough to show.
    ///
    /// # Errors
    /// `busy` (a split is running; try again afterwards), `cancelled`.
    pub fn detect(&self, mix: &Stereo, progress: &dyn Progress) -> Result<DetectOutcome> {
        let len = mix.len();
        self.detect_segments(
            progress,
            |n| Ok(preview_starts(mix, n)),
            |start, end| {
                let end = end.min(len);
                Ok(Stereo::from_channels(
                    mix.left[start..end].to_vec(),
                    mix.right[start..end].to_vec(),
                ))
            },
        )
    }

    /// Streaming zero-full-copy variant of [`Engine::detect`] operating
    /// directly on a memory-mapped working WAV file.
    pub fn detect_mapped(&self, mix: &MappedWav, progress: &dyn Progress) -> Result<DetectOutcome> {
        let ch = mix.channels();
        let len = mix.frames();
        let samples = mix.samples();
        self.detect_segments(
            progress,
            |n| preview_starts_mapped(mix, n),
            |start, end| {
                let end = end.min(len);
                match ch {
                    1 => Ok(Stereo::from_mono(samples[start..end].to_vec())),
                    2 => Ok(Stereo::from_interleaved(&samples[start * 2..end * 2])),
                    _ => Err(Error::unsupported(
                        "This WAV file has more than two channels",
                    )),
                }
            },
        )
    }

    fn detect_segments(
        &self,
        progress: &dyn Progress,
        choose_starts: impl FnOnce(usize) -> Result<Vec<usize>>,
        slice_excerpt: impl Fn(usize, usize) -> Result<Stereo>,
    ) -> Result<DetectOutcome> {
        // Exactly 10.0 s at 44.1 kHz -> 320,000 samples at 32 kHz (one tagger
        // window, avoiding a 90%-zero-padded second window on 11 s SCNet excerpts).
        const PREVIEW_TAG_SAMPLES: usize = (crate::tagger::WINDOW as u64 * SAMPLE_RATE as u64
            / TAGGER_SAMPLE_RATE as u64) as usize;

        let missing: Vec<String> = [PREVIEW_MODEL, TAGGER_MODEL]
            .into_iter()
            .filter(|id| !self.store.is_installed(id))
            .map(str::to_string)
            .collect();
        if !missing.is_empty() {
            return Ok(DetectOutcome::Unavailable { missing });
        }
        let entry = self.store.manifest().get(PREVIEW_MODEL)?.clone();
        let n = entry.segment_samples;
        let named = [StemId::Vocals, StemId::Drums, StemId::Bass];
        let mut wanted = Vec::with_capacity(named.len());
        for stem in named {
            wanted.push(
                entry
                    .source_index(stem.as_str())
                    .ok_or_else(|| Error::internal("preview model lacks a source"))?,
            );
        }
        let starts = choose_starts(n)?;
        // Per stem: best level relative to the mix, tagger maxima.
        let mut evidence: Vec<(StemId, f32, Option<Vec<f32>>)> = named
            .into_iter()
            .chain([StemId::Other])
            .map(|s| (s, crate::audio::SILENCE_DB, None))
            .collect();

        let mut slot = self.lock_separator()?;
        if !starts.is_empty() {
            self.load_separator(&mut slot, PREVIEW_MODEL)?;
        }
        // Reuse segment I/O buffers across all preview excerpts instead of
        // allocating full `separate_track` accumulators/weights per excerpt.
        let mut seg_l = vec![0f32; n];
        let mut seg_r = vec![0f32; n];
        let mut out: Vec<[Vec<f32>; 2]> = wanted
            .iter()
            .map(|_| [vec![0f32; n], vec![0f32; n]])
            .collect();
        let mut other_l = Vec::with_capacity(n);
        let mut other_r = Vec::with_capacity(n);

        for &start in &starts {
            check_cancelled(progress)?;
            let excerpt = slice_excerpt(start, start + n)?;
            let m = excerpt.len();
            if m == 0 {
                continue;
            }
            let Some(loaded) = slot.as_mut() else {
                return Err(Error::internal("separator slot empty"));
            };
            let (mean, std) = if loaded.model.normalize() {
                normalize_params_stereo(&excerpt)
            } else {
                (0.0f32, 1.0f32)
            };
            let inv_std = 1.0 / std;
            let trim = (n - m) / 2;
            if trim > 0 {
                seg_l[..trim].fill(0.0);
                seg_r[..trim].fill(0.0);
            }
            if mean == 0.0 && inv_std == 1.0 {
                seg_l[trim..trim + m].copy_from_slice(&excerpt.left);
                seg_r[trim..trim + m].copy_from_slice(&excerpt.right);
            } else {
                for ((dl, dr), (&ml, &mr)) in seg_l[trim..trim + m]
                    .iter_mut()
                    .zip(&mut seg_r[trim..trim + m])
                    .zip(excerpt.left.iter().zip(&excerpt.right))
                {
                    *dl = (ml - mean) * inv_std;
                    *dr = (mr - mean) * inv_std;
                }
            }
            if trim + m < n {
                seg_l[trim + m..].fill(0.0);
                seg_r[trim + m..].fill(0.0);
            }
            loaded
                .model
                .run_segment(&seg_l, &seg_r, &wanted, &mut out)?;
            other_l.clear();
            other_l.extend_from_slice(&excerpt.left);
            other_r.clear();
            other_r.extend_from_slice(&excerpt.right);
            for est in &mut out {
                if est[0].len() != n || est[1].len() != n {
                    return Err(Error::internal("preview: model returned a wrong size"));
                }
                for (sl, ol) in est[0][trim..trim + m].iter_mut().zip(&mut other_l) {
                    *sl = *sl * std + mean;
                    *ol -= *sl;
                }
                for (sr, or) in est[1][trim..trim + m].iter_mut().zip(&mut other_r) {
                    *sr = *sr * std + mean;
                    *or -= *sr;
                }
            }

            let mix_energy = energy(&excerpt).max(1e-20);
            let slice_energy = |l: &[f32], r: &[f32]| -> f64 {
                l.iter()
                    .chain(r)
                    .map(|v| f64::from(*v) * f64::from(*v))
                    .sum()
            };
            // Center-crop to 10 s so each stem runs exactly one tagger window.
            let tag_off = m.saturating_sub(PREVIEW_TAG_SAMPLES) / 2;
            let tag_end = (tag_off + PREVIEW_TAG_SAMPLES).min(m);

            for (idx, slot_ev) in evidence.iter_mut().enumerate() {
                let (sl, sr): (&[f32], &[f32]) = if idx < out.len() {
                    (&out[idx][0][trim..trim + m], &out[idx][1][trim..trim + m])
                } else {
                    (&other_l[..], &other_r[..])
                };
                let ratio_db =
                    (10.0 * (slice_energy(sl, sr) / mix_energy).max(1e-20).log10()) as f32;
                slot_ev.1 = slot_ev.1.max(ratio_db);
                if ratio_db <= HEARD_FLOOR_DB {
                    continue;
                }
                let scores = self.tag_slice_scores(
                    &sl[tag_off..tag_end],
                    &sr[tag_off..tag_end],
                    crate::tagger::WINDOW,
                    None,
                    progress,
                )?;
                match &mut slot_ev.2 {
                    Some(best) => {
                        for (b, s) in best.iter_mut().zip(&scores) {
                            *b = b.max(*s);
                        }
                    }
                    none => *none = Some(scores),
                }
            }
        }
        drop(slot);
        Ok(DetectOutcome::Done(report_from_evidence(
            &self.instrument_map,
            &evidence,
            starts.len(),
        )))
    }

    /// Names the instruments inside a separated stem. Only instrument
    /// families that can be in that stem, given `mode`, are considered (a
    /// bass guitar scores highly as "Guitar"). Needs the tagger.
    pub fn detect_in_stem(
        &self,
        stem_audio: &Stereo,
        stem: StemId,
        mode: SplitMode,
        progress: &dyn Progress,
    ) -> Result<Vec<Detection>> {
        // Back-to-back windows: half the work of the reference schedule.
        let scores = self.tag_scores(stem_audio, crate::tagger::WINDOW, progress)?;
        Ok(self.instrument_map.detect_in_stem(&scores, stem, mode))
    }

    /// What `options` needs: the models (with install state and terms),
    /// the bytes still to download and which restricted models need the
    /// user's consent first. Cheap; touches no network.
    pub fn plan(&self, options: SplitOptions) -> Result<SplitPlan> {
        let plan = passes(options);
        let mut models: Vec<ModelStatus> = Vec::new();
        for pass in &plan {
            if !models.iter().any(|m| m.id == pass.model_id) {
                models.push(self.store.status(pass.model_id)?);
            }
        }
        let download_bytes = models
            .iter()
            .filter(|m| !m.installed)
            .map(|m| m.download_bytes)
            .sum();
        let needs_consent = models
            .iter()
            .filter(|m| m.restricted && !m.installed)
            .map(|m| m.id.clone())
            .collect();
        Ok(SplitPlan {
            options,
            models,
            download_bytes,
            needs_consent,
            steps: plan.iter().map(Pass::label).collect(),
        })
    }

    /// Rough processing time in seconds for a track of `duration_sec`,
    /// model loading included, downloads excluded.
    pub fn estimate_seconds(&self, options: SplitOptions, duration_sec: f64) -> Result<f64> {
        let mut total = 0.0;
        for pass in passes(options) {
            self.store.manifest().get(pass.model_id)?;
            total += pass_cost(&pass, duration_sec) + 2.0;
        }
        // The estimate was measured with four fast cores.
        let threads = self.threads().max(1) as f64;
        Ok(total * (4.0 / threads).clamp(0.8, 4.0) + 0.04 * duration_sec)
    }

    fn lock_separator(&self) -> Result<std::sync::MutexGuard<'_, Option<LoadedSeparator>>> {
        match self.separator.try_lock() {
            Ok(g) => Ok(g),
            Err(TryLockError::Poisoned(p)) => Ok(p.into_inner()),
            Err(TryLockError::WouldBlock) => Err(Error::new(
                ErrorCode::Busy,
                "Another split is already running",
            )),
        }
    }

    fn load_separator(&self, slot: &mut Option<LoadedSeparator>, id: &str) -> Result<()> {
        if slot.as_ref().is_some_and(|s| s.id == id) {
            return Ok(());
        }
        // Drop the previous model first: two at once is the difference
        // between fitting in memory and not.
        *slot = None;
        let entry = self.store.manifest().get(id)?;
        let kind = entry
            .kind
            .separator()
            .ok_or_else(|| Error::internal(format!("{id} is not a separation model")))?;
        let verified = self.store.load(id)?;
        let external = verified
            .external
            .as_ref()
            .map(|(n, b)| (n.as_str(), b.clone()));
        let session_cfg = SessionConfig {
            allow_gpu: kind == SeparatorKind::Htdemucs,
            memory_pattern: kind != SeparatorKind::MelbandRoformer,
        };
        let (session, _provider) =
            self.runtime()?
                .session_from_verified_with(&verified.graph, external, session_cfg)?;
        // Free the verified protobuf/weights buffers (up to 463 MB for RoFormer)
        // before allocating STFT scratch buffers.
        drop(verified);
        *slot = Some(LoadedSeparator {
            id: id.to_string(),
            model: open_segment_model_with_threads(
                kind,
                session,
                entry.sources.len(),
                self.threads(),
            )?,
        });
        Ok(())
    }

    /// Splits `mix` (stereo, 44.1 kHz) into stems, in memory.
    ///
    /// The models must be installed (`model_missing` otherwise; see
    /// [`Engine::plan`] and [`ModelStore::install`]). Progress covers
    /// loading and separating. This holds every stem at once; the app path,
    /// [`Engine::split_to_dir`], needs less memory because it writes each
    /// stem out as soon as it exists.
    ///
    /// # Errors
    /// `model_missing`, `busy` (another split is running), `cancelled`,
    /// `out_of_memory`.
    pub fn split(
        &self,
        mix: &Stereo,
        options: SplitOptions,
        progress: &dyn Progress,
    ) -> Result<Split> {
        let plan = passes(options);
        let steps = self.separation_steps(&plan, mix.duration_sec(SAMPLE_RATE))?;
        let tracker = Tracker::new(progress, steps);
        let mut produced: Vec<(StemId, Stereo)> = Vec::new();
        let model_ids = self.run_passes_source(
            TrackSource::Planar(mix),
            options,
            &plan,
            &tracker,
            0,
            &mut |id, audio| {
                produced.push((id, audio));
                Ok(())
            },
        )?;
        // Lane order.
        let mut stems = Vec::with_capacity(produced.len());
        for id in options.mode.stems() {
            if let Some(at) = produced.iter().position(|(s, _)| s == id) {
                stems.push(produced.swap_remove(at));
            }
        }
        Ok(Split { stems, model_ids })
    }

    fn separation_steps(&self, plan: &[Pass], audio_sec: f64) -> Result<Vec<PlannedStep>> {
        let mut steps = Vec::with_capacity(plan.len());
        for pass in plan {
            self.store.manifest().get(pass.model_id)?;
            steps.push(PlannedStep {
                stage: Stage::Separating,
                label: pass.label(),
                // Loading the model is part of the step's weight.
                weight: pass_cost(pass, audio_sec) + 1.0,
            });
        }
        Ok(steps)
    }

    /// Runs the passes of `plan` against either an in-memory `Stereo` or a
    /// zero-copy `MappedWav`. Pass 0 reads straight from `mix` without
    /// materialising `residual` beforehand, cutting peak heap audio memory
    /// during the first model's execution by 1–2 full-track buffers.
    fn run_passes_source(
        &self,
        mix: TrackSource<'_>,
        options: SplitOptions,
        plan: &[Pass],
        tracker: &Tracker<'_>,
        first_step: usize,
        on_stem: &mut dyn FnMut(StemId, Stereo) -> Result<()>,
    ) -> Result<Vec<String>> {
        // Fail early, before any work, if a model is missing.
        for pass in plan {
            if !self.store.is_installed(pass.model_id) {
                let entry = self.store.manifest().get(pass.model_id)?;
                return Err(Error::new(
                    ErrorCode::ModelMissing,
                    format!("The model \u{201c}{}\u{201d} is not installed", entry.name),
                ));
            }
        }
        let mut slot = self.lock_separator()?;
        let len = mix.len();
        let duration_sec = len as f64 / f64::from(SAMPLE_RATE);
        // Materialised lazily right after Pass 0 finishes so it does not sit
        // on the heap alongside Pass 0's accumulators and ORT activations.
        let mut residual: Option<Stereo> = None;
        let mut model_ids = Vec::new();
        for (i, pass) in plan.iter().enumerate() {
            tracker.begin(first_step + i)?;
            let entry = self.store.manifest().get(pass.model_id)?.clone();
            self.load_separator(&mut slot, pass.model_id)?;
            let Some(loaded) = slot.as_mut() else {
                return Err(Error::internal("separator slot empty"));
            };
            let mut wanted = Vec::with_capacity(pass.stems.len());
            for stem in pass.stems {
                wanted.push(entry.source_index(stem.as_str()).ok_or_else(|| {
                    Error::internal(format!("{} has no source {}", entry.id, stem.as_str()))
                })?);
            }
            let stride = entry.stride_samples;
            let total = count_segments(len, stride, 0).max(1);
            // Mel-Band RoFormer holds ~3.6 GiB on CPU and only costs ~0.4 s to
            // reload, so release it after every pass (including cancelled or
            // failed runs) rather than keeping it pinned across SCNet/Demucs or
            // after an early exit.
            let drop_after = duration_sec > 300.0 || entry.kind == ModelKind::MelbandRoformer;
            // Load time counts as the first few percent of the step.
            let result = tracker.update(0.03).and_then(|()| {
                let src = match (pass.input, residual.as_ref()) {
                    (PassInput::Mix, _) => match &mix {
                        TrackSource::Planar(s) => TrackSource::Planar(s),
                        TrackSource::Mapped(m) => TrackSource::Mapped(m),
                    },
                    (PassInput::Residual, Some(r)) => TrackSource::Planar(r),
                    (PassInput::Residual, None) => match &mix {
                        TrackSource::Planar(s) => TrackSource::Planar(s),
                        TrackSource::Mapped(m) => TrackSource::Mapped(m),
                    },
                };
                separate_track_source(
                    loaded.model.as_mut(),
                    src,
                    stride,
                    &wanted,
                    0,
                    &mut |done, _| tracker.update(0.03 + 0.97 * done as f64 / total as f64),
                )
            });
            if drop_after || result.is_err() {
                *slot = None;
            }
            let stems = result?;
            model_ids.push(entry.id.clone());
            let res = match &mut residual {
                Some(r) => r,
                None => {
                    let built = match &mix {
                        TrackSource::Planar(s) => (*s).clone(),
                        TrackSource::Mapped(m) => m.to_stereo()?,
                    };
                    residual.insert(built)
                }
            };
            for (stem, audio) in pass.stems.iter().zip(stems) {
                res.subtract(&audio);
                on_stem(*stem, audio)?;
            }
        }
        drop(slot);
        let final_residual = match residual {
            Some(r) => r,
            None => match &mix {
                TrackSource::Planar(s) => (*s).clone(),
                TrackSource::Mapped(m) => m.to_stereo()?,
            },
        };
        on_stem(remainder_stem(options.mode), final_residual)?;
        Ok(model_ids)
    }

    /// The whole job behind `start_split`: optionally download missing
    /// models, split, measure every stem, name what is inside it, and write
    /// each stem to `out_dir` as `<stem id>.wav` (32-bit float, 44.1 kHz
    /// stereo; written to a temporary name and renamed, so a file under
    /// its final name is always complete).
    ///
    /// Each stem is measured, written and released as soon as the model
    /// pass that makes it has finished, so at most one pass's stems are in
    /// memory at a time.
    ///
    /// Progress is one monotonic fraction across all stages, with a label
    /// and step counts per stage and an ETA once there is history.
    ///
    /// # Errors
    /// `terms_required` (a needed restricted model is missing and
    /// `accept_restricted` is false; nothing is downloaded), `model_missing`
    /// (missing and `download_missing` is false), `offline`,
    /// `model_download_failed`, `busy`, `cancelled`, `disk_full`,
    /// `out_of_memory`.
    pub fn split_to_dir(
        &self,
        mix: &Stereo,
        request: SplitRequest,
        out_dir: &Path,
        progress: &dyn Progress,
    ) -> Result<SplitResult> {
        self.split_to_dir_with_sync(mix, request, out_dir, true, progress)
    }

    /// Staging-aware variant of [`Engine::split_to_dir`]. Passing `sync = false`
    /// skips per-stem `fsync` calls inside an uncommitted staging folder.
    pub fn split_to_dir_with_sync(
        &self,
        mix: &Stereo,
        request: SplitRequest,
        out_dir: &Path,
        sync: bool,
        progress: &dyn Progress,
    ) -> Result<SplitResult> {
        self.split_source_to_dir(TrackSource::Planar(mix), request, out_dir, sync, progress)
    }

    /// Zero-initial-copy variant of [`Engine::split_to_dir_with_sync`] that
    /// reads Pass 0 straight from a memory-mapped working WAV and avoids
    /// duplicating `mix` on the heap.
    pub fn split_mapped_to_dir_with_sync(
        &self,
        mix: &MappedWav,
        request: SplitRequest,
        out_dir: &Path,
        sync: bool,
        progress: &dyn Progress,
    ) -> Result<SplitResult> {
        self.split_source_to_dir(TrackSource::Mapped(mix), request, out_dir, sync, progress)
    }

    fn split_source_to_dir(
        &self,
        mix: TrackSource<'_>,
        request: SplitRequest,
        out_dir: &Path,
        sync: bool,
        progress: &dyn Progress,
    ) -> Result<SplitResult> {
        let started = Instant::now();
        let options = request.options;
        let plan = passes(options);
        let split_plan = self.plan(options)?;
        let missing: Vec<&ModelStatus> =
            split_plan.models.iter().filter(|m| !m.installed).collect();
        if !missing.is_empty() {
            if let Some(m) = missing.iter().find(|m| m.restricted)
                && !request.accept_restricted
            {
                return Err(Error::new(
                    ErrorCode::TermsRequired,
                    format!(
                        "\u{201c}{}\u{201d} has licence terms that need to be accepted first",
                        m.name
                    ),
                ));
            }
            if !request.download_missing {
                return Err(Error::new(
                    ErrorCode::ModelMissing,
                    format!(
                        "The model \u{201c}{}\u{201d} is not installed",
                        missing[0].name
                    ),
                ));
            }
        }

        let audio_sec = mix.len() as f64 / f64::from(SAMPLE_RATE);
        let mut steps = Vec::new();
        for m in &missing {
            steps.push(PlannedStep {
                stage: Stage::Downloading,
                label: format!("Downloading {}", m.name),
                // Assume a few MB per second; only the ratio matters.
                weight: m.download_bytes as f64 / 4.0e6 + 1.0,
            });
        }
        let downloads = steps.len();
        steps.extend(self.separation_steps(&plan, audio_sec)?);
        // Each pass streams its stems straight to disk alongside stats/peaks;
        // `analyze_step` covers post-split instrument tagging and the final
        // step marks completion.
        let analyze_step = steps.len();
        steps.push(PlannedStep {
            stage: Stage::Analyzing,
            label: "Checking the stems".into(),
            weight: 0.3 + 0.006 * audio_sec,
        });
        steps.push(PlannedStep {
            stage: Stage::Writing,
            label: "Saving stems".into(),
            weight: 0.2 + 0.002 * audio_sec,
        });
        let tracker = Tracker::new(progress, steps);

        // Stage 1: downloads.
        for (i, m) in missing.iter().enumerate() {
            tracker.begin(i)?;
            struct Bridge<'a, 'b>(&'a Tracker<'b>);
            impl DownloadObserver for Bridge<'_, '_> {
                fn progress(&self, _id: &str, received: u64, total: u64) {
                    let _ = self.0.update(received as f64 / total.max(1) as f64);
                }
                fn is_cancelled(&self) -> bool {
                    self.0.sink().is_cancelled()
                }
            }
            self.store
                .install(&m.id, request.accept_restricted, &Bridge(&tracker))?;
        }

        // Stages 2 to 4: stream every pass directly to staged WAV files while
        // computing StemStats, 100 ms activity masks, and 960-bucket peaks in
        // O(segment_len) audio memory regardless of track length.
        std::fs::create_dir_all(out_dir).map_err(|e| Error::from_write(&e, out_dir))?;
        let mix_rms = match &mix {
            TrackSource::Planar(s) => precompute_mix_rms(s, SAMPLE_RATE),
            TrackSource::Mapped(m) => {
                precompute_mix_rms_interleaved(m.samples(), usize::from(m.channels()), SAMPLE_RATE)
            }
        };
        let remainder = remainder_stem(options.mode);
        let tag = request.tag_stems && self.store.is_installed(TAGGER_MODEL);

        // Fail early, before any work, if a model is missing.
        for pass in &plan {
            if !self.store.is_installed(pass.model_id) {
                let entry = self.store.manifest().get(pass.model_id)?;
                return Err(Error::new(
                    ErrorCode::ModelMissing,
                    format!("The model \u{201c}{}\u{201d} is not installed", entry.name),
                ));
            }
        }

        let len = mix.len();
        let duration_sec = len as f64 / f64::from(SAMPLE_RATE);
        let mut slot = self.lock_separator()?;
        let mut model_ids = Vec::with_capacity(plan.len());
        let staged = run_streaming_plan_to_dir(
            mix,
            &plan,
            remainder,
            out_dir,
            sync,
            &mix_rms,
            &mut |pass_idx, pass, run_pass| {
                tracker.begin(downloads + pass_idx)?;
                let entry = self.store.manifest().get(pass.model_id)?.clone();
                self.load_separator(&mut slot, pass.model_id)?;
                let Some(loaded) = slot.as_mut() else {
                    return Err(Error::internal("separator slot empty"));
                };
                let mut wanted = Vec::with_capacity(pass.stems.len());
                for stem in pass.stems {
                    wanted.push(entry.source_index(stem.as_str()).ok_or_else(|| {
                        Error::internal(format!("{} has no source {}", entry.id, stem.as_str()))
                    })?);
                }
                let stride = entry.stride_samples;
                let total = count_segments(len, stride, 0).max(1);
                // Mel-Band RoFormer holds ~3.6 GiB on CPU and only costs ~0.4 s
                // to reload, so release it after every pass (including cancelled
                // or failed runs).
                let drop_after = duration_sec > 300.0 || entry.kind == ModelKind::MelbandRoformer;
                let res = tracker.update(0.03).and_then(|()| {
                    run_pass(loaded.model.as_mut(), stride, &wanted, &mut |done, _| {
                        tracker.update(0.03 + 0.97 * done as f64 / total as f64)
                    })
                });
                if drop_after || res.is_err() {
                    *slot = None;
                }
                res?;
                model_ids.push(entry.id);
                Ok(())
            },
        )?;

        // Stage 3: post-split instrument tagging, opening one finished stem
        // WAV via MappedWav at a time and dropping it before moving on.
        // Keep `slot` held through tagging (strict `separator -> tagger` lock
        // order) so no concurrent `split_to_disk` call can overwrite `output_dir`
        // while we read back the freshly written stems.
        tracker.begin(analyze_step)?;
        let (mut results, tagging_failure) =
            self.tag_stems(staged, options.mode, tag, &tracker, progress)?;
        drop(slot);

        tracker.begin(analyze_step + 1)?;
        tracker.update(1.0)?;
        // Lane order.
        results.sort_by_key(|r| options.mode.stems().iter().position(|s| *s == r.id));
        Ok(SplitResult {
            stems: results,
            model_ids,
            elapsed_sec: started.elapsed().as_secs_f64(),
            tagging_failure,
        })
    }

    /// Names the instruments in each finished stem that has something in it
    /// (if `tag`). The names are an extra on top of stems that are already
    /// on disk, so when the tagger fails, that stem and the rest go without
    /// and the reason is returned alongside. Only a cancel is an error.
    fn tag_stems(
        &self,
        staged: Vec<StagedStem>,
        mode: SplitMode,
        tag: bool,
        tracker: &Tracker<'_>,
        progress: &dyn Progress,
    ) -> Result<(Vec<StemResult>, Option<String>)> {
        let present_count = staged.iter().filter(|s| tag && s.stats.present).count();
        let mut tagged_done = 0usize;
        let mut failure: Option<String> = None;
        let mut results: Vec<StemResult> = Vec::with_capacity(staged.len());
        for s in staged {
            check_cancelled(progress)?;
            let mut contains = Vec::new();
            if tag && s.stats.present && failure.is_none() {
                match self.detect_in_stem_file(&s, mode, progress) {
                    Ok(detections) => contains = detections,
                    Err(e) if e.is_cancelled() => return Err(e),
                    Err(e) => {
                        failure = Some(match e.detail() {
                            Some(detail) => format!("{e} ({detail})"),
                            None => e.to_string(),
                        });
                    }
                }
                tagged_done += 1;
                tracker.update(tagged_done as f64 / present_count as f64)?;
            }
            results.push(StemResult {
                id: s.id,
                path: s.path,
                stats: s.stats,
                contains,
                peaks_960: Some(s.peaks_960),
            });
        }
        Ok((results, failure))
    }

    fn detect_in_stem_file(
        &self,
        stem: &StagedStem,
        mode: SplitMode,
        progress: &dyn Progress,
    ) -> Result<Vec<Detection>> {
        let mapped = MappedWav::open(&stem.path)?;
        mapped.advise_sequential();
        self.detect_in_mapped_stem(&mapped, stem.id, mode, &stem.active_mask, progress)
    }

    /// Measures one stem (see [`analyze_stem`]); `mix` sharpens the
    /// "audible" decision and should be passed when available.
    pub fn analyze(&self, stem: &Stereo, mix: Option<&Stereo>) -> StemStats {
        analyze_stereo(stem, mix, SAMPLE_RATE)
    }
}

/// Returns true when the 10 s 32 kHz tagger window starting at `start` overlaps
/// at least one active 100 ms frame in `active_mask` (or when no mask is given).
fn window_active_in_mask(start: usize, active_mask: Option<&[bool]>) -> bool {
    // 100 ms at 32 kHz = 3,200 samples (exact integer ratio to 4,410 @ 44.1 kHz).
    const MASK_STEP_32K: usize = TAGGER_SAMPLE_RATE as usize / 10;
    match active_mask {
        None | Some([]) => true,
        Some(mask) => {
            let first = start / MASK_STEP_32K;
            let last = (start + crate::tagger::WINDOW)
                .div_ceil(MASK_STEP_32K)
                .min(mask.len());
            first < last && mask[first..last].iter().any(|&a| a)
        }
    }
}

/// Memory-mapped intermediate residual WAV with RAII cleanup.
///
/// Field declaration order matters: Rust drops fields top-to-bottom, so
/// `mapped` is always unmapped BEFORE `_temp` removes the scratch file
/// (required on Windows, where deleting a mapped file fails).
struct MappedScratchWav {
    mapped: MappedWav,
    _temp: TempFile,
}

struct StagedStem {
    id: StemId,
    path: PathBuf,
    stats: StemStats,
    active_mask: Vec<bool>,
    peaks_960: Vec<u8>,
}

struct StreamingStemWriter<'a> {
    id: StemId,
    path: PathBuf,
    writer: WavWriter,
    analyzer: StreamingStemAnalyzer<'a>,
    peaks: StreamingPeaks,
}

impl<'a> StreamingStemWriter<'a> {
    fn create(id: StemId, out_dir: &Path, frames: usize, mix_rms: &'a [f32]) -> Result<Self> {
        let path = out_dir.join(format!("{}.wav", id.as_str()));
        let writer = WavWriter::create(&path, SAMPLE_RATE)?;
        Ok(Self {
            id,
            path,
            writer,
            analyzer: StreamingStemAnalyzer::new(frames, SAMPLE_RATE, Some(mix_rms)),
            peaks: StreamingPeaks::new(frames, 960),
        })
    }

    fn push(&mut self, left: &[f32], right: &[f32]) -> Result<()> {
        self.writer.write_planar(left, right)?;
        self.analyzer.push(left, right);
        self.peaks.push(left, right);
        Ok(())
    }

    fn finish(self, sync: bool) -> Result<StagedStem> {
        if sync {
            self.writer.finish()?;
        } else {
            self.writer.finish_nosync()?;
        }
        let (stats, active_mask) = self.analyzer.finish();
        let peaks_960 = self.peaks.finish_bytes();
        Ok(StagedStem {
            id: self.id,
            path: self.path,
            stats,
            active_mask,
            peaks_960,
        })
    }
}

enum ResidualTarget<'a> {
    Scratch(WavWriter),
    Final(Box<StreamingStemWriter<'a>>),
}

struct PassDiskSink<'a> {
    stems: Vec<StreamingStemWriter<'a>>,
    residual_base: TrackSource<'a>,
    residual_target: ResidualTarget<'a>,
    res_l: Vec<f32>,
    res_r: Vec<f32>,
}

impl FrameSink for PassDiskSink<'_> {
    fn write_frames(&mut self, start: usize, stems: &[(&[f32], &[f32])]) -> Result<()> {
        debug_assert!(!stems.is_empty(), "separation pass must request >= 1 stem");
        let block_len = stems.first().map_or(0, |(l, _)| l.len());
        self.res_l.resize(block_len, 0.0);
        self.res_r.resize(block_len, 0.0);
        // Subtract in exact `pass.stems` order from the incoming residual base
        // (kept strictly separate from the model input so `PassInput::Mix` on a
        // later pass still preserves exact mix conservation).
        self.residual_base
            .copy_raw(start, &mut self.res_l, &mut self.res_r);

        for (sw, &(l, r)) in self.stems.iter_mut().zip(stems) {
            sw.push(l, r)?;
            for (rl, &sl) in self.res_l.iter_mut().zip(l) {
                *rl -= sl;
            }
            for (rr, &sr) in self.res_r.iter_mut().zip(r) {
                *rr -= sr;
            }
        }

        match &mut self.residual_target {
            ResidualTarget::Scratch(w) => w.write_planar(&self.res_l, &self.res_r)?,
            ResidualTarget::Final(rem) => rem.push(&self.res_l, &self.res_r)?,
        }
        Ok(())
    }
}

type RunStreamingPassFn<'a> = &'a mut dyn FnMut(
    &mut dyn SegmentModel,
    usize,
    &[usize],
    &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<()>;

/// Executes every pass in `plan` in streaming mode (`O(segment_len)` heap RAM),
/// writing each stem WAV + computing exact stats/peaks incrementally and passing
/// intermediate residuals between passes via RAII-guarded scratch WAVs.
fn run_streaming_plan_to_dir(
    mix: TrackSource<'_>,
    plan: &[Pass],
    remainder: StemId,
    out_dir: &Path,
    sync: bool,
    mix_rms: &[f32],
    execute_pass: &mut dyn FnMut(usize, &Pass, RunStreamingPassFn<'_>) -> Result<()>,
) -> Result<Vec<StagedStem>> {
    let len = mix.len();
    if plan.is_empty() {
        let mut rem = StreamingStemWriter::create(remainder, out_dir, len, mix_rms)?;
        let mut buf_l = vec![0.0f32; 65_536.min(len)];
        let mut buf_r = vec![0.0f32; 65_536.min(len)];
        let mut pos = 0usize;
        while pos < len {
            let take = buf_l.len().min(len - pos);
            mix.copy_raw(pos, &mut buf_l[..take], &mut buf_r[..take]);
            rem.push(&buf_l[..take], &buf_r[..take])?;
            pos += take;
        }
        return Ok(vec![rem.finish(sync)?]);
    }

    let mut staged: Vec<StagedStem> =
        Vec::with_capacity(plan.iter().map(|p| p.stems.len()).sum::<usize>() + 1);
    let mut prev_scratch: Option<MappedScratchWav> = None;

    for (i, pass) in plan.iter().enumerate() {
        debug_assert!(!pass.stems.is_empty(), "plan pass has no stems");
        let is_last = i + 1 == plan.len();
        let mut stem_writers = Vec::with_capacity(pass.stems.len());
        for &stem_id in pass.stems {
            stem_writers.push(StreamingStemWriter::create(stem_id, out_dir, len, mix_rms)?);
        }
        let residual_target = if is_last {
            ResidualTarget::Final(Box::new(StreamingStemWriter::create(
                remainder, out_dir, len, mix_rms,
            )?))
        } else {
            let scratch_hint = out_dir.join(format!(".residual-p{i}.wav"));
            ResidualTarget::Scratch(WavWriter::create(&scratch_hint, SAMPLE_RATE)?)
        };

        let next_scratch = {
            let mix_ref = match &mix {
                TrackSource::Planar(s) => TrackSource::Planar(s),
                TrackSource::Mapped(m) => TrackSource::Mapped(m),
            };
            let residual_base = match prev_scratch.as_ref() {
                Some(sc) => TrackSource::Mapped(&sc.mapped),
                None => match &mix {
                    TrackSource::Planar(s) => TrackSource::Planar(s),
                    TrackSource::Mapped(m) => TrackSource::Mapped(m),
                },
            };
            let model_src = match (pass.input, prev_scratch.as_ref()) {
                (PassInput::Mix, _) => mix_ref,
                (PassInput::Residual, Some(sc)) => TrackSource::Mapped(&sc.mapped),
                (PassInput::Residual, None) => mix_ref,
            };
            let mut sink = PassDiskSink {
                stems: stem_writers,
                residual_base,
                residual_target,
                res_l: Vec::new(),
                res_r: Vec::new(),
            };

            let mut runner = |model: &mut dyn SegmentModel,
                              stride: usize,
                              wanted: &[usize],
                              on_seg: &mut dyn FnMut(usize, usize) -> Result<()>|
             -> Result<()> {
                let src = match &model_src {
                    TrackSource::Planar(s) => TrackSource::Planar(s),
                    TrackSource::Mapped(m) => TrackSource::Mapped(m),
                };
                separate_track_streaming(model, src, stride, wanted, 0, &mut sink, on_seg)
            };
            execute_pass(i, pass, &mut runner)?;

            for sw in sink.stems {
                staged.push(sw.finish(sync)?);
            }
            match sink.residual_target {
                ResidualTarget::Scratch(w) => {
                    let temp = w.finish_as_temp()?;
                    let mapped = MappedWav::open(temp.path())?;
                    mapped.advise_sequential();
                    Some(MappedScratchWav {
                        mapped,
                        _temp: temp,
                    })
                }
                ResidualTarget::Final(rem) => {
                    staged.push(rem.finish(sync)?);
                    None
                }
            }
        };

        // Drop the previous pass's scratch map & unlink its file immediately.
        prev_scratch = next_scratch;
    }

    drop(prev_scratch);
    Ok(staged)
}

/// Waveform overview of a working file, straight from a memory map.
pub fn peaks_for_file(path: &Path, buckets: usize) -> Result<Peaks> {
    let wav = MappedWav::open(path)?;
    wav.advise_sequential();
    Ok(compute_peaks(
        wav.samples(),
        usize::from(wav.channels()),
        buckets,
    ))
}

/// Exports one working file to `dst` in `format`.
pub fn export_file(
    src: &Path,
    format: ExportFormat,
    dst: &Path,
    progress: &dyn Progress,
) -> Result<()> {
    check_cancelled(progress)?;
    let wav = MappedWav::open(src)?;
    if format == ExportFormat::Wav32f && wav.is_f32() {
        let ch = wav.channels();
        if ch == 0 || ch > 2 {
            return Err(Error::new(
                ErrorCode::UnsupportedFormat,
                "Only mono and stereo audio can be exported",
            ));
        }
        if std::fs::metadata(dst).is_ok_and(|m| m.is_dir()) {
            return Err(Error::from_write(
                &std::io::Error::from(std::io::ErrorKind::IsADirectory),
                dst,
            ));
        }
        // Release the mapping before copying/cloning so Windows never sees a
        // conflicting open handle and macOS APFS can clonefile in <1 ms.
        drop(wav);
        return crate::wav::copy_file_atomic(src, dst).map_err(|e| Error::from_write(&e, dst));
    }
    wav.advise_sequential();
    export_audio(
        wav.samples(),
        wav.channels(),
        wav.sample_rate(),
        format,
        dst,
        progress,
    )
}

/// Exports several working files mixed together, each with a gain in dB
/// (the mixer's current levels), to `dst` in `format`. All sources must be
/// stereo at the same rate.
pub fn export_mixdown(
    sources: &[(&Path, f32)],
    format: ExportFormat,
    dst: &Path,
    progress: &dyn Progress,
) -> Result<()> {
    let mut maps = Vec::with_capacity(sources.len());
    for (path, _) in sources {
        let m = MappedWav::open(path)?;
        m.advise_sequential();
        maps.push(m);
    }
    let Some(first) = maps.first() else {
        return Err(Error::new(
            ErrorCode::NotFound,
            "There is nothing to mix down",
        ));
    };
    let rate = first.sample_rate();
    if maps
        .iter()
        .any(|m| m.channels() != 2 || m.sample_rate() != rate)
    {
        return Err(Error::internal("mixdown sources differ in format"));
    }
    check_cancelled(progress)?;
    let inputs: Vec<(&[f32], f32)> = maps
        .iter()
        .zip(sources)
        .map(|(m, (_, g))| (m.samples(), *g))
        .collect();
    export_mixdown_streaming(&inputs, rate, format, dst, progress)
}

/// Which provider a session would use is an implementation detail of the
/// runtime; re-exported here for `AppInfo`.
pub type ExecutionProvider = Provider;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::separate::pipeline::Quality;
    use crate::testutil::TempDir;

    fn engine(dir: &TempDir) -> Engine {
        Engine::new(EngineConfig::new(dir.path().join("models"))).unwrap()
    }

    #[test]
    fn engine_is_send_and_sync_and_cheap() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Engine>();
        let dir = TempDir::new("engine-new");
        let t0 = Instant::now();
        let e = engine(&dir);
        assert!(t0.elapsed().as_millis() < 500);
        assert!(e.models().dir().is_dir());
        assert!(e.threads() >= 1);
        e.configure(Acceleration::Cpu, 3);
        assert_eq!(e.threads(), 3);
        e.unload();
    }

    #[test]
    fn plan_reports_models_downloads_and_consent() {
        let dir = TempDir::new("engine-plan");
        let e = engine(&dir);
        let band = e
            .plan(SplitOptions {
                mode: SplitMode::Band,
                quality: Quality::Fast,
            })
            .unwrap();
        assert_eq!(band.models.len(), 1);
        assert_eq!(band.models[0].id, "scnet_small");
        assert!(!band.models[0].installed && !band.models[0].restricted);
        assert!(band.needs_consent.is_empty());
        assert_eq!(band.steps, vec!["Separating vocals, drums and bass"]);

        let all = e
            .plan(SplitOptions {
                mode: SplitMode::All,
                quality: Quality::Best,
            })
            .unwrap();
        let ids: Vec<&str> = all.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["scnet_large", "htdemucs_6s"]);
        assert_eq!(all.needs_consent, vec!["htdemucs_6s"]);
        let six = &all.models[1];
        assert!(six.restricted && six.terms.as_deref().is_some_and(|t| !t.is_empty()));
        assert_eq!(six.source, "Meta");
        assert_eq!(
            all.download_bytes,
            all.models.iter().map(|m| m.download_bytes).sum::<u64>()
        );
        // Serialises with the contract's field names.
        let v = serde_json::to_value(&all).unwrap();
        assert!(v["models"][1]["restricted"].as_bool().unwrap());
        assert!(v.get("downloadBytes").is_some() && v.get("needsConsent").is_some());

        let secs = e
            .estimate_seconds(
                SplitOptions {
                    mode: SplitMode::Band,
                    quality: Quality::Best,
                },
                240.0,
            )
            .unwrap();
        let fast = e
            .estimate_seconds(
                SplitOptions {
                    mode: SplitMode::Band,
                    quality: Quality::Fast,
                },
                240.0,
            )
            .unwrap();
        let studio = e
            .estimate_seconds(
                SplitOptions {
                    mode: SplitMode::All,
                    quality: Quality::Studio,
                },
                240.0,
            )
            .unwrap();
        assert!(
            studio > secs && secs > fast && fast > 1.0,
            "{studio} {secs} {fast}"
        );
        let studio_plan = e
            .plan(SplitOptions {
                mode: SplitMode::All,
                quality: Quality::Studio,
            })
            .unwrap();
        let s_ids: Vec<&str> = studio_plan.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            s_ids,
            ["melband_roformer_vocals", "scnet_large", "htdemucs_6s"]
        );
    }

    #[test]
    fn missing_models_and_terms_are_reported_before_any_work() {
        let dir = TempDir::new("engine-missing");
        let e = engine(&dir);
        let mix = Stereo::silence(44_100);
        let out = dir.path().join("out");
        let fast = SplitOptions {
            mode: SplitMode::Band,
            quality: Quality::Fast,
        };
        let err = e
            .split(&mix, fast, &crate::progress::NoProgress)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ModelMissing);
        let err = e
            .split_to_dir(
                &mix,
                SplitRequest::new(fast),
                &out,
                &crate::progress::NoProgress,
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ModelMissing);
        // A plan with the restricted model: consent comes first, even with
        // downloads enabled, and nothing is fetched.
        let all = SplitOptions {
            mode: SplitMode::All,
            quality: Quality::Fast,
        };
        let mut req = SplitRequest::new(all);
        req.download_missing = true;
        let err = e
            .split_to_dir(&mix, req, &out, &crate::progress::NoProgress)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::TermsRequired);
        assert!(!out.exists());
        assert_eq!(std::fs::read_dir(e.models().dir()).unwrap().count(), 0);
        // Detection without the tagger.
        match e.detect(&mix, &crate::progress::NoProgress).unwrap() {
            DetectOutcome::Unavailable { missing } => {
                assert_eq!(
                    missing,
                    vec![PREVIEW_MODEL.to_string(), TAGGER_MODEL.to_string()]
                );
            }
            other => panic!("expected unavailable, got {other:?}"),
        }
        let v = serde_json::to_value(DetectOutcome::Unavailable {
            missing: vec!["x".into()],
        })
        .unwrap();
        assert_eq!(v["status"], "unavailable");
    }

    #[test]
    fn preview_segments_are_spread_loud_and_distinct() {
        let n = 485_100usize;
        let tone = |frames: usize, amp: f32| -> Vec<f32> {
            (0..frames).map(|i| amp * (i as f32 * 0.05).sin()).collect()
        };
        // Silence and empty tracks: nothing to analyse.
        assert!(preview_starts(&Stereo::new(), n).is_empty());
        assert!(preview_starts(&Stereo::silence(n * 5), n).is_empty());
        assert!(preview_starts(&Stereo::silence(1000), n).is_empty());
        // Shorter than one segment: the whole thing, once.
        assert_eq!(
            preview_starts(&Stereo::from_mono(tone(n / 2, 0.3)), n),
            vec![0]
        );
        // Between one and two segments: one, in the middle.
        let s = preview_starts(&Stereo::from_mono(tone(n * 3 / 2, 0.3)), n);
        assert_eq!(s.len(), 1);
        // A four minute track: three, in order, inside the track, apart.
        let len = 44_100 * 240;
        let starts = preview_starts(&Stereo::from_mono(tone(len, 0.3)), n);
        assert_eq!(starts.len(), 3);
        assert!(starts.windows(2).all(|w| w[1] >= w[0] + n / 2));
        assert!(starts.iter().all(|s| s + n <= len));
        for (s, f) in starts.iter().zip([0.25, 0.5, 0.75]) {
            let centre = (*s + n / 2) as f64 / len as f64;
            assert!((centre - f).abs() < 0.06, "{centre} vs {f}");
        }
        // Loud only in the last third: quiet spots are skipped, the loud
        // part is found.
        let mut x = vec![0.0f32; len];
        for (i, v) in x.iter_mut().enumerate().skip(len * 2 / 3) {
            *v = 0.3 * (i as f32 * 0.05).sin();
        }
        let starts = preview_starts(&Stereo::from_mono(x), n);
        assert!(!starts.is_empty() && starts.len() <= 2, "{starts:?}");
        assert!(starts.iter().all(|s| s + n > len * 2 / 3));
    }

    #[test]
    fn evidence_becomes_detections() {
        use crate::tagger::NUM_CLASSES;
        let map = InstrumentMap::builtin().unwrap();
        assert_eq!(energy_confidence(-40.0), 0.0);
        assert_eq!(energy_confidence(-30.0), 0.0);
        assert!((energy_confidence(-21.0) - 0.5).abs() < 1e-6);
        assert_eq!(energy_confidence(-3.0), 1.0);

        let probs = |set: &[(usize, f32)]| {
            let mut p = vec![0f32; NUM_CLASSES];
            for (i, v) in set {
                p[*i] = *v;
            }
            Some(p)
        };
        // Class indices from the built-in map: 32 Male vocals, 140 Guitar,
        // 141 Electric guitar, 153 Piano, 162 Drum kit.
        let evidence = vec![
            // Vocals loud and named by the tagger: confidences combine.
            (StemId::Vocals, -8.0, probs(&[(32, 0.6)])),
            // Drums clearly there, but the tagger is unsure: energy speaks.
            (StemId::Drums, -15.0, probs(&[(162, 0.02)])),
            // Bass stem is only bleed; even a confident tagger is ignored.
            (StemId::Bass, -38.0, probs(&[(142, 0.9)])),
            // "Other" holds a guitar; the vocal class there is not its family.
            (
                StemId::Other,
                -10.0,
                probs(&[(141, 0.45), (140, 0.5), (32, 0.9)]),
            ),
        ];
        let r = report_from_evidence(&map, &evidence, 3);
        assert!(r.vocals_heard && r.drums_heard && !r.bass_heard);
        assert_eq!(r.segments, 3);
        assert_eq!(r.suggested_mode, SplitMode::All, "a guitar was heard");
        let find = |family| {
            r.detections
                .iter()
                .filter(|d| d.family == family)
                .collect::<Vec<_>>()
        };
        let vocals = find(StemId::Vocals);
        assert_eq!(vocals.len(), 1);
        assert_eq!(vocals[0].label, "Male vocals");
        assert!(
            (vocals[0].confidence - 1.0).abs() < 1e-6,
            "energy alone is already full"
        );
        let drums = find(StemId::Drums);
        assert_eq!(drums.len(), 1);
        assert_eq!(drums[0].label, "Drums");
        assert!((drums[0].confidence - energy_confidence(-15.0)).abs() < 1e-6);
        assert!(find(StemId::Bass).is_empty());
        let guitar = find(StemId::Guitar);
        assert_eq!(guitar.len(), 1, "the umbrella class is collapsed");
        assert_eq!(guitar[0].label, "Electric guitar");
        assert!(
            r.detections
                .windows(2)
                .all(|w| w[0].confidence >= w[1].confidence)
        );
        assert!(
            r.detections
                .iter()
                .all(|d| (0.0..=1.0).contains(&d.confidence))
        );

        // Nothing but drums and bass: band, and "no vocals" is reported.
        let evidence = vec![
            (StemId::Vocals, -45.0, None),
            (StemId::Drums, -5.0, probs(&[(162, 0.8)])),
            (StemId::Bass, -9.0, None),
            (StemId::Other, -50.0, None),
        ];
        let r = report_from_evidence(&map, &evidence, 2);
        assert!(!r.vocals_heard && r.drums_heard && r.bass_heard);
        assert_eq!(r.suggested_mode, SplitMode::Band);
        // A silent track.
        let r = report_from_evidence(&map, &[], 0);
        assert!(r.detections.is_empty() && r.suggested_mode == SplitMode::Band);
    }

    #[test]
    fn file_helpers_work_on_working_files() {
        use crate::wav::write_wav_f32;
        let dir = TempDir::new("engine-files");
        let a = dir.path().join("a.wav");
        let b = dir.path().join("b.wav");
        let tone = |amp: f32| Stereo::from_channels(vec![amp; 4_410], vec![-amp; 4_410]);
        write_wav_f32(&a, &tone(0.5), SAMPLE_RATE).unwrap();
        write_wav_f32(&b, &tone(0.25), SAMPLE_RATE).unwrap();
        let p = peaks_for_file(&a, 10).unwrap();
        assert_eq!(p.buckets, 10);
        assert_eq!(&p.data[..2], &[-64, 64]);
        let out = dir.path().join("mix.wav");
        export_mixdown(
            &[(&a, 0.0), (&b, 0.0)],
            ExportFormat::Wav32f,
            &out,
            &crate::progress::NoProgress,
        )
        .unwrap();
        let mixed = crate::wav::read_wav(&out, u64::MAX).unwrap().samples;
        assert!((mixed[0] - 0.75).abs() < 1e-6 && (mixed[1] + 0.75).abs() < 1e-6);
        let single = dir.path().join("a16.wav");
        export_file(
            &a,
            ExportFormat::Wav16,
            &single,
            &crate::progress::NoProgress,
        )
        .unwrap();
        assert_eq!(
            crate::wav::read_wav(&single, u64::MAX).unwrap().spec.frames,
            4_410
        );
        assert!(
            export_mixdown(&[], ExportFormat::Wav16, &out, &crate::progress::NoProgress).is_err()
        );
    }

    #[test]
    fn remove_model_refuses_while_busy_and_unloads_before_deleting() {
        let dir = TempDir::new("engine-remove");
        let e = engine(&dir);
        let entry = e.models().manifest().get(PREVIEW_MODEL).unwrap().clone();
        let file_path = e.models().dir().join(&entry.file.name);
        std::fs::write(&file_path, b"placeholder").unwrap();

        // While inference holds the separator lock, remove_model refuses with
        // `busy` and leaves the file untouched.
        let guard = e.separator.lock().unwrap();
        let err = e.remove_model(PREVIEW_MODEL).unwrap_err();
        assert_eq!(err.code(), ErrorCode::Busy);
        assert!(file_path.exists());
        drop(guard);

        // Once idle, remove_model deletes the file cleanly.
        e.remove_model(PREVIEW_MODEL).unwrap();
        assert!(!file_path.exists());
    }

    #[test]
    fn a_broken_tagger_does_not_lose_the_finished_stems() {
        let dir = TempDir::new("engine-tagger");
        let e = engine(&dir);
        // The right size, but not the right contents.
        let entry = e.models().manifest().get(TAGGER_MODEL).unwrap().clone();
        let tagger = std::fs::File::create(e.models().dir().join(&entry.file.name)).unwrap();
        tagger.set_len(entry.file.size_bytes).unwrap();
        assert!(e.models().is_installed(TAGGER_MODEL));

        let tone: Vec<f32> = (0..88_200).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let audio = Stereo::from_channels(tone.clone(), tone);
        let staged = || -> Vec<StagedStem> {
            [StemId::Vocals, StemId::Instrumental]
                .into_iter()
                .map(|id| {
                    let path = dir.path().join(format!("{}.wav", id.as_str()));
                    crate::wav::write_wav_f32(&path, &audio, SAMPLE_RATE).unwrap();
                    StagedStem {
                        id,
                        path,
                        stats: analyze_stereo(&audio, None, SAMPLE_RATE),
                        active_mask: Vec::new(),
                        peaks_960: Vec::new(),
                    }
                })
                .collect()
        };
        let steps = vec![PlannedStep {
            stage: Stage::Analyzing,
            label: "Checking the stems".into(),
            weight: 1.0,
        }];
        let progress = crate::progress::NoProgress;
        let tracker = Tracker::new(&progress, steps.clone());
        let (stems, failure) = e
            .tag_stems(staged(), SplitMode::Vocals, true, &tracker, &progress)
            .unwrap();
        assert_eq!(stems.len(), 2);
        assert!(
            stems
                .iter()
                .all(|s| s.stats.present && s.contains.is_empty())
        );
        assert!(stems.iter().all(|s| s.path.exists()));
        assert!(failure.unwrap().contains("damaged"));

        // A cancel is still a cancel.
        let cancelled = crate::progress::CancelFlag::new();
        let tracker = Tracker::new(&progress, steps);
        cancelled.cancel();
        let err = e
            .tag_stems(staged(), SplitMode::Vocals, true, &tracker, &cancelled)
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Cancelled);
    }

    #[test]
    fn streaming_plan_to_dir_matches_in_memory_bit_exact() {
        use crate::analyze::analyze_stereo_with_activity;
        use crate::peaks::compute_peaks_planar_bytes;
        use crate::separate::chunk::testing::GainModel;
        use crate::separate::pipeline::{GuitarPianoSource, passes_with};
        use crate::wav::{read_wav_stereo, write_wav_f32};

        let make_mix = |frames: usize| -> Stereo {
            let mut l = Vec::with_capacity(frames);
            let mut r = Vec::with_capacity(frames);
            for i in 0..frames {
                // Includes >1.0 headroom spikes to ensure float32 preservation.
                let s = if i % 199 == 0 {
                    1.35
                } else {
                    0.6 * (i as f32 * 0.041).sin()
                };
                l.push(s);
                r.push(-s * 0.7 + 0.05 * (i as f32 * 0.017).cos());
            }
            Stereo::from_channels(l, r)
        };

        let gains_for = |pass: &Pass| -> Vec<f32> {
            pass.stems
                .iter()
                .enumerate()
                .map(|(k, _)| 0.18 + 0.07 * k as f32)
                .collect()
        };

        let plans = [
            (
                SplitMode::Vocals,
                Quality::Fast,
                GuitarPianoSource::Residual,
            ),
            (SplitMode::Band, Quality::Fast, GuitarPianoSource::Residual),
            (SplitMode::All, Quality::Fast, GuitarPianoSource::Residual),
            (
                SplitMode::Band,
                Quality::Studio,
                GuitarPianoSource::Residual,
            ),
            (SplitMode::All, Quality::Best, GuitarPianoSource::Residual),
            (SplitMode::All, Quality::Studio, GuitarPianoSource::Residual),
            // Ensures PassInput::Mix on Pass 1 still subtracts from incoming residual.
            (SplitMode::All, Quality::Best, GuitarPianoSource::Mix),
        ];

        for (mode, quality, gp_src) in plans {
            let plan = passes_with(SplitOptions { mode, quality }, gp_src);
            let remainder = remainder_stem(mode);
            for frames in [0usize, 100, 12_000] {
                let mix = make_mix(frames);
                let mix_rms = precompute_mix_rms(&mix, SAMPLE_RATE);

                // Buffered in-memory reference matching run_passes_source semantics.
                let mut ref_stems: Vec<(StemId, Stereo)> = Vec::new();
                let mut residual = mix.clone();
                for pass in &plan {
                    let wanted: Vec<usize> = (0..pass.stems.len()).collect();
                    let mut model = GainModel {
                        n: 64,
                        gains: gains_for(pass),
                        calls: 0,
                        seen_nonzero: vec![],
                    };
                    let src = match pass.input {
                        PassInput::Mix => &mix,
                        PassInput::Residual => &residual,
                    };
                    let produced = separate_track_source(
                        &mut model,
                        TrackSource::Planar(src),
                        48,
                        &wanted,
                        0,
                        &mut |_, _| Ok(()),
                    )
                    .unwrap();
                    for (&id, audio) in pass.stems.iter().zip(produced) {
                        residual.subtract(&audio);
                        ref_stems.push((id, audio));
                    }
                }
                ref_stems.push((remainder, residual));

                // Streaming disk execution from MappedWav.
                let dir = TempDir::new("engine-stream-parity");
                let mix_path = dir.path().join("mix.wav");
                write_wav_f32(&mix_path, &mix, SAMPLE_RATE).unwrap();
                let mapped_mix = MappedWav::open(&mix_path).unwrap();
                let out_dir = dir.path().join("out");
                std::fs::create_dir_all(&out_dir).unwrap();

                let staged = run_streaming_plan_to_dir(
                    TrackSource::Mapped(&mapped_mix),
                    &plan,
                    remainder,
                    &out_dir,
                    false,
                    &mix_rms,
                    &mut |_idx, pass, run_pass| {
                        let wanted: Vec<usize> = (0..pass.stems.len()).collect();
                        let mut model = GainModel {
                            n: 64,
                            gains: gains_for(pass),
                            calls: 0,
                            seen_nonzero: vec![],
                        };
                        run_pass(&mut model, 48, &wanted, &mut |_, _| Ok(()))
                    },
                )
                .unwrap();

                // Verify zero leftover scratch/temp files in out_dir.
                let mut files: Vec<String> = std::fs::read_dir(&out_dir)
                    .unwrap()
                    .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect();
                files.sort();
                assert_eq!(
                    files.len(),
                    ref_stems.len(),
                    "unexpected scratch files in out_dir: {files:?}"
                );

                // Bit-exact comparison of WAV audio, StemStats, active_mask, and peaks_960.
                for (id, ref_audio) in &ref_stems {
                    let st = staged
                        .iter()
                        .find(|s| s.id == *id)
                        .expect("missing staged stem");
                    let (disk_audio, rate) = read_wav_stereo(&st.path, u64::MAX).unwrap();
                    assert_eq!(rate, SAMPLE_RATE);
                    assert_eq!(
                        disk_audio
                            .left
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        ref_audio
                            .left
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "left bits mismatch mode={mode:?} quality={quality:?} gp={gp_src:?} frames={frames} stem={id:?}"
                    );
                    assert_eq!(
                        disk_audio
                            .right
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        ref_audio
                            .right
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "right bits mismatch mode={mode:?} quality={quality:?} gp={gp_src:?} frames={frames} stem={id:?}"
                    );
                    let (want_stats, want_mask) =
                        analyze_stereo_with_activity(ref_audio, Some(&mix_rms), SAMPLE_RATE);
                    let want_peaks = compute_peaks_planar_bytes(ref_audio, 960);
                    assert_eq!(st.stats, want_stats);
                    assert_eq!(st.active_mask, want_mask);
                    assert_eq!(st.peaks_960, want_peaks);
                }
            }
        }
    }

    #[test]
    fn export_file_converts_pcm_wav_to_wav32f_instead_of_raw_copy() {
        use crate::wav::{SampleFormat, read_wav};

        let dir = TempDir::new("engine-export-pcm-to-32f");
        let pcm16 = dir.path().join("in16.wav");
        let samples = vec![0.5f32, -0.5, 0.25, -0.25, 0.0, 0.0];
        export_audio(
            &samples,
            2,
            SAMPLE_RATE,
            ExportFormat::Wav16,
            &pcm16,
            &crate::progress::NoProgress,
        )
        .unwrap();
        let out32 = dir.path().join("out32f.wav");
        export_file(
            &pcm16,
            ExportFormat::Wav32f,
            &out32,
            &crate::progress::NoProgress,
        )
        .unwrap();
        let back = read_wav(&out32, u64::MAX).unwrap();
        assert_eq!(back.spec.format, SampleFormat::F32);
        assert_eq!(back.spec.frames, 3);
        for (a, b) in back.samples.iter().zip(&samples) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn streaming_plan_cancellation_cleans_up_all_scratch_and_partial_files() {
        use crate::separate::chunk::testing::GainModel;

        let plan = passes(SplitOptions {
            mode: SplitMode::All,
            quality: Quality::Studio,
        });
        assert_eq!(
            plan.len(),
            3,
            "Studio+All exercises 3 passes and 2 scratch residuals"
        );
        let remainder = remainder_stem(SplitMode::All);
        let frames = 2_000usize;
        let mix = Stereo::from_channels(
            (0..frames).map(|i| 0.4 * (i as f32 * 0.03).sin()).collect(),
            (0..frames).map(|i| 0.4 * (i as f32 * 0.05).cos()).collect(),
        );
        let mix_rms = precompute_mix_rms(&mix, SAMPLE_RATE);

        // Cancel mid-way through Pass 1 (while Pass 0's MappedScratchWav is
        // live and Pass 1's stem/residual WavWriters have open `.part` files).
        let dir = TempDir::new("engine-stream-cancel");
        let out_dir = dir.path().join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let err = run_streaming_plan_to_dir(
            TrackSource::Planar(&mix),
            &plan,
            remainder,
            &out_dir,
            false,
            &mix_rms,
            &mut |idx, pass, run_pass| {
                let wanted: Vec<usize> = (0..pass.stems.len()).collect();
                let mut model = GainModel {
                    n: 64,
                    gains: vec![0.25; pass.stems.len()],
                    calls: 0,
                    seen_nonzero: vec![],
                };
                run_pass(&mut model, 48, &wanted, &mut |done, _| {
                    if idx == 1 && done == 3 {
                        Err(Error::cancelled())
                    } else {
                        Ok(())
                    }
                })
            },
        )
        .err()
        .expect("mid-pass cancellation must fail");
        assert!(err.is_cancelled());

        // Pass 0's committed `vocals.wav` may exist, but ZERO `.part` or
        // `.residual-*` temp files may remain in `out_dir`.
        let leftover: Vec<String> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".part") || name.starts_with(".residual"))
            .collect();
        assert!(
            leftover.is_empty(),
            "leaked scratch/partial files after cancellation: {leftover:?}"
        );

        // Also exercise Planar and Mapped mono sources through streaming plan.
        let mono_path = dir.path().join("mono.wav");
        let mut mw = WavWriter::create_with_channels(&mono_path, SAMPLE_RATE, 1).unwrap();
        mw.write_interleaved(&mix.left).unwrap();
        mw.finish_nosync().unwrap();
        let mapped_mono = MappedWav::open(&mono_path).unwrap();
        let mono_rms = precompute_mix_rms_interleaved(mapped_mono.samples(), 1, SAMPLE_RATE);
        let mono_out = dir.path().join("mono-out");
        std::fs::create_dir_all(&mono_out).unwrap();
        let staged = run_streaming_plan_to_dir(
            TrackSource::Mapped(&mapped_mono),
            &plan,
            remainder,
            &mono_out,
            false,
            &mono_rms,
            &mut |_idx, pass, run_pass| {
                let wanted: Vec<usize> = (0..pass.stems.len()).collect();
                let mut model = GainModel {
                    n: 64,
                    gains: vec![0.2; pass.stems.len()],
                    calls: 0,
                    seen_nonzero: vec![],
                };
                run_pass(&mut model, 48, &wanted, &mut |_, _| Ok(()))
            },
        )
        .unwrap();
        assert_eq!(staged.len(), 6);
        let mono_leftover: Vec<String> = std::fs::read_dir(&mono_out)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".part") || name.starts_with(".residual"))
            .collect();
        assert!(mono_leftover.is_empty(), "{mono_leftover:?}");
    }
}
