//! Per-stem measurements: level, how much of the song the stem is audible
//! in, a loudness envelope for the lane, and whether the stem is there at
//! all.
//!
//! All inputs are interleaved samples so the same code runs on in-memory
//! buffers and on a memory-mapped working file.

/// Number of bins in [`StemStats::activity`]; `ACTIVITY_BINS` in the UI
/// contract.
pub const ACTIVITY_BINS: usize = 240;

/// Window used to decide "audible right now": 100 ms at 44.1 kHz.
const WINDOW_FRAMES: usize = 4_410;

/// A window counts as audible when its RMS is above this level...
const ACTIVE_FLOOR_DB: f32 = -50.0;
/// ...and, when the mix is known, no more than this far below the mix in
/// the same window. Separation models leave faint bleed of the whole mix
/// in every stem; a relative gate keeps that from reading as "playing".
const ACTIVE_BELOW_MIX_DB: f32 = 30.0;

/// The envelope maps this level to 0 and full scale to 1.
const ENVELOPE_FLOOR_DB: f32 = -60.0;

/// A stem is `present` only if it is audible for at least this share of the
/// song...
const PRESENT_MIN_ACTIVE: f32 = 0.02;
/// ...or for at least this many seconds in total (a short solo in a long
/// song is still a real part)...
const PRESENT_MIN_ACTIVE_SEC: f32 = 4.0;
/// ...and its overall level is above this.
const PRESENT_MIN_RMS_DB: f32 = -55.0;

/// Measurements of one stem. Field for field the numeric part of `StemInfo`
/// in the UI contract.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StemStats {
    /// False when there is next to nothing in the stem.
    pub present: bool,
    /// Share of the song where the stem is audible, `0..=1`.
    pub active_fraction: f32,
    /// Highest absolute sample, in dBFS (floored at -120).
    pub peak_db: f32,
    /// RMS over the whole stem, in dBFS (floored at -120).
    pub rms_db: f32,
    /// Loudness envelope: [`ACTIVITY_BINS`] values in `0..=1`.
    pub activity: Vec<f32>,
}

/// Sum of squares and peak of frames `start..end`.
type Window<'a> = &'a dyn Fn(usize, usize) -> (f64, f32);

fn analyze_core(
    frames: usize,
    channels: usize,
    sample_rate: u32,
    stem: Window<'_>,
    mix_rms: Option<&[f32]>,
    mut active_windows: Option<&mut Vec<bool>>,
) -> StemStats {
    if frames == 0 {
        return StemStats {
            present: false,
            active_fraction: 0.0,
            peak_db: crate::audio::SILENCE_DB,
            rms_db: crate::audio::SILENCE_DB,
            activity: vec![0.0; ACTIVITY_BINS],
        };
    }
    let rms_of = |sum_sq: f64, count: usize| (sum_sq / count.max(1) as f64).sqrt() as f32;
    let bin_bounds = |b: usize| -> (usize, usize) {
        let s = ((b as u128 * frames as u128 / ACTIVITY_BINS as u128) as usize).min(frames - 1);
        let mut e = ((b as u128 + 1) * frames as u128 / ACTIVITY_BINS as u128) as usize;
        if e <= s {
            e = s + 1;
        }
        (s, e)
    };

    // Single pass over the stem combining 100 ms active-window gating and 240
    // activity-envelope bins cleanly at overlapping interval boundaries.
    let window = (WINDOW_FRAMES as u64 * u64::from(sample_rate.max(1)) / 44_100).max(1) as usize;
    if let Some(mask) = active_windows.as_mut() {
        mask.clear();
        mask.reserve(frames.div_ceil(window));
    }
    let floor = crate::audio::db_to_gain(ACTIVE_FLOOR_DB);
    let rel = crate::audio::db_to_gain(-ACTIVE_BELOW_MIX_DB);
    let mut windows = 0usize;
    let mut active = 0usize;
    let mut total_sq = 0f64;
    let mut peak = 0f32;

    let mut activity = vec![0.0f32; ACTIVITY_BINS];
    let mut w_start = 0usize;
    let mut w_end = window.min(frames);
    let mut w_sq = 0f64;
    let mut b_idx = 0usize;
    let (mut b_start, mut b_end) = bin_bounds(0);
    let mut b_sq = 0f64;

    let mut pos = 0usize;
    while pos < frames {
        let next = w_end.min(b_end);
        let (seg_sq, seg_peak) = stem(pos, next);
        total_sq += seg_sq;
        peak = peak.max(seg_peak);
        w_sq += seg_sq;
        b_sq += seg_sq;
        pos = next;

        if pos == w_end {
            let w = rms_of(w_sq, (w_end - w_start) * channels);
            let mut is_active = w > floor;
            if is_active && let Some(mix_vals) = mix_rms {
                let m = mix_vals.get(windows).copied().unwrap_or(0.0);
                is_active = w > m * rel;
            }
            windows += 1;
            if is_active {
                active += 1;
            }
            if let Some(mask) = active_windows.as_mut() {
                mask.push(is_active);
            }
            w_start = w_end;
            w_end = (w_start + window).min(frames);
            w_sq = 0.0;
        }

        while b_idx < ACTIVITY_BINS && pos >= b_end {
            let db = crate::audio::amplitude_to_db(rms_of(b_sq, (b_end - b_start) * channels));
            activity[b_idx] = ((db - ENVELOPE_FLOOR_DB) / -ENVELOPE_FLOOR_DB).clamp(0.0, 1.0);
            b_idx += 1;
            b_sq = 0.0;
            if b_idx < ACTIVITY_BINS {
                (b_start, b_end) = bin_bounds(b_idx);
                if b_start < pos {
                    // Sub-frame tail when `frames < ACTIVITY_BINS`: exact slice fallback.
                    let (sub_sq, _) = stem(b_start, b_end);
                    b_sq = sub_sq;
                }
            }
        }
    }
    let active_fraction = active as f32 / windows.max(1) as f32;
    let active_sec = active as f32 * window as f32 / sample_rate.max(1) as f32;

    let rms_db = crate::audio::amplitude_to_db(rms_of(total_sq, frames * channels));
    let present = rms_db > PRESENT_MIN_RMS_DB
        && (active_fraction >= PRESENT_MIN_ACTIVE || active_sec >= PRESENT_MIN_ACTIVE_SEC);

    StemStats {
        present,
        active_fraction,
        peak_db: crate::audio::amplitude_to_db(peak),
        rms_db,
        activity,
    }
}

fn slice_window(samples: &[f32]) -> (f64, f32) {
    let mut sum = 0f64;
    let mut peak = 0f32;
    for &v in samples {
        sum += f64::from(v) * f64::from(v);
        peak = peak.max(v.abs());
    }
    (sum, peak)
}

/// Length in frames of one active-gating window at `sample_rate` (100 ms).
pub(crate) fn activity_window_frames(sample_rate: u32) -> usize {
    (WINDOW_FRAMES as u64 * u64::from(sample_rate.max(1)) / 44_100).max(1) as usize
}

/// Precomputes the per-window RMS of interleaved `mix` (`channels` channels)
/// once, avoiding a full-track copy when operating directly on a `MappedWav`.
pub fn precompute_mix_rms_interleaved(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
) -> Vec<f32> {
    let channels = channels.max(1);
    let frames = samples.len() / channels;
    if frames == 0 {
        return Vec::new();
    }
    let window = activity_window_frames(sample_rate);
    let mut out = Vec::with_capacity(frames.div_ceil(window));
    let mut start = 0usize;
    while start < frames {
        let end = (start + window).min(frames);
        let (sq, _) = slice_window(&samples[start * channels..end * channels]);
        let count = (end - start) * channels;
        out.push((sq / count.max(1) as f64).sqrt() as f32);
        start = end;
    }
    out
}

/// Precomputes the per-window RMS of planar stereo `mix` once so analyzing all
/// stems against it does not rescan `mix` 6 times.
pub fn precompute_mix_rms(mix: &crate::audio::Stereo, sample_rate: u32) -> Vec<f32> {
    let frames = mix.len();
    if frames == 0 {
        return Vec::new();
    }
    let window = activity_window_frames(sample_rate);
    let mut out = Vec::with_capacity(frames.div_ceil(window));
    let mut start = 0usize;
    while start < frames {
        let end = (start + window).min(frames);
        let (l, _) = slice_window(&mix.left[start..end]);
        let (r, _) = slice_window(&mix.right[start..end]);
        let count = (end - start) * 2;
        out.push(((l + r) / count.max(1) as f64).sqrt() as f32);
        start = end;
    }
    out
}

/// Measures a stem.
///
/// `stem` is interleaved with `channels` channels at `sample_rate`. `mix`,
/// when given, is the original mix in the same layout; it sharpens the
/// "audible" decision (see the module constants) and should be passed
/// whenever it is available.
pub fn analyze_stem(
    stem: &[f32],
    mix: Option<&[f32]>,
    channels: usize,
    sample_rate: u32,
) -> StemStats {
    let channels = channels.max(1);
    let frames = stem.len() / channels;
    let stem_window = |s: usize, e: usize| slice_window(&stem[s * channels..e * channels]);
    let mix = mix.filter(|m| m.len() >= frames * channels);
    let mix_rms =
        mix.map(|m| precompute_mix_rms_interleaved(&m[..frames * channels], channels, sample_rate));
    analyze_core(
        frames,
        channels,
        sample_rate,
        &stem_window,
        mix_rms.as_deref(),
        None,
    )
}

/// [`analyze_stem`] for planar stereo, using a precomputed `mix_rms` slice
/// from [`precompute_mix_rms`], also returning the per-100ms active-window mask.
pub fn analyze_stereo_with_activity(
    stem: &crate::audio::Stereo,
    mix_rms: Option<&[f32]>,
    sample_rate: u32,
) -> (StemStats, Vec<bool>) {
    let frames = stem.len();
    let stem_window = |s: usize, e: usize| {
        let (l, lp) = slice_window(&stem.left[s..e]);
        let (r, rp) = slice_window(&stem.right[s..e]);
        (l + r, lp.max(rp))
    };
    let mut active_mask = Vec::new();
    let stats = analyze_core(
        frames,
        2,
        sample_rate,
        &stem_window,
        mix_rms,
        Some(&mut active_mask),
    );
    (stats, active_mask)
}

/// [`analyze_stem`] for planar stereo, using a precomputed `mix_rms` slice
/// from [`precompute_mix_rms`].
pub fn analyze_stereo_with_mix_rms(
    stem: &crate::audio::Stereo,
    mix_rms: Option<&[f32]>,
    sample_rate: u32,
) -> StemStats {
    let frames = stem.len();
    let stem_window = |s: usize, e: usize| {
        let (l, lp) = slice_window(&stem.left[s..e]);
        let (r, rp) = slice_window(&stem.right[s..e]);
        (l + r, lp.max(rp))
    };
    analyze_core(frames, 2, sample_rate, &stem_window, mix_rms, None)
}

/// Incremental planar stereo analyzer producing bit-exact [`StemStats`] and
/// per-100 ms active-window masks while holding only O(1) sample memory.
///
/// Tracks shorter than [`ACTIVITY_BINS`] frames buffer into a tiny (<2 KiB)
/// scratch stereo pair and delegate to [`analyze_stereo_with_activity`] so
/// repeated sub-frame envelope bins match identically.
pub struct StreamingStemAnalyzer<'a> {
    frames: usize,
    sample_rate: u32,
    mix_rms: Option<&'a [f32]>,
    window: usize,
    floor: f32,
    rel: f32,
    tiny: Option<(Vec<f32>, Vec<f32>)>,
    pos: usize,
    w_start: usize,
    w_end: usize,
    w_sq: f64,
    windows: usize,
    active: usize,
    active_mask: Vec<bool>,
    b_idx: usize,
    b_start: usize,
    b_end: usize,
    b_sq: f64,
    activity: Vec<f32>,
    total_sq: f64,
    peak: f32,
    seg_l_sq: f64,
    seg_r_sq: f64,
    seg_peak: f32,
}

impl<'a> StreamingStemAnalyzer<'a> {
    #[inline]
    fn bin_bounds(frames: usize, b: usize) -> (usize, usize) {
        let s = ((b as u128 * frames as u128 / ACTIVITY_BINS as u128) as usize).min(frames - 1);
        let mut e = ((b as u128 + 1) * frames as u128 / ACTIVITY_BINS as u128) as usize;
        if e <= s {
            e = s + 1;
        }
        (s, e)
    }

    /// Creates a streaming analyzer for a planar stereo stem of `frames` frames.
    pub fn new(frames: usize, sample_rate: u32, mix_rms: Option<&'a [f32]>) -> Self {
        let window = activity_window_frames(sample_rate);
        if frames < ACTIVITY_BINS {
            return StreamingStemAnalyzer {
                frames,
                sample_rate,
                mix_rms,
                window,
                floor: crate::audio::db_to_gain(ACTIVE_FLOOR_DB),
                rel: crate::audio::db_to_gain(-ACTIVE_BELOW_MIX_DB),
                tiny: Some((Vec::with_capacity(frames), Vec::with_capacity(frames))),
                pos: 0,
                w_start: 0,
                w_end: 0,
                w_sq: 0.0,
                windows: 0,
                active: 0,
                active_mask: Vec::new(),
                b_idx: 0,
                b_start: 0,
                b_end: 0,
                b_sq: 0.0,
                activity: vec![0.0; ACTIVITY_BINS],
                total_sq: 0.0,
                peak: 0.0,
                seg_l_sq: 0.0,
                seg_r_sq: 0.0,
                seg_peak: 0.0,
            };
        }
        let (b_start, b_end) = Self::bin_bounds(frames, 0);
        StreamingStemAnalyzer {
            frames,
            sample_rate,
            mix_rms,
            window,
            floor: crate::audio::db_to_gain(ACTIVE_FLOOR_DB),
            rel: crate::audio::db_to_gain(-ACTIVE_BELOW_MIX_DB),
            tiny: None,
            pos: 0,
            w_start: 0,
            w_end: window.min(frames),
            w_sq: 0.0,
            windows: 0,
            active: 0,
            active_mask: Vec::with_capacity(frames.div_ceil(window)),
            b_idx: 0,
            b_start,
            b_end,
            b_sq: 0.0,
            activity: vec![0.0; ACTIVITY_BINS],
            total_sq: 0.0,
            peak: 0.0,
            seg_l_sq: 0.0,
            seg_r_sq: 0.0,
            seg_peak: 0.0,
        }
    }

    /// Feeds the next contiguous planar stereo slice.
    pub fn push(&mut self, left: &[f32], right: &[f32]) {
        let n = left.len().min(right.len());
        if let Some((tl, tr)) = self.tiny.as_mut() {
            let take = n.min(self.frames.saturating_sub(tl.len()));
            tl.extend_from_slice(&left[..take]);
            tr.extend_from_slice(&right[..take]);
            self.pos = tl.len();
            return;
        }
        let rms_of = |sum_sq: f64, count: usize| (sum_sq / count.max(1) as f64).sqrt() as f32;
        let mut off = 0usize;
        while off < n && self.pos < self.frames {
            let next = self.w_end.min(self.b_end);
            let take = (next - self.pos).min(n - off);
            // Accumulate left and right square sums separately across push
            // boundaries and combine once at `next = min(w_end, b_end)` to
            // match `analyze_stereo_with_activity` bit-for-bit.
            for &v in &left[off..off + take] {
                self.seg_l_sq += f64::from(v) * f64::from(v);
                self.seg_peak = self.seg_peak.max(v.abs());
            }
            for &v in &right[off..off + take] {
                self.seg_r_sq += f64::from(v) * f64::from(v);
                self.seg_peak = self.seg_peak.max(v.abs());
            }
            off += take;
            self.pos += take;

            if self.pos == next {
                let seg_sq = self.seg_l_sq + self.seg_r_sq;
                self.total_sq += seg_sq;
                self.peak = self.peak.max(self.seg_peak);
                self.w_sq += seg_sq;
                self.b_sq += seg_sq;
                self.seg_l_sq = 0.0;
                self.seg_r_sq = 0.0;
                self.seg_peak = 0.0;

                if self.pos == self.w_end {
                    let w = rms_of(self.w_sq, (self.w_end - self.w_start) * 2);
                    let mut is_active = w > self.floor;
                    if is_active && let Some(mix_vals) = self.mix_rms {
                        let m = mix_vals.get(self.windows).copied().unwrap_or(0.0);
                        is_active = w > m * self.rel;
                    }
                    self.windows += 1;
                    if is_active {
                        self.active += 1;
                    }
                    self.active_mask.push(is_active);
                    self.w_start = self.w_end;
                    self.w_end = (self.w_start + self.window).min(self.frames);
                    self.w_sq = 0.0;
                }

                if self.b_idx < ACTIVITY_BINS && self.pos == self.b_end {
                    let db = crate::audio::amplitude_to_db(rms_of(
                        self.b_sq,
                        (self.b_end - self.b_start) * 2,
                    ));
                    self.activity[self.b_idx] =
                        ((db - ENVELOPE_FLOOR_DB) / -ENVELOPE_FLOOR_DB).clamp(0.0, 1.0);
                    self.b_idx += 1;
                    self.b_sq = 0.0;
                    if self.b_idx < ACTIVITY_BINS {
                        (self.b_start, self.b_end) = Self::bin_bounds(self.frames, self.b_idx);
                    }
                }
            }
        }
    }

    /// Completes analysis and returns `(StemStats, active_mask)`.
    pub fn finish(self) -> (StemStats, Vec<bool>) {
        debug_assert_eq!(self.pos, self.frames, "streaming analyzer finished short");
        if let Some((tl, tr)) = self.tiny {
            let stereo = crate::audio::Stereo::from_channels(tl, tr);
            return analyze_stereo_with_activity(&stereo, self.mix_rms, self.sample_rate);
        }
        let rms_of = |sum_sq: f64, count: usize| (sum_sq / count.max(1) as f64).sqrt() as f32;
        let active_fraction = self.active as f32 / self.windows.max(1) as f32;
        let active_sec = self.active as f32 * self.window as f32 / self.sample_rate.max(1) as f32;
        let rms_db = crate::audio::amplitude_to_db(rms_of(self.total_sq, self.frames * 2));
        let present = rms_db > PRESENT_MIN_RMS_DB
            && (active_fraction >= PRESENT_MIN_ACTIVE || active_sec >= PRESENT_MIN_ACTIVE_SEC);
        (
            StemStats {
                present,
                active_fraction,
                peak_db: crate::audio::amplitude_to_db(self.peak),
                rms_db,
                activity: self.activity,
            },
            self.active_mask,
        )
    }
}

/// [`analyze_stem`] for planar stereo, without copying anything.
pub fn analyze_stereo(
    stem: &crate::audio::Stereo,
    mix: Option<&crate::audio::Stereo>,
    sample_rate: u32,
) -> StemStats {
    let frames = stem.len();
    let mix_rms = mix
        .filter(|m| m.len() >= frames)
        .map(|m| precompute_mix_rms(m, sample_rate));
    analyze_stereo_with_mix_rms(stem, mix_rms.as_deref(), sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frames: usize, amp: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = amp * (i as f32 * 0.05).sin();
            v.push(s);
            v.push(s);
        }
        v
    }

    #[test]
    fn full_scale_tone() {
        let s = tone(44_100 * 4, 1.0);
        let st = analyze_stem(&s, None, 2, 44_100);
        assert!(st.present);
        assert!((st.active_fraction - 1.0).abs() < 1e-6);
        assert!(st.peak_db > -0.1 && st.peak_db <= 0.0);
        assert!((st.rms_db + 3.01).abs() < 0.05, "{}", st.rms_db);
        assert_eq!(st.activity.len(), ACTIVITY_BINS);
        assert!(st.activity.iter().all(|v| *v > 0.9 && *v <= 1.0));
    }

    #[test]
    fn silence_and_empty() {
        let st = analyze_stem(&vec![0.0; 44_100 * 2], None, 2, 44_100);
        assert!(!st.present);
        assert_eq!(st.active_fraction, 0.0);
        assert_eq!(st.peak_db, -120.0);
        assert_eq!(st.rms_db, -120.0);
        assert!(st.activity.iter().all(|v| *v == 0.0));
        let st = analyze_stem(&[], None, 2, 44_100);
        assert!(!st.present);
        assert_eq!(st.activity.len(), ACTIVITY_BINS);
    }

    #[test]
    fn half_active_and_envelope_shape() {
        // 10 s: silent first half, tone in the second half.
        let mut s = vec![0.0f32; 44_100 * 5 * 2];
        s.extend(tone(44_100 * 5, 0.5));
        let st = analyze_stem(&s, None, 2, 44_100);
        assert!(st.present);
        assert!(
            (st.active_fraction - 0.5).abs() < 0.02,
            "{}",
            st.active_fraction
        );
        assert!(st.activity[..118].iter().all(|v| *v == 0.0));
        assert!(st.activity[122..].iter().all(|v| *v > 0.8));
    }

    #[test]
    fn faint_bleed_is_not_present() {
        // The "stem" is the mix 40 dB down: bleed, not an instrument.
        let mix = tone(44_100 * 6, 0.8);
        let stem: Vec<f32> = mix.iter().map(|v| v * 0.01).collect();
        let with_mix = analyze_stem(&stem, Some(&mix), 2, 44_100);
        assert_eq!(with_mix.active_fraction, 0.0);
        assert!(!with_mix.present);
        // Without the mix for reference the absolute floor still lets it
        // through as "audible" (it is -45 dBFS); that is why callers pass
        // the mix.
        let alone = analyze_stem(&stem, None, 2, 44_100);
        assert!(alone.active_fraction > 0.9);
    }

    #[test]
    fn short_solo_in_long_song_counts() {
        // 5 s of playing in a 10 minute track is under 2% but is a real part.
        let mut s = vec![0.0f32; 44_100 * 595 * 2];
        s.extend(tone(44_100 * 5, 0.5));
        let st = analyze_stem(&s, None, 2, 44_100);
        assert!(st.active_fraction < 0.02);
        assert!(st.present);
        // One second is not enough.
        let mut s = vec![0.0f32; 44_100 * 599 * 2];
        s.extend(tone(44_100, 0.5));
        assert!(!analyze_stem(&s, None, 2, 44_100).present);
    }

    #[test]
    fn planar_and_interleaved_agree() {
        use crate::audio::Stereo;
        let mut s = vec![0.0f32; 44_100 * 3 * 2];
        s.extend(tone(44_100 * 4, 0.4));
        let mix: Vec<f32> = s.iter().map(|v| v * 1.5 + 0.01).collect();
        let a = analyze_stem(&s, Some(&mix), 2, 44_100);
        let b = analyze_stereo(
            &Stereo::from_interleaved(&s),
            Some(&Stereo::from_interleaved(&mix)),
            44_100,
        );
        assert_eq!(a, b);
        assert_eq!(
            analyze_stem(&s, None, 2, 44_100),
            analyze_stereo(&Stereo::from_interleaved(&s), None, 44_100)
        );
        assert!(!analyze_stereo(&Stereo::new(), None, 44_100).present);
    }

    #[test]
    fn serialises_like_the_contract() {
        let st = analyze_stem(&tone(4_410, 0.5), None, 2, 44_100);
        let v = serde_json::to_value(&st).unwrap();
        assert!(v.get("activeFraction").is_some());
        assert!(v.get("peakDb").is_some());
        assert!(v.get("rmsDb").is_some());
        assert_eq!(v["activity"].as_array().unwrap().len(), ACTIVITY_BINS);
    }

    #[test]
    fn streaming_analyzer_matches_batch_bit_exact() {
        use crate::audio::Stereo;

        let chunks = [1usize, 7, 13, 251, 4_409, 4_410, 4_411, 7_777];
        for len in [0usize, 1, 50, 239, 240, 241, 4_410, 4_411, 20_000, 95_000] {
            let mut left = Vec::with_capacity(len);
            let mut right = Vec::with_capacity(len);
            for i in 0..len {
                let amp = if i < len / 3 {
                    0.002
                } else if i < 2 * len / 3 {
                    0.6
                } else {
                    1.25 // headroom above 0 dBFS
                };
                left.push(amp * (i as f32 * 0.037).sin());
                right.push(amp * (i as f32 * 0.071 + 0.5).cos());
            }
            let stem = Stereo::from_channels(left, right);
            let mix = Stereo::from_channels(
                stem.left.iter().map(|&v| v * 1.4 + 0.01).collect(),
                stem.right.iter().map(|&v| v * 1.4 - 0.01).collect(),
            );
            let mix_rms = precompute_mix_rms(&mix, 44_100);

            for use_mix in [false, true] {
                let mr = use_mix.then_some(mix_rms.as_slice());
                let (want_stats, want_mask) = analyze_stereo_with_activity(&stem, mr, 44_100);
                let mut stream = StreamingStemAnalyzer::new(len, 44_100, mr);
                let mut pos = 0usize;
                let mut ci = 0usize;
                while pos < len {
                    let take = chunks[ci % chunks.len()].min(len - pos);
                    stream.push(&stem.left[pos..pos + take], &stem.right[pos..pos + take]);
                    pos += take;
                    ci += 1;
                }
                let (got_stats, got_mask) = stream.finish();
                assert_eq!(got_stats, want_stats, "stats len={len} use_mix={use_mix}");
                assert_eq!(got_mask, want_mask, "mask len={len} use_mix={use_mix}");
            }
        }
    }
}
