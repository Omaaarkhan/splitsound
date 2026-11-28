//! Waveform overviews for drawing.
//!
//! [`compute_peaks`] folds interleaved audio into `buckets` (min, max)
//! pairs, each scaled so that `-127..=127` maps to `-1..=1`. This is the
//! `Peaks` shape of the UI contract; [`Peaks::to_base64`] produces its
//! `data` string. Computing 2000 buckets for a 10 minute stereo file takes
//! a few tens of milliseconds straight from a [`crate::wav::MappedWav`], so
//! peaks can be made on demand and need not be cached.

/// Min/max waveform overview.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Peaks {
    /// Number of buckets.
    pub buckets: usize,
    /// `2 * buckets` signed bytes: min then max for each bucket.
    pub data: Vec<i8>,
}

impl Peaks {
    /// Standard base64 (with padding) of the signed bytes, as the UI
    /// contract's `Peaks.data` expects.
    pub fn to_base64(&self) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(self.data.len().div_ceil(3) * 4);
        for chunk in self.data.chunks(3) {
            let b = [
                chunk[0] as u8,
                chunk.get(1).map_or(0, |v| *v as u8),
                chunk.get(2).map_or(0, |v| *v as u8),
            ];
            let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
            out.push(TABLE[(n >> 18) as usize & 63] as char);
            out.push(TABLE[(n >> 12) as usize & 63] as char);
            out.push(if chunk.len() > 1 {
                TABLE[(n >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[n as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }
}

/// Largest bucket count [`compute_peaks`] will produce; larger requests are
/// clamped (a waveform never needs more columns than a very wide screen).
pub const MAX_BUCKETS: usize = 16_384;

#[inline]
fn quantise(v: f32) -> i8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(-1.0, 1.0) * 127.0).round() as i8
    }
}

#[inline]
fn minmax_slice(slice: &[f32]) -> (f32, f32) {
    // 4-way unrolled accumulation lets LLVM emit parallel SIMD fminnm/fmaxnm
    // instructions across lanes; IEEE min/max automatically ignore NaN.
    let mut lo = [f32::INFINITY; 4];
    let mut hi = [f32::NEG_INFINITY; 4];
    let (chunks, rem) = slice.as_chunks::<4>();
    for c in chunks {
        lo[0] = lo[0].min(c[0]);
        hi[0] = hi[0].max(c[0]);
        lo[1] = lo[1].min(c[1]);
        hi[1] = hi[1].max(c[1]);
        lo[2] = lo[2].min(c[2]);
        hi[2] = hi[2].max(c[2]);
        lo[3] = lo[3].min(c[3]);
        hi[3] = hi[3].max(c[3]);
    }
    let mut l = lo[0].min(lo[1]).min(lo[2].min(lo[3]));
    let mut h = hi[0].max(hi[1]).max(hi[2].max(hi[3]));
    for &v in rem {
        l = l.min(v);
        h = h.max(v);
    }
    (l, h)
}

/// Computes `buckets` min/max pairs over interleaved `samples` with
/// `channels` channels (all channels are folded together).
///
/// Buckets tile the whole file evenly; when there are fewer frames than
/// buckets, trailing buckets repeat the nearest frame so the overview still
/// spans the full width. `buckets` is clamped to `1..=MAX_BUCKETS`. Empty
/// audio gives all zeros.
pub fn compute_peaks(samples: &[f32], channels: usize, buckets: usize) -> Peaks {
    let buckets = buckets.clamp(1, MAX_BUCKETS);
    let channels = channels.max(1);
    let frames = samples.len() / channels;
    let mut data = vec![0i8; buckets * 2];
    if frames == 0 {
        return Peaks { buckets, data };
    }
    for b in 0..buckets {
        // Integer bucket edges: every frame belongs to exactly one bucket.
        let start = (b as u128 * frames as u128 / buckets as u128) as usize;
        let mut end = ((b as u128 + 1) * frames as u128 / buckets as u128) as usize;
        let start = start.min(frames - 1);
        if end <= start {
            end = start + 1;
        }
        let (lo, hi) = minmax_slice(&samples[start * channels..end * channels]);
        if lo <= hi {
            data[2 * b] = quantise(lo);
            data[2 * b + 1] = quantise(hi);
        }
    }
    Peaks { buckets, data }
}

/// Computes `buckets` min/max pairs directly over planar stereo [`Stereo`]
/// without interleaving or re-reading from disk.
pub fn compute_peaks_planar(audio: &crate::audio::Stereo, buckets: usize) -> Peaks {
    let buckets = buckets.clamp(1, MAX_BUCKETS);
    let frames = audio.len();
    let mut data = vec![0i8; buckets * 2];
    if frames == 0 {
        return Peaks { buckets, data };
    }
    for b in 0..buckets {
        let start = (b as u128 * frames as u128 / buckets as u128) as usize;
        let mut end = ((b as u128 + 1) * frames as u128 / buckets as u128) as usize;
        let start = start.min(frames - 1);
        if end <= start {
            end = start + 1;
        }
        let (lo_l, hi_l) = minmax_slice(&audio.left[start..end]);
        let (lo_r, hi_r) = minmax_slice(&audio.right[start..end]);
        let lo = lo_l.min(lo_r);
        let hi = hi_l.max(hi_r);
        if lo <= hi {
            data[2 * b] = quantise(lo);
            data[2 * b + 1] = quantise(hi);
        }
    }
    Peaks { buckets, data }
}

/// Incremental planar stereo peak builder producing bit-exact `2 * buckets`
/// peak bytes in O(buckets) memory.
///
/// Tracks shorter than `buckets` frames buffer into a tiny (<8 KiB at 960
/// buckets) scratch pair and delegate to [`compute_peaks_planar_bytes`].
pub struct StreamingPeaks {
    frames: usize,
    buckets: usize,
    tiny: Option<(Vec<f32>, Vec<f32>)>,
    pos: usize,
    b_idx: usize,
    b_end: usize,
    cur_lo: f32,
    cur_hi: f32,
    data: Vec<u8>,
}

impl StreamingPeaks {
    #[inline]
    fn bucket_end(frames: usize, buckets: usize, b: usize) -> usize {
        let start = ((b as u128 * frames as u128) / buckets as u128) as usize;
        let mut end = (((b as u128 + 1) * frames as u128) / buckets as u128) as usize;
        if end <= start {
            end = start + 1;
        }
        end.min(frames)
    }

    /// Creates a streaming peak builder for `frames` stereo frames into `buckets`.
    pub fn new(frames: usize, buckets: usize) -> Self {
        let buckets = buckets.clamp(1, MAX_BUCKETS);
        if frames < buckets {
            return StreamingPeaks {
                frames,
                buckets,
                tiny: Some((Vec::with_capacity(frames), Vec::with_capacity(frames))),
                pos: 0,
                b_idx: 0,
                b_end: 0,
                cur_lo: f32::INFINITY,
                cur_hi: f32::NEG_INFINITY,
                data: Vec::new(),
            };
        }
        let b_end = Self::bucket_end(frames, buckets, 0);
        StreamingPeaks {
            frames,
            buckets,
            tiny: None,
            pos: 0,
            b_idx: 0,
            b_end,
            cur_lo: f32::INFINITY,
            cur_hi: f32::NEG_INFINITY,
            data: vec![0u8; buckets * 2],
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
        let mut off = 0usize;
        while off < n && self.b_idx < self.buckets && self.pos < self.frames {
            let take = (self.b_end - self.pos).min(n - off);
            let (lo_l, hi_l) = minmax_slice(&left[off..off + take]);
            let (lo_r, hi_r) = minmax_slice(&right[off..off + take]);
            self.cur_lo = self.cur_lo.min(lo_l).min(lo_r);
            self.cur_hi = self.cur_hi.max(hi_l).max(hi_r);
            off += take;
            self.pos += take;

            if self.pos == self.b_end {
                if self.cur_lo <= self.cur_hi {
                    self.data[2 * self.b_idx] = quantise(self.cur_lo) as u8;
                    self.data[2 * self.b_idx + 1] = quantise(self.cur_hi) as u8;
                }
                self.b_idx += 1;
                self.cur_lo = f32::INFINITY;
                self.cur_hi = f32::NEG_INFINITY;
                if self.b_idx < self.buckets {
                    self.b_end = Self::bucket_end(self.frames, self.buckets, self.b_idx);
                }
            }
        }
    }

    /// Returns the raw `2 * buckets` signed-byte peak payload.
    pub fn finish_bytes(self) -> Vec<u8> {
        if let Some((tl, tr)) = self.tiny {
            return compute_peaks_planar_bytes(
                &crate::audio::Stereo::from_channels(tl, tr),
                self.buckets,
            );
        }
        self.data
    }
}

/// Raw `u8`-typed peak bytes (`2 * buckets`) for interleaved `samples`.
pub fn compute_peaks_bytes(samples: &[f32], channels: usize, buckets: usize) -> Vec<u8> {
    compute_peaks(samples, channels, buckets)
        .data
        .into_iter()
        .map(|b| b as u8)
        .collect()
}

/// Raw `u8`-typed peak bytes (`2 * buckets`) for planar stereo `audio`.
pub fn compute_peaks_planar_bytes(audio: &crate::audio::Stereo, buckets: usize) -> Vec<u8> {
    compute_peaks_planar(audio, buckets)
        .data
        .into_iter()
        .map(|b| b as u8)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_and_max_per_bucket() {
        // 8 stereo frames, 4 buckets of 2 frames each.
        let s = [
            0.0,
            0.0,
            1.0,
            -1.0, // bucket 0
            0.5,
            0.25,
            0.25,
            0.5, // bucket 1
            -0.5,
            -0.25,
            -0.1,
            -0.2, // bucket 2
            2.0,
            -3.0,
            f32::NAN,
            0.0, // bucket 3: clamped
        ];
        let p = compute_peaks(&s, 2, 4);
        assert_eq!(p.buckets, 4);
        assert_eq!(p.data, vec![-127, 127, 32, 64, -64, -13, -127, 127]);
    }

    #[test]
    fn fewer_frames_than_buckets_and_empty() {
        let p = compute_peaks(&[0.5, 0.5, -0.5, -0.5], 2, 6);
        assert_eq!(p.data.len(), 12);
        assert_eq!(&p.data[0..2], &[64, 64]);
        assert_eq!(&p.data[10..12], &[-64, -64]);
        let p = compute_peaks(&[], 2, 3);
        assert_eq!(p.data, vec![0; 6]);
        assert_eq!(compute_peaks(&[0.0; 4], 2, 0).buckets, 1);
        assert_eq!(compute_peaks(&[0.0; 4], 2, usize::MAX).buckets, MAX_BUCKETS);
    }

    #[test]
    fn every_frame_is_covered_once() {
        // A single spike must show up in exactly one bucket, wherever it is.
        let frames = 1009;
        for spike in [0, 1, 500, 1007, 1008] {
            let mut s = vec![0f32; frames];
            s[spike] = 1.0;
            let p = compute_peaks(&s, 1, 64);
            let hits = p.data.chunks(2).filter(|c| c[1] == 127).count();
            assert_eq!(hits, 1, "spike at {spike}");
        }
    }

    #[test]
    fn base64_matches_known_vectors() {
        let p = |bytes: &[u8]| Peaks {
            buckets: 0,
            data: bytes.iter().map(|b| *b as i8).collect(),
        };
        assert_eq!(p(b"").to_base64(), "");
        assert_eq!(p(b"f").to_base64(), "Zg==");
        assert_eq!(p(b"fo").to_base64(), "Zm8=");
        assert_eq!(p(b"foo").to_base64(), "Zm9v");
        assert_eq!(p(b"foobar").to_base64(), "Zm9vYmFy");
        assert_eq!(p(&[0x81, 0x7f]).to_base64(), "gX8=");
    }

    #[test]
    fn streaming_peaks_matches_batch_bit_exact() {
        use crate::audio::Stereo;

        let chunks = [1usize, 5, 19, 128, 1_009, 8_192];
        for len in [0usize, 1, 10, 959, 960, 961, 50_000] {
            let mut left = Vec::with_capacity(len);
            let mut right = Vec::with_capacity(len);
            for i in 0..len {
                let v = match i % 257 {
                    0 => f32::NAN,
                    1 => 1.75,
                    2 => -1.5,
                    _ => ((i as f32 * 0.043).sin()) * 0.85,
                };
                left.push(v);
                right.push(-v * 0.7);
            }
            let stereo = Stereo::from_channels(left, right);
            let want = compute_peaks_planar_bytes(&stereo, 960);
            let mut stream = StreamingPeaks::new(len, 960);
            let mut pos = 0usize;
            let mut ci = 0usize;
            while pos < len {
                let take = chunks[ci % chunks.len()].min(len - pos);
                stream.push(
                    &stereo.left[pos..pos + take],
                    &stereo.right[pos..pos + take],
                );
                pos += take;
                ci += 1;
            }
            let got = stream.finish_bytes();
            assert_eq!(got, want, "peaks len={len}");
        }
    }
}
