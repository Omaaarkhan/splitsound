//! Exporting stems and mixdowns.
//!
//! Formats: WAV at 16-bit (TPDF dithered), 24-bit and 32-bit float; FLAC
//! (24-bit, pure-Rust encoder); MP3 (320 kbit/s CBR through LAME) when the
//! crate is built with its default `mp3` feature.
//!
//! Every file is written to a temporary sibling and renamed into place, so
//! a cancelled or failed export never leaves a partial file under the final
//! name.

use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::audio::db_to_gain;
use crate::error::{Error, ErrorCode, Result};
use crate::progress::{Progress, check_cancelled};
use crate::wav::sync_file;

/// Output format; `ExportFormat` in the UI contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    /// 16-bit PCM WAV, TPDF dithered.
    Wav16,
    /// 24-bit PCM WAV.
    Wav24,
    /// 32-bit float WAV (bit-exact copy of the working data).
    Wav32f,
    /// FLAC, 24-bit.
    Flac,
    /// MP3, 320 kbit/s.
    Mp3,
}

impl ExportFormat {
    /// File extension without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Wav16 | ExportFormat::Wav24 | ExportFormat::Wav32f => "wav",
            ExportFormat::Flac => "flac",
            ExportFormat::Mp3 => "mp3",
        }
    }

    /// Parses the contract's id (`wav16`, `wav24`, `wav32f`, `flac`, `mp3`).
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wav16" => Some(ExportFormat::Wav16),
            "wav24" => Some(ExportFormat::Wav24),
            "wav32f" => Some(ExportFormat::Wav32f),
            "flac" => Some(ExportFormat::Flac),
            "mp3" => Some(ExportFormat::Mp3),
            _ => None,
        }
    }

    /// Whether this build can write the format (MP3 needs the `mp3`
    /// cargo feature).
    pub fn is_available(self) -> bool {
        self != ExportFormat::Mp3 || cfg!(feature = "mp3")
    }
}

/// Uniform random numbers for dither: 4-lane xorshift64, fixed seed, so an
/// export is reproducible while breaking the per-sample serial dependency chain.
struct Dither([u64; 4]);

impl Dither {
    fn new(mut seed: u64) -> Self {
        let mut next_seed = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let v = z ^ (z >> 31);
            if v == 0 { 1 } else { v }
        };
        Self([next_seed(), next_seed(), next_seed(), next_seed()])
    }

    #[inline(always)]
    fn step_lane(s: &mut u64) -> f32 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        let u1 = (x >> 40) as i32;
        let u2 = ((x >> 16) & 0x00FF_FFFF) as i32;
        (u1 - u2) as f32 * (1.0 / 16_777_216.0)
    }

    /// Triangular noise in (-1, 1) LSB: the difference of two 24-bit uniform draws.
    #[inline(always)]
    fn tpdf(&mut self) -> f32 {
        Self::step_lane(&mut self.0[0])
    }

    /// Four independent TPDF samples computed across parallel xorshift lanes.
    #[inline(always)]
    fn tpdf4(&mut self) -> [f32; 4] {
        [
            Self::step_lane(&mut self.0[0]),
            Self::step_lane(&mut self.0[1]),
            Self::step_lane(&mut self.0[2]),
            Self::step_lane(&mut self.0[3]),
        ]
    }
}

fn pcm_header(bits: u16, channels: u16, sample_rate: u32, data_bytes: u64) -> [u8; 44] {
    let block = channels * bits / 8;
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(
        &u32::try_from(data_bytes + 36)
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&channels.to_le_bytes());
    h[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    h[28..32].copy_from_slice(&(sample_rate * u32::from(block)).to_le_bytes());
    h[32..34].copy_from_slice(&block.to_le_bytes());
    h[34..36].copy_from_slice(&bits.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..44].copy_from_slice(&u32::try_from(data_bytes).unwrap_or(u32::MAX).to_le_bytes());
    h
}

fn sanitize(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn write_wav_pcm_header(
    out: &mut impl Write,
    bits: u16,
    channels: u16,
    sample_rate: u32,
    total_samples: u64,
) -> std::io::Result<()> {
    let bytes_per = u64::from(bits / 8);
    out.write_all(&pcm_header(
        bits,
        channels,
        sample_rate,
        total_samples * bytes_per,
    ))
}

#[inline(always)]
fn sample_to_i24(s: f32) -> i32 {
    // Multiplying by 2^23 adds 23 to the f32 exponent with zero rounding error
    // for all |s| <= 1.0, and every integer in [-2^23, 2^23 - 1] is exact in f32.
    (sanitize(s) * 8_388_608.0)
        .round()
        .clamp(-8_388_608.0, 8_388_607.0) as i32
}

fn write_wav_pcm_samples(
    out: &mut impl Write,
    samples: &[f32],
    bits: u16,
    dither: &mut Dither,
    buf: &mut Vec<u8>,
    progress: &dyn Progress,
) -> std::io::Result<Result<()>> {
    if bits == 16 {
        for chunk in samples.chunks(8192) {
            if progress.is_cancelled() {
                return Ok(Err(Error::cancelled()));
            }
            buf.resize(chunk.len() * 2, 0);
            let (in4, in_rem) = chunk.as_chunks::<4>();
            let (out8, out_rem) = buf.as_chunks_mut::<8>();
            for (src, dst) in in4.iter().zip(out8.iter_mut()) {
                let d = dither.tpdf4();
                for j in 0..4 {
                    let s = sanitize(src[j]);
                    // Dither before rounding so the quantisation error is
                    // noise rather than distortion.
                    let v = (s * 32768.0 + d[j]).round().clamp(-32768.0, 32767.0) as i16;
                    let b = v.to_le_bytes();
                    dst[j * 2] = b[0];
                    dst[j * 2 + 1] = b[1];
                }
            }
            for (&s, dst) in in_rem.iter().zip(out_rem.as_chunks_mut::<2>().0.iter_mut()) {
                let s = sanitize(s);
                let v = (s * 32768.0 + dither.tpdf())
                    .round()
                    .clamp(-32768.0, 32767.0) as i16;
                *dst = v.to_le_bytes();
            }
            out.write_all(buf)?;
        }
    } else {
        for chunk in samples.chunks(8192) {
            if progress.is_cancelled() {
                return Ok(Err(Error::cancelled()));
            }
            buf.resize(chunk.len() * 3, 0);
            for (&s, dst) in chunk.iter().zip(buf.as_chunks_mut::<3>().0.iter_mut()) {
                let b = sample_to_i24(s).to_le_bytes();
                dst[0] = b[0];
                dst[1] = b[1];
                dst[2] = b[2];
            }
            out.write_all(buf)?;
        }
    }
    Ok(Ok(()))
}

fn write_wav_pcm(
    out: &mut impl Write,
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    bits: u16,
    progress: &dyn Progress,
) -> std::io::Result<Result<()>> {
    write_wav_pcm_header(out, bits, channels, sample_rate, samples.len() as u64)?;
    let mut dither = Dither::new(0x2545_F491_4F6C_DD1D);
    let mut buf = Vec::with_capacity(8192 * usize::from(bits / 8));
    write_wav_pcm_samples(out, samples, bits, &mut dither, &mut buf, progress)
}

/// Feeds `f32` samples to the FLAC encoder as 24-bit integers without
/// first copying the whole track, checking `progress.is_cancelled()` per block.
struct FlacSource<'a> {
    samples: &'a [f32],
    channels: usize,
    sample_rate: usize,
    pos: usize,
    scratch: Vec<i32>,
    progress: &'a dyn Progress,
}

impl flacenc::source::Source for FlacSource<'_> {
    fn channels(&self) -> usize {
        self.channels
    }
    fn bits_per_sample(&self) -> usize {
        24
    }
    fn sample_rate(&self) -> usize {
        self.sample_rate
    }
    fn read_samples<F: flacenc::source::Fill>(
        &mut self,
        block_size: usize,
        dest: &mut F,
    ) -> std::result::Result<usize, flacenc::error::SourceError> {
        if self.progress.is_cancelled() {
            return Err(flacenc::error::SourceError::from_unknown());
        }
        let want = block_size * self.channels;
        let end = (self.pos + want).min(self.samples.len());
        self.scratch.clear();
        self.scratch.extend(
            self.samples[self.pos..end]
                .iter()
                .map(|&s| sample_to_i24(s)),
        );
        dest.fill_interleaved(&self.scratch)?;
        self.pos = end;
        Ok(self.scratch.len() / self.channels)
    }
    fn len_hint(&self) -> Option<usize> {
        Some(self.samples.len() / self.channels)
    }
}

/// Mixes multiple interleaved stereo sources block-by-block straight into FLAC.
struct MixFlacSource<'a> {
    active: Vec<(&'a [f32], f32)>,
    total_samples: usize,
    sample_rate: usize,
    pos: usize,
    mix_buf: Vec<f32>,
    scratch: Vec<i32>,
    progress: &'a dyn Progress,
}

impl flacenc::source::Source for MixFlacSource<'_> {
    fn channels(&self) -> usize {
        2
    }
    fn bits_per_sample(&self) -> usize {
        24
    }
    fn sample_rate(&self) -> usize {
        self.sample_rate
    }
    fn read_samples<F: flacenc::source::Fill>(
        &mut self,
        block_size: usize,
        dest: &mut F,
    ) -> std::result::Result<usize, flacenc::error::SourceError> {
        if self.progress.is_cancelled() {
            return Err(flacenc::error::SourceError::from_unknown());
        }
        let want = block_size * 2;
        let end = (self.pos + want).min(self.total_samples);
        let len = end - self.pos;
        fill_mix_chunk(&self.active, self.pos, len, &mut self.mix_buf);
        self.scratch.clear();
        self.scratch
            .extend(self.mix_buf.iter().map(|&s| sample_to_i24(s)));
        dest.fill_interleaved(&self.scratch)?;
        self.pos = end;
        Ok(self.scratch.len() / 2)
    }
    fn len_hint(&self) -> Option<usize> {
        Some(self.total_samples / 2)
    }
}

/// The start of a FLAC file: the marker and the STREAMINFO block.
fn flac_header(info: &flacenc::component::StreamInfo) -> Result<Vec<u8>> {
    use flacenc::component::BitRepr;
    // Last metadata block, type 0 (STREAMINFO), 34 bytes long.
    let mut header = b"fLaC\x80\x00\x00\x22".to_vec();
    let mut body = flacenc::bitsink::ByteSink::new();
    info.write(&mut body)
        .map_err(|e| Error::internal(format!("flac header: {e}")))?;
    header.extend_from_slice(body.as_slice());
    if info.max_frame_size() == 0 {
        // No frames: flacenc leaves the smallest frame size at its initial
        // huge value; 0 means unknown.
        header[12..15].fill(0);
    }
    Ok(header)
}

/// Encodes `source` to `dst` as FLAC. Every block is written before the next
/// one is read, so the memory used does not depend on the length.
fn write_flac_source<S: flacenc::source::Source>(
    mut source: S,
    dst: &Path,
    progress: &dyn Progress,
) -> Result<()> {
    use flacenc::component::{BitRepr, StreamInfo};
    use flacenc::error::Verify;
    use flacenc::source::{Context, FrameBuf};
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| Error::internal(format!("flac config: {e}")))?;
    let block_size = config.block_size;
    let (channels, bits) = (source.channels(), source.bits_per_sample());
    let mut info = StreamInfo::new(source.sample_rate(), channels, bits)
        .map_err(|e| Error::internal(format!("flac stream: {e}")))?;
    let block = FrameBuf::with_size(channels, block_size)
        .map_err(|e| Error::internal(format!("flac buffer: {e}")))?;
    // The context counts the samples and hashes them as they are read.
    let mut input = (block, Context::new(bits, channels));

    let werr = |e: std::io::Error| Error::from_write(&e, dst);
    let (tmp, file) = crate::wav::create_temp_sibling(dst).map_err(werr)?;
    let mut out = BufWriter::with_capacity(1 << 18, file);
    // Holds the place of the real header, which is only known at the end.
    out.write_all(&flac_header(&info)?).map_err(werr)?;
    let mut encoded = flacenc::bitsink::ByteSink::new();
    let mut frame_number = 0;
    loop {
        check_cancelled(progress)?;
        let read = match source.read_samples(block_size, &mut input) {
            Ok(read) => read,
            Err(_) if progress.is_cancelled() => return Err(Error::cancelled()),
            Err(e) => return Err(Error::internal(format!("flac input: {e}"))),
        };
        if read == 0 {
            break;
        }
        let frame = flacenc::encode_fixed_size_frame(&config, &input.0, frame_number, &info)
            .map_err(|e| Error::internal(format!("flac encode: {e}")))?;
        info.update_frame_info(&frame);
        encoded.clear();
        frame
            .write(&mut encoded)
            .map_err(|e| Error::internal(format!("flac write: {e}")))?;
        out.write_all(encoded.as_slice()).map_err(werr)?;
        frame_number += 1;
    }

    let context = &input.1;
    info.set_total_samples(context.total_samples());
    info.set_md5_digest(&context.md5_digest());
    // The smallest block size excludes the short last block (RFC 9639,
    // section 8.2). If it differed from the largest, a decoder would take the
    // stream for variable-blocksize, and Symphonia then fails to read it.
    info.set_block_sizes(block_size, block_size)
        .map_err(|e| Error::internal(format!("flac stream: {e}")))?;
    let mut file = out.into_inner().map_err(|e| werr(e.into_error()))?;
    file.seek(SeekFrom::Start(0)).map_err(werr)?;
    file.write_all(&flac_header(&info)?).map_err(werr)?;
    sync_file(&file).map_err(werr)?;
    drop(file);
    tmp.persist(dst).map_err(werr)
}

#[cfg(feature = "mp3")]
fn stream_mp3_chunks(
    channels: u16,
    sample_rate: u32,
    dst: &Path,
    progress: &dyn Progress,
    mut feed: impl FnMut(&mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()>,
) -> Result<()> {
    use mp3lame_encoder::{Bitrate, Builder, FlushNoGap, InterleavedPcm, MonoPcm, Quality};
    let err = |e: &dyn std::fmt::Display| Error::internal(format!("mp3 encoder: {e}"));
    let mut builder = Builder::new().ok_or_else(Error::out_of_memory)?;
    builder
        .set_num_channels(channels as u8)
        .map_err(|e| err(&e))?;
    builder.set_sample_rate(sample_rate).map_err(|e| err(&e))?;
    builder.set_brate(Bitrate::Kbps320).map_err(|e| err(&e))?;
    builder
        .set_quality(Quality::NearBest)
        .map_err(|e| err(&e))?;
    let mut encoder = builder.build().map_err(|e| err(&e))?;
    let werr = |e: std::io::Error| Error::from_write(&e, dst);
    let (tmp, file) = crate::wav::create_temp_sibling(dst).map_err(werr)?;
    let mut out = BufWriter::with_capacity(1 << 18, file);
    let mut enc_buf: Vec<u8> = Vec::new();
    let mut clipped: Vec<f32> = Vec::new();

    feed(&mut |chunk| -> Result<()> {
        check_cancelled(progress)?;
        if chunk.is_empty() {
            return Ok(());
        }
        clipped.clear();
        clipped.extend(chunk.iter().map(|s| sanitize(*s).clamp(-1.0, 1.0)));
        let frames = clipped.len() / usize::from(channels);
        enc_buf.clear();
        enc_buf
            .try_reserve(mp3lame_encoder::max_required_buffer_size(frames))
            .map_err(|_| Error::out_of_memory())?;
        if channels == 1 {
            encoder
                .encode_to_vec(MonoPcm(&clipped[..]), &mut enc_buf)
                .map_err(|e| err(&e))?;
        } else {
            encoder
                .encode_to_vec(InterleavedPcm(&clipped[..]), &mut enc_buf)
                .map_err(|e| err(&e))?;
        }
        out.write_all(&enc_buf).map_err(werr)?;
        Ok(())
    })?;

    check_cancelled(progress)?;
    enc_buf.clear();
    enc_buf
        .try_reserve(mp3lame_encoder::max_required_buffer_size(1152))
        .map_err(|_| Error::out_of_memory())?;
    encoder
        .flush_to_vec::<FlushNoGap>(&mut enc_buf)
        .map_err(|e| err(&e))?;
    out.write_all(&enc_buf).map_err(werr)?;
    let file = out.into_inner().map_err(|e| werr(e.into_error()))?;
    sync_file(&file).map_err(werr)?;
    drop(file);
    tmp.persist(dst).map_err(werr)
}

#[cfg(not(feature = "mp3"))]
fn stream_mp3_chunks(
    _: u16,
    _: u32,
    _: &Path,
    _: &dyn Progress,
    _: impl FnMut(&mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()>,
) -> Result<()> {
    Err(Error::new(
        ErrorCode::UnsupportedFormat,
        "MP3 export is not included in this build of SplitSound",
    ))
}

/// Writes interleaved `samples` (`channels` channels at `sample_rate`) to
/// `dst` in `format`.
///
/// # Errors
/// `unsupported_format` (MP3 in a build without it, or more than two
/// channels), `cancelled`, `disk_full`, `out_of_memory`.
pub fn export_audio(
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    format: ExportFormat,
    dst: &Path,
    progress: &dyn Progress,
) -> Result<()> {
    if channels == 0 || channels > 2 || !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(Error::new(
            ErrorCode::UnsupportedFormat,
            "Only mono and stereo audio can be exported",
        ));
    }
    check_cancelled(progress)?;
    let werr = |e: std::io::Error| Error::from_write(&e, dst);
    if std::fs::metadata(dst).is_ok_and(|m| m.is_dir()) {
        return Err(werr(std::io::Error::from(std::io::ErrorKind::IsADirectory)));
    }
    match format {
        ExportFormat::Wav32f => {
            let mut w = crate::wav::WavWriter::create_with_channels(dst, sample_rate, channels)?;
            for chunk in samples.chunks(1 << 16) {
                check_cancelled(progress)?;
                w.write_interleaved(chunk)?;
            }
            // WavWriter does its own temp-and-rename.
            w.finish()
        }
        ExportFormat::Wav16 | ExportFormat::Wav24 => {
            let bits = if format == ExportFormat::Wav16 {
                16
            } else {
                24
            };
            let (tmp, file) = crate::wav::create_temp_sibling(dst).map_err(werr)?;
            let mut out = BufWriter::with_capacity(1 << 18, file);
            write_wav_pcm(&mut out, samples, channels, sample_rate, bits, progress)
                .map_err(werr)??;
            let file = out.into_inner().map_err(|e| werr(e.into_error()))?;
            sync_file(&file).map_err(werr)?;
            drop(file);
            tmp.persist(dst).map_err(werr)
        }
        ExportFormat::Flac => {
            let source = FlacSource {
                samples,
                channels: usize::from(channels),
                sample_rate: sample_rate as usize,
                pos: 0,
                scratch: Vec::new(),
                progress,
            };
            write_flac_source(source, dst, progress)
        }
        ExportFormat::Mp3 => {
            let chunk_len =
                (sample_rate as usize * usize::from(channels)).max(usize::from(channels));
            stream_mp3_chunks(channels, sample_rate, dst, progress, |emit| {
                for chunk in samples.chunks(chunk_len) {
                    emit(chunk)?;
                }
                Ok(())
            })
        }
    }
}

fn fill_mix_chunk(active: &[(&[f32], f32)], start: usize, len: usize, buf: &mut Vec<f32>) {
    buf.clear();
    buf.resize(len, 0.0);
    for (samples, gain) in active {
        if start >= samples.len() {
            continue;
        }
        let take = (samples.len() - start).min(len);
        for (o, s) in buf[..take].iter_mut().zip(&samples[start..start + take]) {
            *o += s * *gain;
        }
    }
}

/// Streams a mixdown of several interleaved stereo sources directly to `dst`
/// in `format`, without materializing a full-track mix buffer in memory.
pub fn export_mixdown_streaming(
    sources: &[(&[f32], f32)],
    sample_rate: u32,
    format: ExportFormat,
    dst: &Path,
    progress: &dyn Progress,
) -> Result<()> {
    check_cancelled(progress)?;
    let werr = |e: std::io::Error| Error::from_write(&e, dst);
    if std::fs::metadata(dst).is_ok_and(|m| m.is_dir()) {
        return Err(werr(std::io::Error::from(std::io::ErrorKind::IsADirectory)));
    }
    let total_samples = sources.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    if !total_samples.is_multiple_of(2) {
        return Err(Error::new(
            ErrorCode::UnsupportedFormat,
            "Only mono and stereo audio can be exported",
        ));
    }
    let active: Vec<(&[f32], f32)> = sources
        .iter()
        .filter_map(|(s, g)| {
            let gain = db_to_gain(*g);
            (gain > 0.0).then_some((*s, gain))
        })
        .collect();
    // 16,384 stereo frames per chunk stays well within L2 cache.
    const CHUNK_SAMPLES: usize = 32_768;
    let mut chunk_buf = Vec::new();
    match format {
        ExportFormat::Wav32f => {
            let mut w = crate::wav::WavWriter::create_with_channels(dst, sample_rate, 2)?;
            for start in (0..total_samples).step_by(CHUNK_SAMPLES) {
                check_cancelled(progress)?;
                let len = (total_samples - start).min(CHUNK_SAMPLES);
                fill_mix_chunk(&active, start, len, &mut chunk_buf);
                w.write_interleaved(&chunk_buf)?;
            }
            w.finish()
        }
        ExportFormat::Wav16 | ExportFormat::Wav24 => {
            let bits = if format == ExportFormat::Wav16 {
                16
            } else {
                24
            };
            let (tmp, file) = crate::wav::create_temp_sibling(dst).map_err(werr)?;
            let mut out = BufWriter::with_capacity(1 << 18, file);
            write_wav_pcm_header(&mut out, bits, 2, sample_rate, total_samples as u64)
                .map_err(werr)?;
            let mut dither = Dither::new(0x2545_F491_4F6C_DD1D);
            let mut pcm_buf = Vec::with_capacity(8192 * usize::from(bits / 8));
            for start in (0..total_samples).step_by(CHUNK_SAMPLES) {
                let len = (total_samples - start).min(CHUNK_SAMPLES);
                fill_mix_chunk(&active, start, len, &mut chunk_buf);
                write_wav_pcm_samples(
                    &mut out,
                    &chunk_buf,
                    bits,
                    &mut dither,
                    &mut pcm_buf,
                    progress,
                )
                .map_err(werr)??;
            }
            let file = out.into_inner().map_err(|e| werr(e.into_error()))?;
            sync_file(&file).map_err(werr)?;
            drop(file);
            tmp.persist(dst).map_err(werr)
        }
        ExportFormat::Flac => {
            let source = MixFlacSource {
                active,
                total_samples,
                sample_rate: sample_rate as usize,
                pos: 0,
                mix_buf: Vec::new(),
                scratch: Vec::new(),
                progress,
            };
            write_flac_source(source, dst, progress)
        }
        ExportFormat::Mp3 => {
            let chunk_len = (sample_rate as usize * 2).max(2);
            stream_mp3_chunks(2, sample_rate, dst, progress, |emit| {
                for start in (0..total_samples).step_by(chunk_len) {
                    let len = (total_samples - start).min(chunk_len);
                    fill_mix_chunk(&active, start, len, &mut chunk_buf);
                    emit(&chunk_buf)?;
                }
                Ok(())
            })
        }
    }
}

/// Mixes several interleaved stereo sources, each with a gain in dB, into
/// one interleaved buffer as long as the longest source. A gain at or
/// below -120 dB mutes the source.
pub fn mixdown(sources: &[(&[f32], f32)]) -> Result<Vec<f32>> {
    let len = sources.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    let mut out: Vec<f32> = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| Error::out_of_memory())?;
    out.resize(len, 0.0);
    for (samples, gain_db) in sources {
        let gain = db_to_gain(*gain_db);
        if gain == 0.0 {
            continue;
        }
        for (o, s) in out.iter_mut().zip(samples.iter()) {
            *o += s * gain;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::{CancelFlag, NoProgress};
    use crate::testutil::TempDir;

    fn tone(frames: usize, amp: f32) -> Vec<f32> {
        (0..frames)
            .flat_map(|i| {
                let t = i as f32 / 44_100.0;
                [
                    amp * (2.0 * std::f32::consts::PI * 440.0 * t).sin(),
                    amp * (2.0 * std::f32::consts::PI * 660.0 * t).sin(),
                ]
            })
            .collect()
    }

    #[test]
    fn ids_and_extensions() {
        for (id, ext) in [
            ("wav16", "wav"),
            ("wav24", "wav"),
            ("wav32f", "wav"),
            ("flac", "flac"),
            ("mp3", "mp3"),
        ] {
            let f = ExportFormat::parse(id).unwrap();
            assert_eq!(f.extension(), ext);
            assert_eq!(serde_json::to_string(&f).unwrap(), format!("\"{id}\""));
        }
        assert!(ExportFormat::parse("ogg").is_none());
        assert!(ExportFormat::Flac.is_available());
        assert_eq!(ExportFormat::Mp3.is_available(), cfg!(feature = "mp3"));
    }

    #[test]
    fn wav_exports_round_trip() {
        let dir = TempDir::new("export-wav");
        let x = tone(22_050, 0.5);
        for (format, tol) in [
            (ExportFormat::Wav32f, 0.0f32),
            (ExportFormat::Wav24, 1.0 / 8_388_608.0),
            // Dither is up to one LSB each side, plus half an LSB rounding.
            (ExportFormat::Wav16, 1.6 / 32_768.0),
        ] {
            let p = dir.path().join(format!("{format:?}.wav"));
            export_audio(&x, 2, 44_100, format, &p, &NoProgress).unwrap();
            let back = crate::wav::read_wav(&p, u64::MAX).unwrap();
            assert_eq!(back.spec.sample_rate, 44_100);
            assert_eq!(back.spec.channels, 2);
            assert_eq!(back.samples.len(), x.len());
            let worst = x
                .iter()
                .zip(&back.samples)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst <= tol, "{format:?}: max error {worst}");
        }
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            3,
            "no temp files"
        );
    }

    #[cfg(unix)]
    #[test]
    fn export_does_not_follow_or_remove_a_preexisting_temp_symlink() {
        let dir = TempDir::new("export-temp-symlink");
        let target = dir.path().join("existing.txt");
        std::fs::write(&target, b"keep this").unwrap();
        for format in [ExportFormat::Wav16, ExportFormat::Wav32f] {
            let dest = dir.path().join(format!("{format:?}.wav"));
            // A preexisting symlink at the old predictable PID-based temp name
            // must be neither followed nor removed; export uses an unpredictable
            // `create_new` sibling instead.
            let old_tmp = dir
                .path()
                .join(format!("{format:?}.wav.{}.part", std::process::id()));
            std::os::unix::fs::symlink(&target, &old_tmp).unwrap();
            export_audio(&[0.0, 0.0], 2, 44_100, format, &dest, &NoProgress).unwrap();
            assert!(dest.exists());
            assert_eq!(std::fs::read(&target).unwrap(), b"keep this");
            assert_eq!(std::fs::read_link(&old_tmp).unwrap(), target);
        }
    }

    #[test]
    fn dither_is_triangular_and_decorrelates_the_error() {
        let mut d = Dither::new(1);
        let n = 200_000;
        let v: Vec<f32> = (0..n).map(|_| d.tpdf()).collect();
        let mean = v.iter().sum::<f32>() / n as f32;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
        assert!(v.iter().all(|x| x.abs() < 1.0));
        assert!(mean.abs() < 0.01, "{mean}");
        // TPDF of 2 LSB peak-to-peak has variance 1/6 LSB^2.
        assert!((var - 1.0 / 6.0).abs() < 0.01, "{var}");

        // A constant a third of an LSB up: without dither it would round to
        // 0 every time; with dither the average comes out right.
        let dir = TempDir::new("export-dither");
        let level = 1.0 / 3.0 / 32_768.0;
        let x = vec![level; 100_000];
        let p = dir.path().join("d.wav");
        export_audio(&x, 2, 44_100, ExportFormat::Wav16, &p, &NoProgress).unwrap();
        let back = crate::wav::read_wav(&p, u64::MAX).unwrap().samples;
        let avg = back.iter().map(|v| f64::from(*v)).sum::<f64>() / back.len() as f64;
        assert!(
            (avg - f64::from(level)).abs() < f64::from(level) * 0.1,
            "{avg}"
        );
        assert!(back.iter().any(|v| *v != 0.0) && back.contains(&0.0));
    }

    #[test]
    fn clipping_and_bad_values_are_contained() {
        let dir = TempDir::new("export-clip");
        let x = [2.0f32, -2.0, f32::NAN, f32::INFINITY, 1.0, -1.0, 0.0, 0.0];
        let p = dir.path().join("c.wav");
        export_audio(&x, 2, 44_100, ExportFormat::Wav24, &p, &NoProgress).unwrap();
        let back = crate::wav::read_wav(&p, u64::MAX).unwrap().samples;
        assert!((back[0] - 1.0).abs() < 1e-6 && back[1] == -1.0);
        assert_eq!((back[2], back[3]), (0.0, 0.0));
        assert!(back.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    #[test]
    fn flac_export_decodes_back_losslessly_at_24_bits() {
        let dir = TempDir::new("export-flac");
        let x = tone(30_000, 0.4);
        let p = dir.path().join("a.flac");
        export_audio(&x, 2, 44_100, ExportFormat::Flac, &p, &NoProgress).unwrap();
        let back = crate::decode::decode_native(&p, &Default::default(), &NoProgress).unwrap();
        assert_eq!(back.info.codec, "FLAC");
        assert_eq!((back.sample_rate, back.channels), (44_100, 2));
        assert_eq!(back.samples.len(), x.len());
        let worst = x
            .iter()
            .zip(&back.samples)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1.0 / 8_388_608.0, "{worst}");
        // It really is compressed.
        assert!(std::fs::metadata(&p).unwrap().len() < (x.len() * 3) as u64 / 2);
    }

    /// Decodes a FLAC file to the end and returns whether the audio matches
    /// the MD5 and the frame count in its header.
    fn flac_checks_out(path: &Path, frames: usize) -> bool {
        use symphonia::core::codecs::audio::AudioDecoderOptions;
        let file = std::fs::File::open(path).unwrap();
        let stream =
            symphonia::core::io::MediaSourceStream::new(Box::new(file), Default::default());
        let mut format = symphonia::default::get_probe()
            .probe(
                &Default::default(),
                stream,
                Default::default(),
                Default::default(),
            )
            .unwrap();
        let track = &format.tracks()[0];
        assert_eq!(track.num_frames, Some(frames as u64));
        let params = track.codec_params.as_ref().unwrap().audio().unwrap();
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default().verify(true))
            .unwrap();
        while let Some(packet) = format.next_packet().unwrap() {
            decoder.decode(&packet).unwrap();
        }
        decoder.finalize().verify_ok == Some(true)
    }

    #[test]
    fn flac_written_block_by_block_equals_flac_encoded_in_one_go() {
        use flacenc::component::BitRepr;
        use flacenc::error::Verify;
        let dir = TempDir::new("export-flac-stream");
        let config = flacenc::config::Encoder::default().into_verified().unwrap();
        let block = config.block_size;
        for channels in [1u16, 2] {
            for frames in [1, 100, block - 1, block, block + 1, 5 * block + 77] {
                let mut x = tone(frames, 0.4);
                x.truncate(frames * usize::from(channels));
                let p = dir.path().join(format!("{frames}-{channels}.flac"));
                export_audio(&x, channels, 44_100, ExportFormat::Flac, &p, &NoProgress).unwrap();
                assert!(flac_checks_out(&p, frames), "{frames} x {channels}");

                let source = FlacSource {
                    samples: &x,
                    channels: usize::from(channels),
                    sample_rate: 44_100,
                    pos: 0,
                    scratch: Vec::new(),
                    progress: &NoProgress,
                };
                let whole = flacenc::encode_with_fixed_block_size(&config, source, block).unwrap();
                let mut sink = flacenc::bitsink::ByteSink::new();
                whole.write(&mut sink).unwrap();
                let mut expected = sink.into_inner();
                // The smallest block size, which flacenc takes from the short
                // last block.
                expected[8..10].copy_from_slice(&(block as u16).to_be_bytes());
                assert!(
                    std::fs::read(&p).unwrap() == expected,
                    "{frames} x {channels}"
                );
            }
        }
    }

    #[test]
    fn cancelling_a_flac_export_midway_leaves_no_file() {
        /// Cancels itself after being asked a few times.
        struct CancelLater(std::sync::atomic::AtomicU32);
        impl Progress for CancelLater {
            fn is_cancelled(&self) -> bool {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst) > 6
            }
        }
        let dir = TempDir::new("export-flac-cancel");
        let x = tone(100_000, 0.4);
        let p = dir.path().join("a.flac");
        let progress = CancelLater(Default::default());
        let err = export_audio(&x, 2, 44_100, ExportFormat::Flac, &p, &progress).unwrap_err();
        assert!(err.is_cancelled());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[cfg(feature = "mp3")]
    #[test]
    fn mp3_export_decodes_back_close_to_the_source() {
        let dir = TempDir::new("export-mp3");
        let x = tone(44_100, 0.4);
        let p = dir.path().join("a.mp3");
        export_audio(&x, 2, 44_100, ExportFormat::Mp3, &p, &NoProgress).unwrap();
        let back = crate::decode::decode_native(&p, &Default::default(), &NoProgress).unwrap();
        assert_eq!(back.info.codec, "MP3");
        assert_eq!((back.sample_rate, back.channels), (44_100, 2));
        // Length within a couple of MP3 frames; level preserved.
        let frames = back.samples.len() / 2;
        assert!((44_100..44_100 + 3_000).contains(&frames), "{frames}");
        let rms = |v: &[f32]| {
            (v.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
        };
        let ratio = rms(&back.samples) / rms(&x);
        assert!((ratio - 1.0).abs() < 0.1, "{ratio}");
        // 320 kbit/s for one second is about 40 kB.
        let size = std::fs::metadata(&p).unwrap().len();
        assert!((30_000..60_000).contains(&size), "{size}");
    }

    #[test]
    fn mixdown_applies_gains() {
        let a = [1.0f32, 1.0, 1.0, 1.0];
        let b = [0.5f32, -0.5];
        let m = mixdown(&[(&a, -6.0206), (&b, 0.0), (&a, -200.0)]).unwrap();
        assert_eq!(m.len(), 4);
        assert!((m[0] - 1.0).abs() < 1e-4);
        assert!((m[1] - 0.0).abs() < 1e-4);
        assert!((m[2] - 0.5).abs() < 1e-4);
        assert!(mixdown(&[]).unwrap().is_empty());
    }

    #[test]
    fn cancellation_and_bad_input() {
        let dir = TempDir::new("export-cancel");
        let x = tone(1_000, 0.1);
        let flag = CancelFlag::new();
        flag.cancel();
        let p = dir.path().join("a.wav");
        for f in [
            ExportFormat::Wav16,
            ExportFormat::Wav32f,
            ExportFormat::Flac,
        ] {
            assert!(
                export_audio(&x, 2, 44_100, f, &p, &flag)
                    .unwrap_err()
                    .is_cancelled()
            );
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        assert!(export_audio(&x, 3, 44_100, ExportFormat::Wav16, &p, &NoProgress).is_err());
        assert!(export_audio(&x[..3], 2, 44_100, ExportFormat::Wav16, &p, &NoProgress).is_err());
        let missing = dir.path().join("no/such/dir/a.wav");
        assert!(export_audio(&x, 2, 44_100, ExportFormat::Wav16, &missing, &NoProgress).is_err());
    }
}
