//! Playback: the mixer thread and the API the `playback_*` commands call.
//!
//! ```text
//!  commands ──MixerCmd──▶ mixer thread ──ring buffer──▶ audio callback
//!     │                    │  MixerCore (44.1 kHz)        (output.rs)
//!     │                    │  Resampler → device rate
//!     ▼                    ▼
//!  PlaybackState      playback:tick (≈30/s), playback:state at the end
//! ```
//!
//! The mixer thread renders blocks ahead of the device into the ring and
//! remembers, per block, where in the song it ends and how loud each
//! channel was. The callback counts the frames it plays, so the position
//! and meters reported in ticks are those of what is actually being heard,
//! not of what was rendered a few callbacks earlier.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use rtrb::Producer;

use super::mapped::MappedWav;
use super::mixer::{self, ChannelParams, MixerCore, RATE, RenderOutcome, Sources};
use super::output::{
    ActivityFlag, BackendFactory, DeviceController, DeviceCounters, OutputLink, RING_FRAMES,
};
use super::resample::Resampler;
use crate::ipc::{
    AppEvent, ChannelState, ErrorCode, EventSink, IpcError, IpcResult, Level, LoopRange,
    PlaybackSource, PlaybackState, PlaybackTick, Session, SourceId, StemId,
};
use crate::util::lock;

/// Frames (at the device rate) rendered per block.
const BLOCK: usize = 256;
/// How far ahead of the device the mixer renders at least. Short, so that
/// mute, solo and fader moves are heard at once.
const AHEAD_MS: usize = 24;
/// The same before the first callback shows how much the device asks for.
const AHEAD_UNKNOWN_MS: usize = 50;
/// Window (~0.75 s at 44.1 kHz) prefetched ahead of active playback/seeks.
const PREFETCH_FRAMES: u64 = 32_768;
const TICK_EVERY: Duration = Duration::from_millis(33);
const MAX_METERS: usize = mixer::MAX_CHANNELS + 1;
/// How long synchronous unload/detach waits for the mixer thread to drop its
/// memory-mapped files before surfacing a `busy` error.
const UNLOAD_TIMEOUT: Duration = Duration::from_secs(5);

/// Audio of one loaded session.
pub struct SessionAudio {
    pub session_id: String,
    pub mix: MappedWav,
    /// Stems in lane order.
    pub stems: Vec<(StemId, MappedWav)>,
}

/// Settings applied when audio is (re)loaded.
#[derive(Clone)]
struct MixerInit {
    channels: Vec<ChannelParams>,
    master_db: f64,
    original: bool,
    loop_frames: Option<(u64, u64)>,
    position: u64,
    /// Whether playback was started while no audio was attached.
    playing: bool,
}

enum MixerCmd {
    /// The last field is the [`Shared::seek_epoch`] of the new song.
    Load(Box<SessionAudio>, MixerInit, u64),
    Reattach(Box<SessionAudio>, MixerInit),
    Unload(Option<Sender<()>>),
    /// Fence: acknowledges once every earlier command (including any prior
    /// Load/Unload replacing `self.audio`) has completed and dropped old files.
    Sync(Sender<()>),
    Play,
    Pause,
    Seek(u64, u64),
    Channel(usize, ChannelParams),
    Master(f64),
    Original(bool),
    Loop(Option<(u64, u64)>),
    Output(OutputLink),
    DeviceLost(String),
    #[cfg(test)]
    HoldForTest(Receiver<()>),
    Shutdown,
}

struct PlayerState {
    playback: PlaybackState,
    /// Stems currently auto-muted because `StemInfo.present` was `false`
    /// and the user has not explicitly overridden their mute/solo state.
    auto_muted: Vec<SourceId>,
    /// Stems reported as `!present` on the most recent load or reattach.
    absent: Vec<SourceId>,
    /// Bumped by everything that stops playback or changes the song, so a
    /// `play` still waiting for the output device knows it was overruled.
    stops: u64,
}

struct Shared {
    state: Mutex<PlayerState>,
    /// Song position (44.1 kHz frames) of what the listener hears now.
    heard: AtomicU64,
    /// Monotonic counter bumped on every seek so retiring pre-seek blocks
    /// never snaps `heard` or emitted ticks backwards.
    seek_epoch: AtomicU64,
    events: Arc<dyn EventSink>,
    activity: Arc<ActivityFlag>,
}

fn stem_is_present(session: &Session, id: StemId) -> bool {
    session
        .stems
        .iter()
        .find(|s| s.id == id)
        .is_some_and(|s| s.present)
}

impl Shared {
    fn snapshot(&self, st: &PlaybackState) -> PlaybackState {
        let mut s = st.clone();
        if s.session_id.is_some() {
            s.position_sec =
                (self.heard.load(Ordering::Relaxed) as f64 / RATE as f64).min(s.duration_sec);
        }
        s
    }

    fn emit_snapshot(&self, st: PlaybackState) {
        self.events.emit(AppEvent::PlaybackState(st));
    }
}

fn empty_state(master_gain_db: f64) -> PlaybackState {
    PlaybackState {
        session_id: None,
        playing: false,
        position_sec: 0.0,
        duration_sec: 0.0,
        source: PlaybackSource::Original,
        loop_range: None,
        master_gain_db,
        channels: Vec::new(),
    }
}

fn sec_to_frames(sec: f64) -> u64 {
    if sec.is_finite() && sec > 0.0 {
        (sec * RATE as f64).round() as u64
    } else {
        0
    }
}

fn params_of(c: &ChannelState) -> ChannelParams {
    ChannelParams {
        gain_db: c.gain_db,
        muted: c.muted,
        solo: c.solo,
    }
}

/// Normalises a loop request: finite, ordered, inside the track and at
/// least 10 ms long; anything else means "no loop".
fn normalise_loop(l: Option<LoopRange>, duration: f64) -> Option<LoopRange> {
    let l = l?;
    if !l.start_sec.is_finite() || !l.end_sec.is_finite() {
        return None;
    }
    let start = l.start_sec.clamp(0.0, duration);
    let end = l.end_sec.clamp(0.0, duration);
    (end - start >= 0.01).then_some(LoopRange {
        start_sec: start,
        end_sec: end,
    })
}

fn loop_frames(l: Option<LoopRange>) -> Option<(u64, u64)> {
    l.map(|l| (sec_to_frames(l.start_sec), sec_to_frames(l.end_sec)))
}

/// The playback engine. One session is loaded at a time.
pub struct Player {
    tx: Sender<MixerCmd>,
    shared: Arc<Shared>,
    factory: BackendFactory,
    device: OnceLock<DeviceController>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Player {
    /// Starts the mixer thread. The audio device is opened lazily, on the
    /// first `play`.
    pub fn new(events: Arc<dyn EventSink>, factory: BackendFactory) -> Self {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared {
            state: Mutex::new(PlayerState {
                playback: empty_state(0.0),
                auto_muted: Vec::new(),
                absent: Vec::new(),
                stops: 0,
            }),
            heard: AtomicU64::new(0),
            seek_epoch: AtomicU64::new(0),
            events,
            activity: Arc::new(ActivityFlag::default()),
        });
        let sh = shared.clone();
        let thread = thread::Builder::new()
            .name("splitsound-mixer".into())
            .spawn(move || MixerThread::new(rx, sh).run())
            .expect("failed to spawn the mixer thread");
        Player {
            tx,
            shared,
            factory,
            device: OnceLock::new(),
            thread: Some(thread),
        }
    }

    fn send(&self, cmd: MixerCmd) {
        let _ = self.tx.send(cmd);
    }

    fn device(&self) -> &DeviceController {
        self.device.get_or_init(|| {
            let tx = self.tx.clone();
            let tx2 = self.tx.clone();
            DeviceController::spawn(
                self.factory.clone(),
                self.shared.activity.clone(),
                move |link| {
                    let _ = tx.send(MixerCmd::Output(link));
                },
                move |msg| {
                    let _ = tx2.send(MixerCmd::DeviceLost(msg));
                },
            )
        })
    }

    /// Current state, with the position of what is being heard.
    pub fn state(&self) -> PlaybackState {
        let inner = lock(&self.shared.state);
        self.shared.snapshot(&inner.playback)
    }

    /// Id of the loaded session, if any.
    pub fn loaded_session(&self) -> Option<String> {
        lock(&self.shared.state).playback.session_id.clone()
    }

    fn open_audio(session: &Session, dir: &Path) -> IpcResult<SessionAudio> {
        let mix = MappedWav::open(&dir.join("mix.wav")).map_err(|e| {
            log::warn!("can't open mix for {}: {e}", session.id);
            IpcError::new(
                ErrorCode::FileNotFound,
                "This song's audio file is missing or damaged. Try importing the song again.",
            )
        })?;
        let mut stems = Vec::with_capacity(session.stems.len());
        for s in &session.stems {
            // Resolve inside the session folder; never trust a stored path.
            let p = dir.join("stems").join(format!("{}.wav", s.id.as_str()));
            let w = MappedWav::open(&p).map_err(|e| {
                log::warn!("can't open stem {:?} for {}: {e}", s.id, session.id);
                IpcError::new(
                    ErrorCode::FileNotFound,
                    "Some of this song's stems are missing or damaged. Split it again to recreate them.",
                )
            })?;
            stems.push((s.id, w));
        }
        stems.sort_by_key(|(id, _)| id.lane_index());
        Ok(SessionAudio {
            session_id: session.id.clone(),
            mix,
            stems,
        })
    }

    /// Loads a session (its folder is `dir`). Present channels start at 0 dB,
    /// unmuted, while absent channels (`!present`) start auto-muted; the master
    /// gain is kept. Plays stems when the session has them, the original
    /// otherwise.
    pub fn load(&self, session: &Session, dir: &Path) -> IpcResult<PlaybackState> {
        let audio = Self::open_audio(session, dir)?;
        audio.mix.prefetch(0, PREFETCH_FRAMES);
        for (_, w) in &audio.stems {
            w.prefetch(0, PREFETCH_FRAMES);
        }
        let frames = audio.mix.frames();
        let snap = {
            let mut inner = lock(&self.shared.state);
            let has_stems = !audio.stems.is_empty();
            let mut new_absent = Vec::new();
            let channels: Vec<ChannelState> = audio
                .stems
                .iter()
                .map(|(id, _)| {
                    let sid = SourceId::from(*id);
                    let present = stem_is_present(session, *id);
                    if !present {
                        new_absent.push(sid);
                    }
                    ChannelState {
                        id: sid,
                        gain_db: 0.0,
                        muted: !present,
                        solo: false,
                    }
                })
                .collect();
            inner.auto_muted = new_absent.clone();
            inner.absent = new_absent;
            let next = PlaybackState {
                session_id: Some(session.id.clone()),
                playing: false,
                position_sec: 0.0,
                duration_sec: frames as f64 / RATE as f64,
                source: if has_stems {
                    PlaybackSource::Stems
                } else {
                    PlaybackSource::Original
                },
                loop_range: None,
                master_gain_db: inner.playback.master_gain_db,
                channels,
            };
            let init = MixerInit {
                channels: next.channels.iter().map(params_of).collect(),
                master_db: next.master_gain_db,
                original: !has_stems,
                loop_frames: None,
                position: 0,
                playing: false,
            };
            inner.playback = next;
            inner.stops += 1;
            self.shared.heard.store(0, Ordering::Relaxed);
            let epoch = self.shared.seek_epoch.fetch_add(1, Ordering::AcqRel) + 1;
            let snap = self.shared.snapshot(&inner.playback);
            self.send(MixerCmd::Load(Box::new(audio), init, epoch));
            snap
        };
        self.shared.emit_snapshot(snap.clone());
        Ok(snap)
    }

    fn wait_ack(rx: Receiver<()>, timeout: Duration) -> IpcResult<()> {
        match rx.recv_timeout(timeout) {
            Ok(()) => Ok(()),
            // If the mixer thread exited, it already dropped `self.audio`
            // before dropping its receiver.
            Err(RecvTimeoutError::Disconnected) => Ok(()),
            Err(RecvTimeoutError::Timeout) => Err(IpcError::busy(
                "The audio player is still closing this song. Try again shortly.",
            )),
        }
    }

    fn unload_with_timeout(&self, timeout: Duration) -> IpcResult<()> {
        let (tx, rx) = mpsc::channel();
        let to_emit = {
            let mut inner = lock(&self.shared.state);
            if inner.playback.session_id.is_some() {
                inner.playback = empty_state(inner.playback.master_gain_db);
                inner.stops += 1;
                inner.auto_muted.clear();
                inner.absent.clear();
                self.shared.heard.store(0, Ordering::Relaxed);
                self.shared.seek_epoch.fetch_add(1, Ordering::Release);
                let snap = self.shared.snapshot(&inner.playback);
                self.send(MixerCmd::Unload(Some(tx)));
                Some(snap)
            } else {
                // Fence behind any earlier Load/Unload so no mapping is still
                // being dropped on the mixer thread when we return.
                self.send(MixerCmd::Sync(tx));
                None
            }
        };
        if let Some(snap) = to_emit {
            self.shared.emit_snapshot(snap);
        }
        // Wait (without holding the state lock) until the files are unmapped.
        Self::wait_ack(rx, timeout)
    }

    /// Unloads whatever is loaded and waits until the mixer thread has
    /// dropped every memory-mapped file.
    pub fn unload(&self) -> IpcResult<()> {
        self.unload_with_timeout(UNLOAD_TIMEOUT)
    }

    /// Unloads `session_id` if it is the loaded session, and always fences
    /// with the mixer thread so any recently replaced mappings of `session_id`
    /// are guaranteed to be dropped before this returns.
    pub fn unload_if(&self, session_id: &str) -> IpcResult<()> {
        let (tx, rx) = mpsc::channel();
        let to_emit = {
            let mut inner = lock(&self.shared.state);
            if inner.playback.session_id.as_deref() == Some(session_id) {
                inner.playback = empty_state(inner.playback.master_gain_db);
                inner.stops += 1;
                inner.auto_muted.clear();
                inner.absent.clear();
                self.shared.heard.store(0, Ordering::Relaxed);
                self.shared.seek_epoch.fetch_add(1, Ordering::Release);
                let snap = self.shared.snapshot(&inner.playback);
                self.send(MixerCmd::Unload(Some(tx)));
                Some(snap)
            } else {
                // Another session may have just replaced `session_id` via
                // `load`; wait for the mixer thread to apply that Load and
                // drop `session_id`'s old `SessionAudio`.
                self.send(MixerCmd::Sync(tx));
                None
            }
        };
        if let Some(snap) = to_emit {
            self.shared.emit_snapshot(snap);
        }
        Self::wait_ack(rx, UNLOAD_TIMEOUT)
    }

    /// Releases the files of `session_id` (so its stems folder can be
    /// replaced) while keeping it loaded in the UI. Always fences with the
    /// mixer thread so no mapping of `session_id`'s files remains alive when
    /// this returns. Returns whether it was loaded. Follow with
    /// [`Player::reattach`].
    pub fn detach(&self, session_id: &str) -> IpcResult<bool> {
        let (tx, rx) = mpsc::channel();
        let (was_loaded, to_emit) = {
            let mut inner = lock(&self.shared.state);
            let st = &mut inner.playback;
            if st.session_id.as_deref() == Some(session_id) {
                self.send(MixerCmd::Unload(Some(tx)));
                let snap = if st.playing {
                    st.playing = false;
                    Some(self.shared.snapshot(st))
                } else {
                    None
                };
                (true, snap)
            } else {
                self.send(MixerCmd::Sync(tx));
                (false, None)
            }
        };
        if let Some(snap) = to_emit {
            self.shared.emit_snapshot(snap);
        }
        Self::wait_ack(rx, UNLOAD_TIMEOUT)?;
        Ok(was_loaded)
    }

    /// Refreshes the working files of the loaded session while keeping its
    /// transport and mixer settings.
    pub fn reattach(&self, session: &Session, dir: &Path) {
        if self.loaded_session().as_deref() != Some(&session.id) {
            return;
        }
        let audio = match Self::open_audio(session, dir) {
            Ok(a) => a,
            Err(_) => {
                let _ = self.unload_if(&session.id);
                return;
            }
        };
        let snap = {
            let mut inner = lock(&self.shared.state);
            if inner.playback.session_id.as_deref() != Some(session.id.as_str()) {
                return;
            }
            let prev_auto = std::mem::take(&mut inner.auto_muted);
            let prev_absent = std::mem::take(&mut inner.absent);
            let old = std::mem::take(&mut inner.playback.channels);
            let mut new_auto = Vec::new();
            let mut new_absent = Vec::new();
            inner.playback.channels = audio
                .stems
                .iter()
                .map(|(id, _)| {
                    let sid = SourceId::from(*id);
                    let present = stem_is_present(session, *id);
                    let prev = old.iter().find(|c| c.id == sid);
                    let was_auto = prev_auto.contains(&sid);
                    let was_absent = prev_absent.contains(&sid);
                    if !present {
                        new_absent.push(sid);
                        if was_absent && !was_auto {
                            prev.cloned().unwrap_or(ChannelState {
                                id: sid,
                                gain_db: 0.0,
                                muted: true,
                                solo: false,
                            })
                        } else if !was_absent && prev.is_some_and(|p| p.muted) {
                            // Keep a manual mute set while the stem was present so a
                            // later re-split finding it present does not unmute it.
                            ChannelState {
                                id: sid,
                                gain_db: prev.map_or(0.0, |c| c.gain_db),
                                muted: true,
                                solo: false,
                            }
                        } else {
                            new_auto.push(sid);
                            ChannelState {
                                id: sid,
                                gain_db: prev.map_or(0.0, |c| c.gain_db),
                                muted: true,
                                solo: false,
                            }
                        }
                    } else {
                        match prev {
                            Some(p) => {
                                let mut ch = p.clone();
                                if was_auto {
                                    ch.muted = false;
                                }
                                ch
                            }
                            None => ChannelState {
                                id: sid,
                                gain_db: 0.0,
                                muted: false,
                                solo: false,
                            },
                        }
                    }
                })
                .collect();
            inner.auto_muted = new_auto;
            inner.absent = new_absent;
            let st = &mut inner.playback;
            if st.channels.is_empty() {
                st.source = PlaybackSource::Original;
            } else if old.is_empty() {
                // First split of a song that was loaded (whether paused or playing):
                // switch to the stems so playback controls apply immediately.
                st.source = PlaybackSource::Stems;
            }
            st.duration_sec = audio.mix.frames() as f64 / RATE as f64;
            let init = MixerInit {
                channels: st.channels.iter().map(params_of).collect(),
                master_db: st.master_gain_db,
                original: st.source == PlaybackSource::Original,
                loop_frames: loop_frames(st.loop_range),
                position: self.shared.heard.load(Ordering::Relaxed),
                playing: st.playing,
            };
            let snap = self.shared.snapshot(st);
            // No `Play` here: a playing mixer keeps playing across the swap, and
            // one that already rendered to the end must not restart while its
            // tail is still draining to the device. `init.playing` only counts
            // when the audio was detached.
            self.send(MixerCmd::Reattach(Box::new(audio), init));
            snap
        };
        self.shared.emit_snapshot(snap);
    }

    fn require_loaded(st: &PlaybackState) -> IpcResult<()> {
        if st.session_id.is_none() {
            Err(IpcError::not_found("No song is loaded."))
        } else {
            Ok(())
        }
    }

    /// Starts playback. Opens the output device if needed; rejects with
    /// `audio_device` if there is none. Opening can take seconds: a pause,
    /// load or unload in the meantime wins, and nothing starts.
    pub fn play(&self) -> IpcResult<()> {
        let stops = {
            let inner = lock(&self.shared.state);
            Self::require_loaded(&inner.playback)?;
            inner.stops
        };
        self.device()
            .ensure_open(Duration::from_secs(4))
            .map_err(|m| IpcError::new(ErrorCode::AudioDevice, m))?;
        let to_emit = {
            let mut inner = lock(&self.shared.state);
            if inner.stops != stops {
                return Ok(());
            }
            let st = &mut inner.playback;
            if st.playing {
                return Ok(());
            }
            st.playing = true;
            // Playing from the very end restarts (the mixer does the same).
            let heard = self.shared.heard.load(Ordering::Relaxed);
            if heard >= sec_to_frames(st.duration_sec) {
                let start = st.loop_range.map_or(0, |l| sec_to_frames(l.start_sec));
                self.shared.heard.store(start, Ordering::Relaxed);
            }
            let snap = self.shared.snapshot(st);
            self.send(MixerCmd::Play);
            snap
        };
        self.shared.emit_snapshot(to_emit);
        Ok(())
    }

    pub fn pause(&self) {
        let to_emit = {
            let mut inner = lock(&self.shared.state);
            inner.stops += 1;
            let st = &mut inner.playback;
            if st.playing {
                st.playing = false;
                let snap = self.shared.snapshot(st);
                self.send(MixerCmd::Pause);
                Some(snap)
            } else {
                None
            }
        };
        if let Some(snap) = to_emit {
            self.shared.emit_snapshot(snap);
        }
    }

    /// Points the play head at `frame`: reported from now on, and rendered as
    /// soon as the mixer gets there. The caller holds the state lock.
    fn move_head(&self, frame: u64) {
        let epoch = self.shared.seek_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.shared.heard.store(frame, Ordering::Relaxed);
        self.send(MixerCmd::Seek(frame, epoch));
    }

    /// Moves the play head. With a loop set it may go anywhere: past the end
    /// of the loop, playback runs on to the end of the song.
    pub fn seek(&self, position_sec: f64) -> IpcResult<()> {
        let tick = {
            let inner = lock(&self.shared.state);
            let st = &inner.playback;
            Self::require_loaded(st)?;
            let sec = if position_sec.is_finite() {
                position_sec.clamp(0.0, st.duration_sec)
            } else {
                0.0
            };
            self.move_head(sec_to_frames(sec));
            if !st.playing {
                Some(PlaybackTick {
                    position_sec: sec,
                    levels: zero_levels(st),
                })
            } else {
                None
            }
        };
        if let Some(tick) = tick {
            self.shared.events.emit(AppEvent::PlaybackTick(tick));
        }
        Ok(())
    }

    pub fn set_channel(
        &self,
        id: SourceId,
        gain_db: Option<f64>,
        muted: Option<bool>,
        solo: Option<bool>,
    ) -> IpcResult<()> {
        let snap = {
            let mut inner = lock(&self.shared.state);
            Self::require_loaded(&inner.playback)?;
            let Some(index) = inner.playback.channels.iter().position(|c| c.id == id) else {
                return Err(IpcError::not_found(
                    "That stem isn't part of the loaded song.",
                ));
            };
            if muted.is_some() || solo.is_some() {
                inner.auto_muted.retain(|&s| s != id);
            }
            let st = &mut inner.playback;
            let ch = &mut st.channels[index];
            if let Some(g) = gain_db {
                ch.gain_db = mixer::clamp_db(g);
            }
            match (muted, solo) {
                (Some(true), Some(true)) => {
                    ch.solo = true;
                    ch.muted = false;
                }
                (Some(m), Some(s)) => {
                    ch.muted = m;
                    ch.solo = s;
                }
                (Some(true), None) => {
                    ch.muted = true;
                    ch.solo = false;
                }
                (Some(false), None) => {
                    ch.muted = false;
                }
                (None, Some(true)) => {
                    ch.solo = true;
                    ch.muted = false;
                }
                (None, Some(false)) => {
                    ch.solo = false;
                }
                (None, None) => {}
            }
            let p = params_of(ch);
            let switched = st.source == PlaybackSource::Original;
            if switched {
                st.source = PlaybackSource::Stems;
            }
            let snap = self.shared.snapshot(st);
            self.send(MixerCmd::Channel(index, p));
            if switched {
                self.send(MixerCmd::Original(false));
            }
            snap
        };
        self.shared.emit_snapshot(snap);
        Ok(())
    }

    pub fn set_master(&self, gain_db: f64) {
        let snap = {
            let mut inner = lock(&self.shared.state);
            let st = &mut inner.playback;
            st.master_gain_db = mixer::clamp_db(gain_db);
            let snap = self.shared.snapshot(st);
            self.send(MixerCmd::Master(st.master_gain_db));
            snap
        };
        self.shared.emit_snapshot(snap);
    }

    pub fn set_source(&self, source: PlaybackSource) -> IpcResult<()> {
        let to_emit = {
            let mut inner = lock(&self.shared.state);
            let st = &mut inner.playback;
            Self::require_loaded(st)?;
            if source == PlaybackSource::Stems && st.channels.is_empty() {
                return Err(IpcError::not_found("This song hasn't been split yet."));
            }
            if st.source != source {
                st.source = source;
                let snap = self.shared.snapshot(st);
                self.send(MixerCmd::Original(source == PlaybackSource::Original));
                Some(snap)
            } else {
                None
            }
        };
        if let Some(snap) = to_emit {
            self.shared.emit_snapshot(snap);
        }
        Ok(())
    }

    /// Sets or clears the loop. Requests that are not a valid range inside
    /// the song (non-finite, reversed, shorter than 10 ms) clear it. A play
    /// head at or past the end of the new loop moves to its start, playing or
    /// not.
    pub fn set_loop(&self, range: Option<LoopRange>) -> IpcResult<()> {
        let snap = {
            let mut inner = lock(&self.shared.state);
            let st = &mut inner.playback;
            Self::require_loaded(st)?;
            let l = normalise_loop(range, st.duration_sec);
            st.loop_range = l;
            if let Some(l) = l {
                let heard = self.shared.heard.load(Ordering::Relaxed);
                if heard >= sec_to_frames(l.end_sec) {
                    self.move_head(sec_to_frames(l.start_sec));
                }
            }
            let snap = self.shared.snapshot(st);
            self.send(MixerCmd::Loop(loop_frames(l)));
            snap
        };
        self.shared.emit_snapshot(snap);
        Ok(())
    }

    /// Linear gains for a mixdown of `session_id` at the current mixer
    /// settings (mute/solo applied), plus the master gain. `None` if that
    /// session is not loaded.
    pub fn mixdown_gains(&self, session_id: &str) -> Option<(Vec<(StemId, f32)>, f32)> {
        let inner = lock(&self.shared.state);
        let st = &inner.playback;
        if st.session_id.as_deref() != Some(session_id) {
            return None;
        }
        let params: Vec<ChannelParams> = st.channels.iter().map(params_of).collect();
        let mut gains = vec![0f32; params.len()];
        mixer::effective_gains(&params, &mut gains);
        let stems = st
            .channels
            .iter()
            .zip(gains)
            .filter_map(|(c, g)| c.id.stem().map(|s| (s, g)))
            .collect();
        Some((stems, mixer::db_to_gain(st.master_gain_db)))
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        let _ = self.tx.send(MixerCmd::Shutdown);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn zero_levels(st: &PlaybackState) -> Vec<Level> {
    st.channels
        .iter()
        .map(|c| Level {
            id: c.id,
            peak: 0.0,
        })
        .chain(std::iter::once(Level {
            id: SourceId::Mix,
            peak: 0.0,
        }))
        .collect()
}

/* ------------------------------------------------------------------ */
/* Mixer thread                                                        */
/* ------------------------------------------------------------------ */

struct Mark {
    /// Cumulative device frames pushed when this block ends.
    end: u64,
    /// Song position after this block.
    pos: u64,
    /// Seek epoch active when this block was rendered.
    epoch: u64,
    peaks: [f32; MAX_METERS],
    ended: bool,
    stopped: bool,
}

/// The end of the audio, still on its way through the resampler after the
/// core stopped.
struct Tail {
    /// Device frames left to render.
    left: usize,
    /// Why the core stopped, reported with the last block of the tail.
    outcome: RenderOutcome,
}

struct Out {
    producer: Producer<f32>,
    counters: Arc<DeviceCounters>,
    rate: u32,
    resampler: Resampler,
    tail: Option<Tail>,
    pushed: u64,
}

impl Out {
    /// Forgets audio the resampler still holds, so the next song does not
    /// start with it.
    fn discard_tail(&mut self) {
        self.tail = None;
        self.resampler.reset();
    }

    /// Frames to keep queued: enough for the device to take two callbacks'
    /// worth before the mixer thread gets to run again.
    fn ahead_frames(&self) -> usize {
        let largest = self.counters.largest_callback.load(Ordering::Relaxed) as usize;
        let ms = if largest == 0 {
            AHEAD_UNKNOWN_MS
        } else {
            AHEAD_MS
        };
        (self.rate as usize * ms / 1000)
            .max(largest * 2 + BLOCK)
            .clamp(BLOCK * 2, RING_FRAMES - BLOCK)
    }
}

struct MixerThread {
    // Declared before `rx` so mapped files always drop before `rx` disconnects.
    audio: Option<Box<SessionAudio>>,
    rx: Receiver<MixerCmd>,
    shared: Arc<Shared>,
    core: MixerCore,
    out: Option<Out>,
    marks: VecDeque<Mark>,
    block: Vec<f32>,
    tick_peaks: [f32; MAX_METERS],
    last_tick: Instant,
    ids: Vec<SourceId>,
    epoch: u64,
    last_prefetch_pos: u64,
}

impl MixerThread {
    fn new(rx: Receiver<MixerCmd>, shared: Arc<Shared>) -> Self {
        MixerThread {
            audio: None,
            rx,
            shared,
            core: MixerCore::new(0, 0),
            out: None,
            marks: VecDeque::with_capacity(RING_FRAMES / BLOCK + 8),
            block: vec![0.0; BLOCK * 2],
            tick_peaks: [0.0; MAX_METERS],
            last_tick: Instant::now(),
            ids: Vec::new(),
            epoch: 0,
            last_prefetch_pos: u64::MAX,
        }
    }

    fn prefetch_at(&mut self, frame: u64) {
        let Some(audio) = &self.audio else {
            return;
        };
        if self.core.needs_mix_source() {
            audio.mix.prefetch(frame, PREFETCH_FRAMES);
        }
        for (i, (_, stem)) in audio.stems.iter().enumerate() {
            if self.core.needs_stem_source(i) {
                stem.prefetch(frame, PREFETCH_FRAMES);
            }
        }
        self.last_prefetch_pos = frame;
    }

    /// True while audio is being rendered or is still on its way to the device.
    fn is_busy(&self) -> bool {
        self.core.is_active()
            || !self.marks.is_empty()
            || self.out.as_ref().is_some_and(|out| out.tail.is_some())
    }

    fn run(mut self) {
        loop {
            // Block indefinitely when idle/paused (0 wakeups/s); poll at ~250 Hz
            // against the render-ahead buffer while playing or draining.
            let recv_result = if self.is_busy() {
                self.rx.recv_timeout(Duration::from_millis(4))
            } else {
                match self.rx.recv() {
                    Ok(cmd) => Ok(cmd),
                    Err(_) => Err(RecvTimeoutError::Disconnected),
                }
            };
            match recv_result {
                Ok(cmd) => {
                    if !self.handle(cmd) {
                        drop(self.audio.take());
                        return;
                    }
                    while let Ok(cmd) = self.rx.try_recv() {
                        if !self.handle(cmd) {
                            drop(self.audio.take());
                            return;
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    drop(self.audio.take());
                    return;
                }
            }
            self.render_ahead();
            self.follow_device();
        }
    }

    fn install_audio(&mut self, audio: Box<SessionAudio>, init: MixerInit, preserve_live: bool) {
        // Live while the core is rendering, and also while blocks it already
        // rendered are still queued for the device (a pause fade, or the tail
        // of a track that reached its end): rewinding to the heard position
        // then would play that queued audio a second time.
        let live = preserve_live && self.audio.is_some() && self.is_busy();
        // Playback started while the audio was detached: the empty core had
        // nothing to play, so this one has to start.
        let start = self.audio.is_none() && init.playing;
        let prev_pos = self.core.position();
        let prev_transport = self.core.transport();
        let prev_xfade = self.core.xfade();
        let prev_playing = self.core.is_playing();
        let prev_ended = self.core.has_ended();
        // Drop any previous session's mappings before installing the new one.
        drop(self.audio.take());
        let frames = audio.mix.frames();
        self.core = MixerCore::new(audio.stems.len(), frames);
        for (i, p) in init.channels.iter().enumerate() {
            self.core.set_channel(i, *p);
        }
        self.core.set_master_db(init.master_db);
        let pos = if live {
            prev_pos.min(frames)
        } else {
            init.position
        };
        // The loop first: setting it would pull a head past its end back in.
        self.core.set_loop(init.loop_frames);
        self.core.seek(pos);
        if live {
            self.core
                .restore_live(prev_transport, prev_xfade, prev_playing, prev_ended);
        } else if start {
            self.core.play();
        }
        self.core.set_original(init.original);
        self.ids = audio
            .stems
            .iter()
            .map(|(id, _)| SourceId::from(*id))
            .collect();
        self.audio = Some(audio);
        self.last_prefetch_pos = u64::MAX;
        self.prefetch_at(self.core.position());
        if !live {
            self.marks.clear();
            self.tick_peaks = [0.0; MAX_METERS];
            if let Some(out) = &mut self.out {
                out.discard_tail();
            }
        }
    }

    /// Returns false on shutdown.
    fn handle(&mut self, cmd: MixerCmd) -> bool {
        match cmd {
            MixerCmd::Load(audio, init, epoch) => {
                self.epoch = self.epoch.max(epoch);
                self.install_audio(audio, init, false);
            }
            MixerCmd::Reattach(audio, init) => self.install_audio(audio, init, true),
            MixerCmd::Unload(ack) => {
                drop(self.audio.take());
                self.core = MixerCore::new(0, 0);
                self.ids.clear();
                self.marks.clear();
                if let Some(out) = &mut self.out {
                    out.discard_tail();
                }
                self.last_prefetch_pos = u64::MAX;
                if let Some(ack) = ack {
                    let _ = ack.send(());
                }
            }
            MixerCmd::Sync(ack) => {
                let _ = ack.send(());
            }
            MixerCmd::Play => {
                self.core.play();
                // The end of the track may still be queued if playback was
                // paused and restarted just after reaching it.
                for mark in &mut self.marks {
                    mark.ended = false;
                }
            }
            MixerCmd::Pause => self.core.pause(),
            MixerCmd::Seek(f, ep) => {
                // Never backwards: a new output or a loop jump may have moved
                // on to a newer epoch while this seek was queued.
                self.epoch = self.epoch.max(ep);
                self.core.seek(f);
                self.prefetch_at(f);
            }
            MixerCmd::Channel(i, p) => self.core.set_channel(i, p),
            MixerCmd::Master(db) => self.core.set_master_db(db),
            MixerCmd::Original(o) => self.core.set_original(o),
            MixerCmd::Loop(l) => self.set_loop(l),
            MixerCmd::Output(link) => {
                // Anything rendered for the old stream is gone: resume from
                // what was last heard.
                self.marks.clear();
                self.epoch = self.shared.seek_epoch.load(Ordering::Acquire);
                let prefetch_pos = if self.audio.is_some() {
                    let p = self.shared.heard.load(Ordering::Relaxed);
                    self.core.seek(p);
                    Some(p)
                } else {
                    None
                };
                if let Some(p) = prefetch_pos {
                    self.prefetch_at(p);
                }
                self.out = Some(Out {
                    producer: link.producer,
                    counters: link.counters,
                    rate: link.sample_rate,
                    resampler: Resampler::new(RATE, link.sample_rate),
                    tail: None,
                    pushed: 0,
                });
            }
            MixerCmd::DeviceLost(msg) => {
                log::warn!("playback stopped: {msg}");
                self.out = None;
                self.marks.clear();
                self.core.stop_now();
                self.core.seek(self.shared.heard.load(Ordering::Relaxed));
                let snap = {
                    let mut inner = lock(&self.shared.state);
                    let st = &mut inner.playback;
                    if st.playing {
                        st.playing = false;
                        Some(self.shared.snapshot(st))
                    } else {
                        None
                    }
                };
                if let Some(snap) = snap {
                    self.shared.emit_snapshot(snap);
                }
            }
            #[cfg(test)]
            MixerCmd::HoldForTest(release) => {
                let _ = release.recv();
            }
            MixerCmd::Shutdown => {
                drop(self.audio.take());
                return false;
            }
        }
        true
    }

    fn set_loop(&mut self, range: Option<(u64, u64)>) {
        let before = self.core.position();
        self.core.set_loop(range);
        let position = self.core.position();
        if position == before {
            return;
        }
        // The core is ahead of what the player knows, so the head can be past
        // the loop's end here only. Report the jump like a seek, or the blocks
        // still queued would move the reported position back out of the loop.
        let state = lock(&self.shared.state);
        let newer_seek_queued = self.shared.seek_epoch.load(Ordering::Acquire) != self.epoch;
        if !newer_seek_queued {
            self.epoch += 1;
            self.shared.seek_epoch.store(self.epoch, Ordering::Release);
            self.shared.heard.store(position, Ordering::Relaxed);
        }
        drop(state);
        self.prefetch_at(position);
    }

    fn render_ahead(&mut self) {
        let busy = self.is_busy();
        let Some(audio) = &self.audio else {
            self.shared.activity.set(!self.marks.is_empty());
            return;
        };
        if self.core.is_active() {
            let pos = self.core.position();
            if pos.abs_diff(self.last_prefetch_pos) >= 22_050 {
                if self.core.needs_mix_source() {
                    audio.mix.prefetch(pos, PREFETCH_FRAMES);
                }
                for (i, (_, stem)) in audio.stems.iter().enumerate() {
                    if self.core.needs_stem_source(i) {
                        stem.prefetch(pos, PREFETCH_FRAMES);
                    }
                }
                self.last_prefetch_pos = pos;
            }
        }
        let Some(out) = &mut self.out else {
            self.shared.activity.set(!self.marks.is_empty());
            return;
        };
        self.shared.activity.set(busy);
        if out.producer.is_abandoned() {
            return;
        }
        let target = out.ahead_frames();
        let mut arr: [&[f32]; mixer::MAX_CHANNELS] = [&[]; mixer::MAX_CHANNELS];
        for (i, (_, w)) in audio.stems.iter().enumerate().take(mixer::MAX_CHANNELS) {
            arr[i] = w.samples();
        }
        let n = audio.stems.len().min(mixer::MAX_CHANNELS);
        let src = Sources {
            stems: &arr[..n],
            mix: audio.mix.samples(),
        };
        while self.core.is_active() || out.tail.is_some() {
            let free = out.producer.slots() / 2;
            let filled = RING_FRAMES - free;
            if filled >= target || free < BLOCK {
                break;
            }
            let mut outcome = RenderOutcome::default();
            if self.core.is_active() {
                // Playing again before the tail was through: carry on from it.
                out.tail = None;
                let core = &mut self.core;
                out.resampler.process(&mut self.block, |buf| {
                    let o = core.render(&src, buf);
                    outcome.reached_end |= o.reached_end;
                    outcome.stopped |= o.stopped;
                });
                let left = out.resampler.pending_frames();
                if (outcome.reached_end || outcome.stopped) && left > 0 {
                    out.tail = Some(Tail { left, outcome });
                    outcome = RenderOutcome::default();
                }
            } else if let Some(tail) = &mut out.tail {
                out.resampler.process(&mut self.block, |buf| buf.fill(0.0));
                tail.left = tail.left.saturating_sub(BLOCK);
                if tail.left == 0 {
                    outcome = tail.outcome;
                    out.discard_tail();
                }
            }
            if let Ok(chunk) = out.producer.write_chunk_uninit(BLOCK * 2) {
                let _ = chunk.fill_from_iter(self.block.iter().copied());
            }
            out.pushed += BLOCK as u64;
            let mut peaks = [0f32; MAX_METERS];
            self.core.take_meters(&mut peaks[..n + 1]);
            // Keep the master meter in the last slot regardless of channel count.
            if n + 1 < MAX_METERS {
                peaks[MAX_METERS - 1] = peaks[n];
                peaks[n] = 0.0;
            }
            self.marks.push_back(Mark {
                end: out.pushed,
                pos: self.core.position(),
                epoch: self.epoch,
                peaks,
                ended: outcome.reached_end,
                stopped: outcome.stopped,
            });
        }
    }

    /// Retires blocks the device has played: updates the heard position,
    /// sends ticks and handles end-of-track.
    fn follow_device(&mut self) {
        let Some(out) = &self.out else { return };
        let played = out.counters.played.load(Ordering::Relaxed);
        let cur_epoch = self.shared.seek_epoch.load(Ordering::Acquire);
        let mut consumed = false;
        let mut ended = false;
        let mut stopped = false;
        while self.marks.front().is_some_and(|m| m.end <= played) {
            let m = self.marks.pop_front().expect("checked");
            for (a, b) in self.tick_peaks.iter_mut().zip(m.peaks) {
                *a = a.max(b);
            }
            if m.epoch >= cur_epoch {
                self.shared.heard.store(m.pos, Ordering::Relaxed);
            }
            ended |= m.ended;
            stopped |= m.stopped;
            consumed = true;
        }
        if ended {
            let snap = {
                let mut inner = lock(&self.shared.state);
                let st = &mut inner.playback;
                if st.session_id.is_some() {
                    st.playing = false;
                    Some(self.shared.snapshot(st))
                } else {
                    None
                }
            };
            if let Some(snap) = snap {
                self.shared.emit_snapshot(snap);
            }
        }
        let due = self.last_tick.elapsed() >= TICK_EVERY;
        if (consumed && due) || ended || stopped {
            self.emit_tick(ended || stopped);
        }
    }

    fn emit_tick(&mut self, silent: bool) {
        self.last_tick = Instant::now();
        let peaks = std::mem::replace(&mut self.tick_peaks, [0.0; MAX_METERS]);
        let level = |p: f32| if silent { 0.0 } else { p as f64 };
        let mut levels: Vec<Level> = self
            .ids
            .iter()
            .enumerate()
            .map(|(i, id)| Level {
                id: *id,
                peak: level(peaks[i]),
            })
            .collect();
        levels.push(Level {
            id: SourceId::Mix,
            peak: level(peaks[MAX_METERS - 1]),
        });
        let position_sec = self.shared.heard.load(Ordering::Relaxed) as f64 / RATE as f64;
        self.shared
            .events
            .emit(AppEvent::PlaybackTick(PlaybackTick {
                position_sec,
                levels,
            }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::output::{AudioBackend, FakeBackend, Feed, NoDeviceBackend, OpenStream};
    use crate::audio::wav;
    use crate::ipc::{
        AnalysisStatus, RecordingSink, SessionStatus, SplitMode, StemInfo, TrackInfo,
    };
    use std::path::PathBuf;

    fn session(id: &str, dir: &Path, stems: &[StemId]) -> Session {
        Session {
            id: id.into(),
            created_at: "2026-01-01T00:00:00.000Z".into(),
            track: TrackInfo {
                path: "/x.wav".into(),
                file_name: "x.wav".into(),
                title: "X".into(),
                artist: None,
                album: None,
                duration_sec: 0.5,
                sample_rate: 44_100,
                channels: 2,
                codec: "WAV".into(),
                bitrate_kbps: None,
                file_size_bytes: 0,
                has_artwork: false,
            },
            status: if stems.is_empty() {
                SessionStatus::Imported
            } else {
                SessionStatus::Ready
            },
            analysis: AnalysisStatus::Done,
            detections: vec![],
            suggested_mode: SplitMode::Band,
            split: None,
            stems: stems
                .iter()
                .map(|s| StemInfo {
                    id: *s,
                    path: dir
                        .join("stems")
                        .join(format!("{}.wav", s.as_str()))
                        .to_string_lossy()
                        .into(),
                    present: true,
                    active_fraction: 1.0,
                    peak_db: 0.0,
                    rms_db: 0.0,
                    activity: vec![],
                    contains: vec![],
                })
                .collect(),
            error: None,
        }
    }

    /// Writes a 0.5 s session with a quiet mix and a loud vocals stem.
    fn fixture(stems: &[StemId]) -> (PathBuf, Session) {
        let dir = std::env::temp_dir().join(format!("ss-player-{}", crate::util::new_session_id()));
        std::fs::create_dir_all(dir.join("stems")).unwrap();
        let frames = 22_050;
        wav::write_working(&dir.join("mix.wav"), &vec![0.1; frames * 2]).unwrap();
        for (i, s) in stems.iter().enumerate() {
            let v = if i == 0 { 0.5 } else { 0.05 };
            wav::write_working(
                &dir.join("stems").join(format!("{}.wav", s.as_str())),
                &vec![v; frames * 2],
            )
            .unwrap();
        }
        let id = crate::util::new_session_id();
        let s = session(&id, &dir, stems);
        (dir, s)
    }

    fn fake_factory(speed: f64) -> BackendFactory {
        Arc::new(move || {
            Box::new(FakeBackend {
                sample_rate: 48_000,
                speed,
                captured: Arc::new(Mutex::new(Vec::new())),
            }) as Box<dyn AudioBackend>
        })
    }

    fn wait_for(
        sink: &RecordingSink,
        timeout: Duration,
        pred: impl Fn(&[AppEvent]) -> bool,
    ) -> Vec<AppEvent> {
        let t0 = Instant::now();
        loop {
            let ev = sink.snapshot();
            if pred(&ev) || t0.elapsed() > timeout {
                return ev;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn no_output_device_is_an_audio_device_error() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(
            sink.clone(),
            Arc::new(|| Box::new(NoDeviceBackend) as Box<dyn AudioBackend>),
        );
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        let st = player.load(&s, &dir).unwrap();
        assert_eq!(st.channels.len(), 2);
        assert_eq!(st.source, PlaybackSource::Stems);
        let err = player.play().unwrap_err();
        assert_eq!(err.code, ErrorCode::AudioDevice);
        assert!(!player.state().playing);
        // Everything else still works without a device.
        player.seek(0.25).unwrap();
        assert!((player.state().position_sec - 0.25).abs() < 1e-3);
        player
            .set_channel(SourceId::Vocals, Some(-6.0), None, Some(true))
            .unwrap();
        assert_eq!(
            player
                .set_channel(SourceId::Mix, Some(0.0), None, None)
                .unwrap_err()
                .code,
            ErrorCode::NotFound
        );
        player.unload().unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn plays_to_the_end_with_ticks_and_stops() {
        let sink = Arc::new(RecordingSink::default());
        // Twice real time so the 0.5 s file finishes quickly.
        let player = Player::new(sink.clone(), fake_factory(2.0));
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        player.load(&s, &dir).unwrap();
        player
            .set_channel(SourceId::Instrumental, None, Some(true), None)
            .unwrap();
        sink.take();
        player.play().unwrap();
        let events = wait_for(&sink, Duration::from_secs(5), |ev| {
            ev.iter()
                .any(|e| matches!(e, AppEvent::PlaybackState(s) if !s.playing))
        });
        let ticks: Vec<&PlaybackTick> = events
            .iter()
            .filter_map(|e| match e {
                AppEvent::PlaybackTick(t) => Some(t),
                _ => None,
            })
            .collect();
        assert!(ticks.len() >= 3, "got {} ticks", ticks.len());
        // Positions never go backwards and end at the end.
        assert!(
            ticks
                .windows(2)
                .all(|w| w[1].position_sec >= w[0].position_sec)
        );
        let last = player.state();
        assert!(!last.playing);
        assert!(
            (last.position_sec - 0.5).abs() < 0.01,
            "{}",
            last.position_sec
        );
        // Levels: vocals at 0.5, muted instrumental silent, master = vocals.
        let loud = ticks
            .iter()
            .find(|t| {
                t.levels
                    .iter()
                    .any(|l| l.id == SourceId::Vocals && l.peak > 0.4)
            })
            .expect("a tick with vocals audible");
        assert_eq!(loud.levels.len(), 3);
        assert_eq!(loud.levels[1].id, SourceId::Instrumental);
        assert!(loud.levels[1].peak < 0.01);
        assert_eq!(loud.levels[2].id, SourceId::Mix);
        assert!((loud.levels[2].peak - 0.5).abs() < 0.05);
        // Play again from the end restarts.
        player.play().unwrap();
        thread::sleep(Duration::from_millis(100));
        assert!(player.state().position_sec < 0.45);
        player.pause();
        player.unload().unwrap();
        assert_eq!(player.state().session_id, None);
        assert_eq!(MappedWav::live_mappings_under(&dir), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_second_song_reports_its_position_too() {
        let player = Player::new(Arc::new(RecordingSink::default()), fake_factory(0.25));
        let (dir_a, a) = fixture(&[StemId::Vocals]);
        let (dir_b, b) = fixture(&[StemId::Vocals]);
        for (dir, s) in [(&dir_a, &a), (&dir_b, &b)] {
            player.load(s, dir).unwrap();
            player.play().unwrap();
            let t0 = Instant::now();
            while player.state().position_sec < 0.05 && t0.elapsed() < Duration::from_secs(3) {
                thread::sleep(Duration::from_millis(5));
            }
            assert!(player.state().position_sec >= 0.05, "the playhead moves");
        }
        player.unload().unwrap();
        std::fs::remove_dir_all(dir_a).unwrap();
        std::fs::remove_dir_all(dir_b).unwrap();
    }

    /// Plays half a second of silence on the real default output device.
    /// Ignored by default (CI has no device); run with `--ignored`.
    #[test]
    #[ignore]
    fn real_device_smoke_test() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink.clone(), crate::audio::output::CpalBackend::factory());
        let dir = std::env::temp_dir().join(format!("ss-real-{}", crate::util::new_session_id()));
        std::fs::create_dir_all(dir.join("stems")).unwrap();
        wav::write_working(&dir.join("mix.wav"), &vec![0.0; 22_050 * 2]).unwrap();
        let s = session(&crate::util::new_session_id(), &dir, &[]);
        player.load(&s, &dir).unwrap();
        sink.take();
        match player.play() {
            Ok(()) => {
                let ev = wait_for(&sink, Duration::from_secs(5), |ev| {
                    ev.iter()
                        .any(|e| matches!(e, AppEvent::PlaybackState(s) if !s.playing && s.session_id.is_some()) )
                        && ev.iter().filter(|e| matches!(e, AppEvent::PlaybackTick(_))).count() > 3
                });
                let ticks = ev
                    .iter()
                    .filter(|e| matches!(e, AppEvent::PlaybackTick(_)))
                    .count();
                eprintln!("real device: {:?}, {ticks} ticks", player.device().status());
                assert!(ticks > 3);
                assert!((player.state().position_sec - 0.5).abs() < 0.02);
            }
            Err(e) => {
                eprintln!("no usable output device here: {}", e.message);
                assert_eq!(e.code, ErrorCode::AudioDevice);
            }
        }
        player.unload().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn source_and_loop_validation() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink.clone(), fake_factory(1.0));
        let (dir, s) = fixture(&[]);
        let st = player.load(&s, &dir).unwrap();
        assert_eq!(st.source, PlaybackSource::Original);
        assert!(st.channels.is_empty());
        assert_eq!(
            player.set_source(PlaybackSource::Stems).unwrap_err().code,
            ErrorCode::NotFound
        );
        player
            .set_loop(Some(LoopRange {
                start_sec: 0.1,
                end_sec: 9.0,
            }))
            .unwrap();
        assert_eq!(
            player.state().loop_range,
            Some(LoopRange {
                start_sec: 0.1,
                end_sec: 0.5
            })
        );
        player
            .set_loop(Some(LoopRange {
                start_sec: 0.3,
                end_sec: 0.2,
            }))
            .unwrap();
        assert_eq!(player.state().loop_range, None);
        player.set_master(42.0);
        assert_eq!(player.state().master_gain_db, mixer::MAX_GAIN_DB);
        player.set_master(-1000.0);
        assert_eq!(player.state().master_gain_db, mixer::MIN_GAIN_DB);
        // Master survives a reload.
        player.load(&s, &dir).unwrap();
        assert_eq!(player.state().master_gain_db, mixer::MIN_GAIN_DB);
        player.unload().unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mixdown_gains_follow_mute_and_solo() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink, fake_factory(1.0));
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Drums, StemId::Other]);
        player.load(&s, &dir).unwrap();
        player
            .set_channel(SourceId::Drums, Some(-6.0), None, Some(true))
            .unwrap();
        player
            .set_channel(SourceId::Vocals, None, Some(true), Some(true))
            .unwrap();
        let (g, master) = player.mixdown_gains(&s.id).unwrap();
        assert_eq!(g[0], (StemId::Vocals, 1.0));
        assert_eq!(g[1].0, StemId::Drums);
        assert!((g[1].1 - mixer::db_to_gain(-6.0)).abs() < 1e-6);
        assert_eq!(g[2], (StemId::Other, 0.0));
        assert_eq!(master, 1.0);
        assert!(player.mixdown_gains("someone-else").is_none());
        player.unload().unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn solo_and_mute_are_mutually_exclusive() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink, fake_factory(1.0));
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Drums, StemId::Other]);
        player.load(&s, &dir).unwrap();

        // 1. Solo a channel, then mute it: solo clears, other stems become audible.
        player
            .set_channel(SourceId::Vocals, None, None, Some(true))
            .unwrap();
        player
            .set_channel(SourceId::Vocals, None, Some(true), None)
            .unwrap();
        let vocals = player
            .state()
            .channels
            .into_iter()
            .find(|c| c.id == SourceId::Vocals)
            .unwrap();
        assert!(vocals.muted);
        assert!(!vocals.solo);
        let (g, _) = player.mixdown_gains(&s.id).unwrap();
        assert_eq!(g[0], (StemId::Vocals, 0.0));
        assert!(g[1].1 > 0.0);
        assert!(g[2].1 > 0.0);

        // 2. Solo that muted channel: mute clears, solo turns on.
        player
            .set_channel(SourceId::Vocals, None, None, Some(true))
            .unwrap();
        let vocals = player
            .state()
            .channels
            .into_iter()
            .find(|c| c.id == SourceId::Vocals)
            .unwrap();
        assert!(!vocals.muted);
        assert!(vocals.solo);
        let (g, _) = player.mixdown_gains(&s.id).unwrap();
        assert!(g[0].1 > 0.0);
        assert_eq!(g[1], (StemId::Drums, 0.0));
        assert_eq!(g[2], (StemId::Other, 0.0));

        // 3. With two channels soloed, muting one clears its solo while keeping the other soloed.
        player
            .set_channel(SourceId::Drums, None, None, Some(true))
            .unwrap();
        player
            .set_channel(SourceId::Vocals, None, Some(true), None)
            .unwrap();
        let st = player.state();
        let vocals = st
            .channels
            .iter()
            .find(|c| c.id == SourceId::Vocals)
            .unwrap();
        let drums = st
            .channels
            .iter()
            .find(|c| c.id == SourceId::Drums)
            .unwrap();
        assert!(vocals.muted && !vocals.solo);
        assert!(!drums.muted && drums.solo);
        let (g, _) = player.mixdown_gains(&s.id).unwrap();
        assert_eq!(g[0], (StemId::Vocals, 0.0));
        assert!(g[1].1 > 0.0);
        assert_eq!(g[2], (StemId::Other, 0.0));

        // 4. Passing (Some(true), Some(true)) leaves solo=true, muted=false (never both true).
        player
            .set_channel(SourceId::Other, None, Some(true), Some(true))
            .unwrap();
        let other = player
            .state()
            .channels
            .into_iter()
            .find(|c| c.id == SourceId::Other)
            .unwrap();
        assert!(other.solo);
        assert!(!other.muted);

        player.unload().unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unload_if_and_detach_synchronously_release_all_mappings() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink, fake_factory(1.0));
        let (dir_a, a) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        let (dir_b, b) = fixture(&[StemId::Vocals, StemId::Instrumental]);

        player.load(&a, &dir_a).unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir_a), 3);

        // Unloading the loaded session drops every mapping before returning.
        player.unload_if(&a.id).unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir_a), 0);

        // Switching from A to B and immediately calling unload_if(A) still
        // fences with the mixer thread so A's old mappings are dropped before
        // unload_if(A) returns (even though `state.session_id` is already B).
        player.load(&a, &dir_a).unwrap();
        player.load(&b, &dir_b).unwrap();
        player.unload_if(&a.id).unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir_a), 0);
        assert_eq!(MappedWav::live_mappings_under(&dir_b), 3);

        // `detach` releases B's mappings synchronously while keeping B selected.
        assert!(player.detach(&b.id).unwrap());
        assert_eq!(MappedWav::live_mappings_under(&dir_b), 0);
        assert_eq!(player.loaded_session().as_deref(), Some(b.id.as_str()));

        // `reattach` maps them again; `unload` clears everything.
        player.reattach(&b, &dir_b);
        assert_eq!(MappedWav::live_mappings_under(&dir_b), 3);
        player.unload().unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir_b), 0);

        std::fs::remove_dir_all(dir_a).unwrap();
        std::fs::remove_dir_all(dir_b).unwrap();
    }

    #[test]
    fn unload_surfaces_busy_error_when_mixer_does_not_ack_in_time() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink, fake_factory(1.0));
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        player.load(&s, &dir).unwrap();
        let (tx, rx) = mpsc::channel();
        player.send(MixerCmd::HoldForTest(rx));
        let err = player
            .unload_with_timeout(Duration::from_millis(40))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Busy);
        // Release the mixer thread; a subsequent unload finishes cleanly.
        drop(tx);
        player.unload().unwrap();
        assert_eq!(MappedWav::live_mappings_under(&dir), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reattach_while_playing_and_channel_edit_switch_from_original_to_stems() {
        let sink = Arc::new(RecordingSink::default());
        // A quarter of real time: the 0.5 s file lasts 2 s, so a stalled CI
        // machine cannot reach its end before the assertions below.
        let player = Player::new(sink.clone(), fake_factory(0.25));
        let (dir, mut s_unsplit) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        s_unsplit.stems.clear();
        player.load(&s_unsplit, &dir).unwrap();
        assert_eq!(player.state().source, PlaybackSource::Original);
        sink.take();
        player.play().unwrap();
        assert!(player.state().playing);

        // Wait until live audio is playing and ticks have advanced before
        // attaching stems without detaching (the real first-split path).
        wait_for(&sink, Duration::from_secs(2), |ev| {
            ev.iter()
                .any(|e| matches!(e, AppEvent::PlaybackTick(t) if t.position_sec > 0.02))
        });
        let pos_before = player.state().position_sec;

        let mut s_split = s_unsplit.clone();
        s_split.stems = session(&s_split.id, &dir, &[StemId::Vocals, StemId::Instrumental]).stems;
        player.reattach(&s_split, &dir);
        let st = player.state();
        assert!(
            st.playing,
            "playback should keep playing across first-split reattach"
        );
        assert_eq!(
            st.source,
            PlaybackSource::Stems,
            "first split while playing should switch to Stems"
        );

        wait_for(&sink, Duration::from_secs(2), |_| {
            player.state().position_sec > pos_before + 0.03
        });
        let events = sink.snapshot();
        let ticks: Vec<f64> = events
            .iter()
            .filter_map(|e| match e {
                AppEvent::PlaybackTick(t) => Some(t.position_sec),
                _ => None,
            })
            .collect();
        assert!(
            ticks.windows(2).all(|w| w[1] >= w[0]),
            "live reattach must not rewind playback position: {ticks:?}"
        );
        assert!(player.state().position_sec > pos_before);

        // Switching back to Original and muting a channel switches to Stems.
        player.set_source(PlaybackSource::Original).unwrap();
        assert_eq!(player.state().source, PlaybackSource::Original);
        player
            .set_channel(SourceId::Vocals, None, Some(true), None)
            .unwrap();
        assert_eq!(player.state().source, PlaybackSource::Stems);
        assert!(player.state().channels[0].muted);

        player.unload().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A mixer thread driven by hand, with no device thread: the test decides
    /// exactly how much of the queued audio the "device" has played.
    struct Rig {
        mixer: MixerThread,
        shared: Arc<Shared>,
        consumer: rtrb::Consumer<f32>,
        counters: Arc<DeviceCounters>,
        captured: Vec<f32>,
        _tx: Sender<MixerCmd>,
    }

    impl Rig {
        /// Loads `session` unsplit-or-split as given, opens an output at the
        /// working rate and starts playing.
        fn playing(session: &Session, dir: &Path) -> Rig {
            Rig::playing_at(RATE, session, dir)
        }

        /// The same on a device running at `sample_rate`.
        fn playing_at(sample_rate: u32, session: &Session, dir: &Path) -> Rig {
            let (tx, rx) = mpsc::channel();
            let shared = Arc::new(Shared {
                state: Mutex::new(PlayerState {
                    playback: PlaybackState {
                        session_id: Some(session.id.clone()),
                        playing: true,
                        ..empty_state(0.0)
                    },
                    auto_muted: Vec::new(),
                    absent: Vec::new(),
                    stops: 0,
                }),
                heard: AtomicU64::new(0),
                seek_epoch: AtomicU64::new(0),
                events: Arc::new(RecordingSink::default()),
                activity: Arc::new(ActivityFlag::default()),
            });
            let mut mixer = MixerThread::new(rx, shared.clone());
            let (producer, consumer) = rtrb::RingBuffer::<f32>::new(RING_FRAMES * 2);
            let counters = Arc::new(DeviceCounters::default());
            mixer.handle(MixerCmd::Load(
                Box::new(Player::open_audio(session, dir).unwrap()),
                Rig::init(session, 0),
                0,
            ));
            mixer.handle(MixerCmd::Output(OutputLink {
                producer,
                counters: counters.clone(),
                sample_rate,
            }));
            mixer.handle(MixerCmd::Play);
            Rig {
                mixer,
                shared,
                consumer,
                counters,
                captured: Vec::new(),
                _tx: tx,
            }
        }

        fn init(session: &Session, position: u64) -> MixerInit {
            MixerInit {
                channels: vec![ChannelParams::default(); session.stems.len()],
                master_db: 0.0,
                original: session.stems.is_empty(),
                loop_frames: None,
                position,
                playing: false,
            }
        }

        fn queued(&self) -> usize {
            self.consumer.slots() / 2
        }

        /// The device plays `frames` of what is queued.
        fn play_out(&mut self, frames: usize) {
            let mut buf = vec![0f32; frames * 2];
            crate::audio::output::fill_device_buffer(
                &mut buf,
                2,
                &mut self.consumer,
                &self.counters,
            );
            self.captured.extend_from_slice(&buf);
            self.mixer.follow_device();
        }

        /// What the player does on a first split: swap in the stems at the
        /// heard position, without detaching.
        fn reattach(&mut self, session: &Session, dir: &Path) {
            let heard = self.shared.heard.load(Ordering::Relaxed);
            self.mixer.handle(MixerCmd::Reattach(
                Box::new(Player::open_audio(session, dir).unwrap()),
                Rig::init(session, heard),
            ));
        }

        fn audible_frames(&self) -> usize {
            self.captured
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|f| f[0] != 0.0 || f[1] != 0.0)
                .count()
        }
    }

    fn unsplit_and_split() -> (PathBuf, Session, Session) {
        let (dir, split) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        let mut unsplit = split.clone();
        unsplit.stems.clear();
        (dir, unsplit, split)
    }

    #[test]
    fn live_reattach_keeps_the_render_position_not_the_heard_one() {
        let (dir, unsplit, split) = unsplit_and_split();
        let mut rig = Rig::playing(&unsplit, &dir);
        rig.mixer.render_ahead();
        rig.play_out(BLOCK);
        let rendered = rig.mixer.core.position();
        let heard = rig.shared.heard.load(Ordering::Relaxed);
        assert!(
            rendered > heard + BLOCK as u64 * 2,
            "audio is queued ahead of what was heard: {rendered} vs {heard}"
        );

        rig.reattach(&split, &dir);
        assert_eq!(
            rig.mixer.core.position(),
            rendered,
            "rewinding to the heard position would replay the queued audio"
        );
        assert!(rig.mixer.core.is_playing());
        assert!(!rig.mixer.core.is_original(), "stems take over");

        drop(rig);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reattach_after_rendering_to_the_end_does_not_replay_the_tail() {
        let (dir, unsplit, split) = unsplit_and_split();
        let frames = 22_050;
        let mut rig = Rig::playing(&unsplit, &dir);
        // Play until the mixer has rendered the whole track but the device
        // still has its tail queued.
        while !rig.mixer.core.has_ended() {
            rig.play_out(BLOCK);
            rig.mixer.render_ahead();
        }
        assert!(rig.queued() > BLOCK * 2, "tail queued: {}", rig.queued());
        assert!(lock(&rig.shared.state).playback.playing);
        assert!(rig.shared.heard.load(Ordering::Relaxed) < frames);

        rig.reattach(&split, &dir);
        assert_eq!(rig.mixer.core.position(), frames);
        assert!(rig.mixer.core.has_ended() && !rig.mixer.core.is_active());

        // The tail drains once, then playback reports the end as usual.
        for _ in 0..8 {
            rig.mixer.render_ahead();
            let queued = rig.queued();
            rig.play_out(queued.max(BLOCK));
        }
        assert!(!lock(&rig.shared.state).playback.playing);
        assert_eq!(rig.shared.heard.load(Ordering::Relaxed), frames);
        let audible = rig.audible_frames();
        assert!(
            audible.abs_diff(frames as usize) <= BLOCK,
            "the track plays exactly once: {audible} audible frames of {frames}"
        );

        // Playing again starts over from the top.
        rig.mixer.handle(MixerCmd::Play);
        assert_eq!(rig.mixer.core.position(), 0);

        drop(rig);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Largest change between neighbouring samples of the left channel.
    fn largest_step(captured: &[f32]) -> f32 {
        let mut largest = 0f32;
        let mut last: Option<f32> = None;
        for frame in captured.as_chunks::<2>().0 {
            if let Some(last) = last {
                largest = largest.max((frame[0] - last).abs());
            }
            last = Some(frame[0]);
        }
        largest
    }

    #[test]
    fn pausing_on_a_48_khz_device_neither_clicks_nor_leaves_audio_behind() {
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        let (silent_dir, silent) = fixture(&[]);
        wav::write_working(&silent_dir.join("mix.wav"), &[0.0; 22_050 * 2]).unwrap();
        // Pausing after different amounts of audio stops the resampler at
        // different points of its input block.
        for blocks_before_pause in 8..40 {
            let mut rig = Rig::playing_at(48_000, &s, &dir);
            for _ in 0..blocks_before_pause {
                rig.play_out(BLOCK);
                rig.mixer.render_ahead();
            }
            rig.mixer.handle(MixerCmd::Pause);
            while rig.mixer.is_busy() {
                rig.mixer.render_ahead();
                rig.play_out(BLOCK);
            }
            rig.play_out(BLOCK); // nothing left: the device plays silence
            // Fading 0.55 out over 10 ms takes steps of about 0.001.
            let click = largest_step(&rig.captured);
            assert!(click < 0.01, "{blocks_before_pause}: step {click}");

            // Another song, stopped in full flight: nothing of the first one
            // is heard once what was already queued has played.
            rig.mixer.handle(MixerCmd::Play);
            rig.mixer.render_ahead();
            rig.mixer.handle(MixerCmd::Load(
                Box::new(Player::open_audio(&silent, &silent_dir).unwrap()),
                Rig::init(&silent, 0),
                0,
            ));
            rig.play_out(rig.queued());
            rig.captured.clear();
            rig.mixer.handle(MixerCmd::Play);
            for _ in 0..8 {
                rig.mixer.render_ahead();
                rig.play_out(BLOCK);
            }
            assert_eq!(rig.audible_frames(), 0, "{blocks_before_pause}");
        }
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(silent_dir).unwrap();
    }

    #[test]
    fn a_song_plays_to_its_last_frame_on_a_48_khz_device() {
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        // From different starting points, so that the song ends at different
        // points of the resampler's input block.
        for start in (0..256).step_by(32) {
            let mut rig = Rig::playing_at(48_000, &s, &dir);
            rig.mixer.handle(MixerCmd::Seek(start, 0));
            while lock(&rig.shared.state).playback.playing {
                rig.mixer.render_ahead();
                rig.play_out(BLOCK);
            }
            let expected = (22_050 - start as usize) * 48_000 / 44_100;
            // The filter rings for a few more samples after the end.
            let extra = rig.audible_frames() as i64 - expected as i64;
            assert!((0..100).contains(&extra), "from {start}: {extra}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn render_ahead_follows_the_size_of_the_device_callback() {
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        for period in [128, 480, 2_048, 4_096] {
            let mut rig = Rig::playing(&s, &dir);
            // Streams start running before there is anything to play.
            rig.play_out(period);
            rig.captured.clear();
            rig.mixer.render_ahead();
            assert!(rig.queued() < RING_FRAMES);
            for _ in 0..(20_000 / period) {
                rig.play_out(period);
                rig.mixer.render_ahead();
            }
            let played = rig.captured.len() / 2;
            assert_eq!(rig.audible_frames(), played, "a gap at {period} frames");
        }
        // Small callbacks keep the short delay that makes the mixer feel direct.
        let mut rig = Rig::playing(&s, &dir);
        rig.play_out(128);
        rig.mixer.render_ahead();
        assert!(rig.queued() <= RATE as usize * AHEAD_MS / 1000 + BLOCK);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_loop_set_behind_queued_audio_leaves_player_and_mixer_agreeing() {
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        let mut rig = Rig::playing(&s, &dir);
        for _ in 0..8 {
            rig.mixer.render_ahead();
            rig.play_out(BLOCK);
        }
        rig.mixer.handle(MixerCmd::Pause);
        rig.mixer.render_ahead();
        while rig.mixer.core.is_active() {
            rig.play_out(BLOCK);
            rig.mixer.render_ahead();
        }
        // A loop end between what is heard and what is already rendered: only
        // the mixer sees that the head is past it.
        let heard = rig.shared.heard.load(Ordering::Relaxed);
        let rendered = rig.mixer.core.position();
        let end = heard + (rendered - heard) / 2;
        rig.mixer.handle(MixerCmd::Loop(Some((0, end))));
        assert!(rig.mixer.core.position() < end);
        while rig.mixer.is_busy() {
            rig.mixer.render_ahead();
            rig.play_out(BLOCK);
        }
        assert_eq!(
            rig.shared.heard.load(Ordering::Relaxed),
            rig.mixer.core.position()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn restarting_a_song_that_just_ended_is_not_undone_by_its_old_end() {
        let (dir, s) = fixture(&[StemId::Vocals]);
        let mut rig = Rig::playing(&s, &dir);
        while !rig.mixer.core.has_ended() {
            rig.mixer.render_ahead();
            rig.play_out(BLOCK);
        }
        assert!(rig.queued() > 0);
        // Pause and play while the end is still queued for the device.
        rig.mixer.handle(MixerCmd::Pause);
        rig.mixer.handle(MixerCmd::Play);
        for _ in 0..16 {
            rig.mixer.render_ahead();
            rig.play_out(BLOCK);
        }
        assert!(lock(&rig.shared.state).playback.playing);
        assert!(rig.mixer.core.is_playing());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Waits up to three seconds for the play head to satisfy `reached`.
    fn wait_for_position(player: &Player, reached: impl Fn(f64) -> bool) -> f64 {
        let t0 = Instant::now();
        loop {
            let position = player.state().position_sec;
            if reached(position) || t0.elapsed() > Duration::from_secs(3) {
                return position;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn moving_a_loop_behind_the_head_moves_the_head_but_seeking_past_it_does_not() {
        let player = Player::new(Arc::new(RecordingSink::default()), fake_factory(0.25));
        let (dir, s) = fixture(&[StemId::Vocals]);
        let range = Some(LoopRange {
            start_sec: 0.05,
            end_sec: 0.15,
        });
        player.load(&s, &dir).unwrap();

        // Paused: the head moves to the loop start.
        player.seek(0.3).unwrap();
        player.set_loop(range).unwrap();
        assert!((player.state().position_sec - 0.05).abs() < 1e-3);

        // Seeking past the loop and playing runs on from there, also when a
        // re-split swaps the files in the meantime.
        player.play().unwrap();
        player.seek(0.2).unwrap();
        let position = wait_for_position(&player, |p| p > 0.22);
        assert!(position > 0.22, "{position}");
        player.detach(&s.id).unwrap();
        player.reattach(&s, &dir);
        player.play().unwrap();
        let position = wait_for_position(&player, |p| p > 0.25);
        assert!(position > 0.25, "{position}");

        // Setting the loop while playing brings the head back at once, and
        // audio queued before that does not move it out again.
        player.set_loop(range).unwrap();
        let mut position = player.state().position_sec;
        for _ in 0..40 {
            assert!((0.05..0.16).contains(&position), "{position}");
            thread::sleep(Duration::from_millis(5));
            position = player.state().position_sec;
        }
        player.unload().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn play_while_detached_starts_once_the_files_are_back() {
        let player = Player::new(Arc::new(RecordingSink::default()), fake_factory(0.25));
        let (dir, s) = fixture(&[StemId::Vocals, StemId::Instrumental]);
        player.load(&s, &dir).unwrap();
        player.seek(0.1).unwrap();
        assert!(player.detach(&s.id).unwrap());
        player.play().unwrap();
        player.reattach(&s, &dir);
        assert!(player.state().playing);
        let position = wait_for_position(&player, |p| p > 0.15);
        assert!(position > 0.15, "{position}");

        // Paused again before the files are back: stays silent.
        player.detach(&s.id).unwrap();
        player.play().unwrap();
        player.pause();
        player.reattach(&s, &dir);
        let before = player.state();
        assert!(!before.playing);
        thread::sleep(Duration::from_millis(100));
        assert_eq!(player.state().position_sec, before.position_sec);
        player.unload().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A device that takes a while to open.
    struct SlowToOpen(FakeBackend);

    impl AudioBackend for SlowToOpen {
        fn open(&mut self, feed: Feed) -> Result<OpenStream, String> {
            thread::sleep(Duration::from_millis(400));
            self.0.open(feed)
        }
        fn default_device_id(&mut self) -> Option<String> {
            self.0.default_device_id()
        }
    }

    #[test]
    fn pause_load_and_unload_overrule_a_play_waiting_for_the_device() {
        let (dir, s) = fixture(&[StemId::Vocals]);
        let factory: BackendFactory = Arc::new(|| {
            Box::new(SlowToOpen(FakeBackend {
                sample_rate: 48_000,
                speed: 0.25,
                captured: Arc::new(Mutex::new(Vec::new())),
            })) as Box<dyn AudioBackend>
        });
        type Action = fn(&Player, &Session, &Path);
        let actions: [(&str, bool, Action); 4] = [
            ("pause", false, |player, _, _| player.pause()),
            ("load", false, |player, s, dir| {
                player.load(s, dir).unwrap();
            }),
            ("unload", false, |player, _, _| player.unload().unwrap()),
            ("pause, then play", true, |player, _, _| {
                player.pause();
                player.play().unwrap();
            }),
        ];
        for (name, plays, action) in actions {
            let player = Player::new(Arc::new(RecordingSink::default()), factory.clone());
            player.load(&s, &dir).unwrap();
            thread::scope(|scope| {
                let pending = scope.spawn(|| player.play());
                thread::sleep(Duration::from_millis(100));
                action(&player, &s, &dir);
                pending.join().unwrap().unwrap();
            });
            assert_eq!(player.state().playing, plays, "after {name}");
            player.unload().unwrap();
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn absent_stems_are_muted_until_a_resplit_finds_them() {
        let sink = Arc::new(RecordingSink::default());
        let player = Player::new(sink, fake_factory(1.0));
        let (dir, mut s) = fixture(&[StemId::Vocals, StemId::Guitar, StemId::Piano, StemId::Other]);
        s.stems[1].present = false; // guitar initially absent
        s.stems[2].present = true; // piano initially present

        player.load(&s, &dir).unwrap();
        let ch = &player.state().channels;
        assert!(!ch[0].muted);
        assert!(ch[1].muted, "absent stem should be auto-muted on load");
        assert!(!ch[2].muted);
        assert!(!ch[3].muted);

        // User mutes vocals, manually mutes piano, and explicitly unmutes+solos absent guitar.
        player
            .set_channel(SourceId::Vocals, None, Some(true), None)
            .unwrap();
        player
            .set_channel(SourceId::Piano, None, Some(true), None)
            .unwrap();
        player
            .set_channel(SourceId::Guitar, None, Some(false), Some(true))
            .unwrap();

        // Re-split 1: guitar is still absent; piano becomes absent too.
        s.stems[2].present = false;
        player.detach(&s.id).unwrap();
        player.reattach(&s, &dir);
        let ch = &player.state().channels;
        assert!(ch[0].muted, "manual mute on present stem is kept");
        assert!(
            !ch[1].muted && ch[1].solo,
            "explicit unmute/solo on absent stem is preserved"
        );
        assert!(ch[2].muted, "newly absent piano stays muted");

        // Re-split 2: guitar becomes present (explicit override kept -> unmuted);
        // piano becomes present again -> manually-set mute BEFORE it became absent must survive!
        s.stems[1].present = true;
        s.stems[2].present = true;
        player.detach(&s.id).unwrap();
        player.reattach(&s, &dir);
        let ch = &player.state().channels;
        assert!(ch[0].muted, "manual vocal mute stays");
        assert!(!ch[1].muted, "newly present guitar stays unmuted");
        assert!(
            ch[2].muted,
            "manual mute across present -> absent -> present sequence must survive"
        );

        // Also check auto-muted stem (never touched by user) unmutes when found present.
        s.stems[2].present = false;
        player.load(&s, &dir).unwrap();
        assert!(
            player.state().channels[2].muted,
            "absent stem auto-muted on load"
        );
        s.stems[2].present = true;
        player.detach(&s.id).unwrap();
        player.reattach(&s, &dir);
        assert!(
            !player.state().channels[2].muted,
            "auto-muted absent stem unmutes once a re-split finds it present"
        );

        player.unload().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }
}
