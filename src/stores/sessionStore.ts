import type {
  Peaks,
  Quality,
  Session,
  SourceId,
  SplitEstimate,
  SplitMode,
  SplitOptions,
  SplitProgress,
} from "../ipc/contract";
import { invoke } from "../ipc/client";
import { decodeSessionPeaksBinary, type DecodedPeaks } from "../utils/waveform";
import { createStore } from "./createStore";
import { libraryStore } from "./libraryStore";
import { isSplitRunning, trackSplit, type SplitOutcome } from "./splitOutcome";

export const DEFAULT_PEAK_BUCKETS = 960;
const MAX_PEAKS_CACHE_ENTRIES = 12;

export interface SessionState {
  current: Session | null;
  peaks: Partial<Record<SourceId, Peaks | DecodedPeaks>>;
  splitOptions: SplitOptions;
  modeTouchedByUser: boolean;
  estimate: SplitEstimate | null;
  splitProgress: SplitProgress | null;
  /** A finished song is showing the split choices again instead of its stems. */
  choosingSplit: boolean;
  /** The running split was asked to stop and has not stopped yet. */
  cancellingSplit: boolean;
  /** Non-null briefly right after a split transitions splitting -> ready to drive the reveal animation. */
  revealToken: number;
  revealing: boolean;
  loading: boolean;
}

const initialSessionState = (): SessionState => ({
  current: null,
  peaks: {},
  splitOptions: { mode: "all", quality: "fast" },
  modeTouchedByUser: false,
  estimate: null,
  splitProgress: null,
  choosingSplit: false,
  cancellingSplit: false,
  revealToken: 0,
  revealing: false,
  loading: false,
});

export const sessionStore = createStore<SessionState>(initialSessionState);

interface CachedSessionPeaks {
  version: string;
  peaks: Partial<Record<SourceId, DecodedPeaks>>;
}

const peaksCache = new Map<string, CachedSessionPeaks>();
const pendingMixRequests = new Map<string, Promise<void>>();

let revealTimer: ReturnType<typeof setTimeout> | null = null;
let openRequestSeq = 0;
let estimateRequestSeq = 0;

/** Changes whenever the user opens or leaves a song, so slow work can tell it was left behind. */
export function navigationToken(): number {
  return openRequestSeq;
}

function clearRevealTimer(): void {
  if (revealTimer !== null) {
    clearTimeout(revealTimer);
    revealTimer = null;
  }
}

function sessionCacheVersion(session: Session): string {
  const present = session.stems
    .filter((s) => s.present)
    .map((s) => s.id)
    .join(",");
  return `${session.status}:${session.split?.finishedAt ?? ""}:${present}`;
}

function initialSourcesForSession(session: Session): SourceId[] {
  return session.status === "ready"
    ? session.stems.filter((s) => s.present).map((s) => s.id)
    : ["mix"];
}

function getCacheEntry(session: Session): CachedSessionPeaks {
  const version = sessionCacheVersion(session);
  const existing = peaksCache.get(session.id);
  if (!existing) {
    return { version, peaks: {} };
  }
  peaksCache.delete(session.id);
  if (existing.version === version) {
    peaksCache.set(session.id, existing);
    return existing;
  }
  // Keep mix peaks across status/resplit transitions while invalidating stale stems.
  const preserved: CachedSessionPeaks = {
    version,
    peaks: existing.peaks.mix ? { mix: existing.peaks.mix } : {},
  };
  peaksCache.set(session.id, preserved);
  return preserved;
}

function putCachePeaks(
  sessionId: string,
  version: string,
  added: Partial<Record<SourceId, DecodedPeaks>>,
): Partial<Record<SourceId, DecodedPeaks>> {
  const existing = peaksCache.get(sessionId);
  peaksCache.delete(sessionId);
  let basePeaks: CachedSessionPeaks["peaks"] = {};
  if (existing?.version === version) {
    basePeaks = existing.peaks;
  } else if (existing?.peaks.mix) {
    basePeaks = { mix: existing.peaks.mix };
  }
  const merged = { ...basePeaks, ...added };
  peaksCache.set(sessionId, { version, peaks: merged });
  while (peaksCache.size > MAX_PEAKS_CACHE_ENTRIES) {
    const oldest = peaksCache.keys().next().value;
    if (oldest === undefined) break;
    peaksCache.delete(oldest);
  }
  return merged;
}

/** The song as the interface knows it now, if `session` is still the open one. */
function currentVersionOf(session: Session): Session | null {
  const { current } = sessionStore.getState();
  return current?.id === session.id ? current : null;
}

async function fetchPeaksForSession(session: Session): Promise<void> {
  const sources = initialSourcesForSession(session);
  if (sources.length === 0) return;

  const entry = getCacheEntry(session);
  const missing = sources.filter((source) => !(source in entry.peaks));
  if (missing.length === 0) {
    sessionStore.setState((prev) =>
      prev.current?.id === session.id
        ? { ...prev, peaks: { ...prev.peaks, ...entry.peaks } }
        : prev,
    );
    return;
  }

  let decoded: Partial<Record<SourceId, DecodedPeaks>>;
  try {
    const buffer = await invoke("get_session_peaks", {
      sessionId: session.id,
      sources: missing,
      buckets: DEFAULT_PEAK_BUCKETS,
    });
    decoded = decodeSessionPeaksBinary(buffer);
  } catch {
    return;
  }

  // A new split may have replaced the stems in the meantime. The mix never changes.
  const current = currentVersionOf(session);
  if (current && sessionCacheVersion(current) !== entry.version) {
    if (!decoded.mix) return;
    decoded = { mix: decoded.mix };
  }

  const version = current ? sessionCacheVersion(current) : entry.version;
  const merged = putCachePeaks(session.id, version, decoded);
  sessionStore.setState((prev) =>
    prev.current?.id === session.id ? { ...prev, peaks: { ...prev.peaks, ...merged } } : prev,
  );
}

export async function ensureMixPeaks(sessionId?: string): Promise<void> {
  const current = sessionStore.getState().current;
  const target = sessionId && current?.id === sessionId ? current : !sessionId ? current : null;
  if (!target) return;

  const currentPeaks = sessionStore.getState().peaks;
  if (currentPeaks.mix) return;

  const entry = getCacheEntry(target);
  if (entry.peaks.mix) {
    const mix = entry.peaks.mix;
    sessionStore.setState((prev) =>
      prev.current?.id === target.id ? { ...prev, peaks: { ...prev.peaks, mix } } : prev,
    );
    return;
  }

  const existingReq = pendingMixRequests.get(target.id);
  if (existingReq) return existingReq;

  const req = (async () => {
    try {
      const buffer = await invoke("get_session_peaks", {
        sessionId: target.id,
        sources: ["mix"],
        buckets: DEFAULT_PEAK_BUCKETS,
      });
      const decoded = decodeSessionPeaksBinary(buffer);
      if (!decoded.mix) return;
      const version = sessionCacheVersion(currentVersionOf(target) ?? target);
      putCachePeaks(target.id, version, { mix: decoded.mix });
      sessionStore.setState((prev) =>
        prev.current?.id === target.id
          ? { ...prev, peaks: { ...prev.peaks, mix: decoded.mix } }
          : prev,
      );
    } catch {
      // keep silent when waveform peaks cannot be loaded
    } finally {
      pendingMixRequests.delete(target.id);
    }
  })();
  pendingMixRequests.set(target.id, req);
  return req;
}

export async function refreshSplitEstimate(
  sessionId?: string,
  options?: SplitOptions,
): Promise<SplitEstimate | null> {
  const st = sessionStore.getState();
  const id = sessionId ?? st.current?.id;
  if (!id) return null;
  const opts = options ?? st.splitOptions;
  const seq = ++estimateRequestSeq;
  try {
    const estimate = await invoke("estimate_split", { sessionId: id, options: opts });
    if (seq === estimateRequestSeq && sessionStore.getState().current?.id === id) {
      sessionStore.setState((prev) => ({ ...prev, estimate }));
    }
    return estimate;
  } catch {
    return null;
  }
}

export async function openSession(
  sessionId: string,
  defaultQuality: Quality = "fast",
): Promise<Session> {
  const seq = ++openRequestSeq;
  clearRevealTimer();
  sessionStore.setState((prev) => ({ ...prev, loading: true, revealing: false }));
  let session: Session;
  try {
    session = await invoke("get_session", { sessionId });
  } catch (err) {
    if (seq === openRequestSeq) {
      sessionStore.setState((prev) => ({ ...prev, loading: false }));
    }
    throw err;
  }
  if (isSplitRunning(session.status)) {
    trackSplit(session);
  }
  if (seq !== openRequestSeq) {
    return session;
  }

  const existingProgress = libraryStore.getState().progressById[session.id] ?? null;
  const initialOptions: SplitOptions = {
    mode: session.split?.mode ?? session.suggestedMode,
    quality: session.split?.quality ?? defaultQuality,
  };

  const cachedPeaks = getCacheEntry(session).peaks;

  sessionStore.setState({
    current: session,
    peaks: cachedPeaks,
    splitOptions: initialOptions,
    modeTouchedByUser: false,
    estimate: null,
    splitProgress: isSplitRunning(session.status) ? existingProgress : null,
    choosingSplit: false,
    cancellingSplit: false,
    revealToken: 0,
    revealing: false,
    loading: false,
  });

  const tasks: Promise<unknown>[] = [fetchPeaksForSession(session)];
  if (session.status === "imported" || session.status === "failed") {
    tasks.push(refreshSplitEstimate(session.id, initialOptions));
  }
  await Promise.all(tasks);
  return session;
}

export function closeSession(): void {
  const { current, loading } = sessionStore.getState();
  if (!current && !loading) return;
  openRequestSeq++;
  clearRevealTimer();
  sessionStore.setState(initialSessionState());
}

/** Shows the split choices for the open, finished song, starting from the ones it was split with. */
export function openSplitChoices(): void {
  const { current } = sessionStore.getState();
  if (current?.status !== "ready") return;
  const splitOptions: SplitOptions = {
    mode: current.split?.mode ?? current.suggestedMode,
    quality: current.split?.quality ?? sessionStore.getState().splitOptions.quality,
  };
  sessionStore.setState((prev) => ({
    ...prev,
    choosingSplit: true,
    splitOptions,
    estimate: null,
  }));
  void ensureMixPeaks(current.id);
  void refreshSplitEstimate(current.id, splitOptions);
}

export function closeSplitChoices(): void {
  sessionStore.setState((prev) => ({ ...prev, choosingSplit: false }));
}

/** Whether the split choices are on screen, so their time estimate has to be kept up to date. */
export function isChoosingSplit(state: SessionState): boolean {
  const status = state.current?.status;
  return status === "imported" || status === "failed" || state.choosingSplit;
}

export function setCancellingSplit(sessionId: string, cancellingSplit: boolean): void {
  sessionStore.setState((prev) =>
    prev.current?.id === sessionId ? { ...prev, cancellingSplit } : prev,
  );
}

export function setSplitMode(mode: SplitMode): void {
  const prev = sessionStore.getState();
  const nextOptions: SplitOptions = { ...prev.splitOptions, mode };
  sessionStore.setState({
    ...prev,
    splitOptions: nextOptions,
    modeTouchedByUser: true,
  });
  void refreshSplitEstimate(prev.current?.id, nextOptions);
}

export function setSplitQuality(quality: Quality): void {
  const prev = sessionStore.getState();
  const nextOptions: SplitOptions = { ...prev.splitOptions, quality };
  sessionStore.setState({
    ...prev,
    splitOptions: nextOptions,
  });
  void refreshSplitEstimate(prev.current?.id, nextOptions);
}

/** Takes in a change to the open song. `outcome` says how its split ended, if it just did. */
export function applySessionUpdated(updated: Session, outcome: SplitOutcome | null = null): void {
  const prev = sessionStore.getState();
  if (!prev.current || prev.current.id !== updated.id) return;

  const running = isSplitRunning(updated.status);
  const becameReady = isSplitRunning(prev.current.status) && updated.status === "ready";
  const nextMode =
    !prev.modeTouchedByUser && updated.status === "imported"
      ? updated.suggestedMode
      : prev.splitOptions.mode;
  const nextOptions: SplitOptions = { ...prev.splitOptions, mode: nextMode };

  // Only new stems are worth the reveal. A cancelled or failed split brings back the old ones.
  const reveal = outcome === "finished";
  if (reveal) {
    clearRevealTimer();
    revealTimer = setTimeout(() => {
      revealTimer = null;
      sessionStore.setState((s) => (s.revealing ? { ...s, revealing: false } : s));
    }, 900);
  }

  // New stems need new waveforms, even where a stem of the same name was drawn before.
  let peaks = prev.peaks;
  if (reveal) {
    peaks = prev.peaks.mix ? { mix: prev.peaks.mix } : {};
  }

  sessionStore.setState({
    ...prev,
    current: updated,
    peaks,
    splitOptions: nextOptions,
    splitProgress: running ? prev.splitProgress : null,
    choosingSplit: prev.choosingSplit && !running,
    cancellingSplit: prev.cancellingSplit && running,
    revealToken: reveal ? prev.revealToken + 1 : prev.revealToken,
    revealing: reveal ? true : prev.revealing,
  });

  if (running) {
    void ensureMixPeaks(updated.id);
  } else if (becameReady) {
    void fetchPeaksForSession(updated);
  } else if (updated.status === "imported" || updated.status === "failed") {
    void refreshSplitEstimate(updated.id, nextOptions);
  }
}

export function applySessionSplitProgress(progress: SplitProgress): void {
  const prev = sessionStore.getState();
  if (!prev.current || prev.current.id !== progress.sessionId) return;
  sessionStore.setState({
    ...prev,
    splitProgress: progress,
  });
}
