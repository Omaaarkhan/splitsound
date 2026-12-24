import type { Session, SessionStatus } from "../ipc/contract";

/** How a split ended. A song can be `ready` after any of the three if it had stems before. */
export type SplitOutcome = "finished" | "failed" | "cancelled";

/** Songs being split, with the time each split was queued ("" when it isn't known). */
const runningSplits = new Map<string, string>();

export function resetSplitTracking(): void {
  runningSplits.clear();
}

export function isSplitRunning(status: SessionStatus): boolean {
  return status === "queued" || status === "splitting";
}

/**
 * Notes that a song was already being split when it was first seen, for splits whose
 * start this window was not told about.
 */
export function noteRunningSplit(sessionId: string, queuedAt = ""): void {
  if (!runningSplits.has(sessionId)) {
    runningSplits.set(sessionId, queuedAt);
  }
}

/** Follows a song through its split. Returns how the split ended, once, when it does. */
export function trackSplit(session: Session): SplitOutcome | null {
  if (isSplitRunning(session.status)) {
    // The first update after queueing carries the time the split was queued.
    noteRunningSplit(session.id, session.split?.finishedAt);
    return null;
  }

  const queuedAt = runningSplits.get(session.id);
  if (queuedAt === undefined) return null;
  runningSplits.delete(session.id);

  if (session.status === "failed") return "failed";
  if (session.status === "imported") return "cancelled";
  if (session.error !== null) return "failed";

  // Ready: with new stems, or with the earlier ones put back after a cancel. The
  // summary that was put back is older than the split that was cancelled.
  const finishedAt = Date.parse(session.split?.finishedAt ?? "");
  const wasPutBack = finishedAt < Date.parse(queuedAt);
  return wasPutBack ? "cancelled" : "finished";
}
