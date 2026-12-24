import { afterEach, describe, expect, it } from "vitest";
import type { Session, SplitOptions } from "../src/ipc/contract";
import { openSongById, requestCancelSplit, requestStartSplit, goHome } from "../src/stores/index";
import { markUserTriggeredDownloads } from "../src/stores/modelsStore";
import {
  closeSplitChoices,
  isChoosingSplit,
  openSplitChoices,
  sessionStore,
} from "../src/stores/sessionStore";
import { resetSplitTracking, trackSplit } from "../src/stores/splitOutcome";
import { uiStore } from "../src/stores/uiStore";
import { COPY } from "../src/utils/errors";
import { overrideCommand, startApp, waitFor, type TestApp } from "./helpers";

const BAND_FAST: SplitOptions = { mode: "band", quality: "fast" };

function status(): string | undefined {
  return sessionStore.getState().current?.status;
}

describe("how a split ended", () => {
  const QUEUED_AT = "2026-11-19T19:00:00.000Z";
  const EARLIER = "2026-11-18T10:00:00.000Z";
  const LATER = "2026-11-19T19:02:00.000Z";

  function song(over: Omit<Partial<Session>, "split"> & { finishedAt?: string }): Session {
    const { finishedAt, ...rest } = over;
    const split = finishedAt ? { mode: "band", quality: "fast", finishedAt, elapsedSec: 1 } : null;
    return { id: "song", error: null, stems: [], split, ...rest } as unknown as Session;
  }

  function outcomeOf(end: Session) {
    resetSplitTracking();
    expect(trackSplit(song({ status: "queued", finishedAt: QUEUED_AT }))).toBeNull();
    expect(trackSplit(song({ status: "splitting", finishedAt: QUEUED_AT }))).toBeNull();
    return trackSplit(end);
  }

  it("tells new stems from earlier ones that were put back", () => {
    expect(outcomeOf(song({ status: "ready", finishedAt: LATER }))).toBe("finished");
    expect(outcomeOf(song({ status: "ready", finishedAt: EARLIER }))).toBe("cancelled");
    expect(outcomeOf(song({ status: "ready", finishedAt: EARLIER, error: "No memory" }))).toBe(
      "failed",
    );
    expect(outcomeOf(song({ status: "imported" }))).toBe("cancelled");
    expect(outcomeOf(song({ status: "failed", error: "No memory" }))).toBe("failed");
  });

  it("reports it once, and never for a song that wasn't being split", () => {
    outcomeOf(song({ status: "ready", finishedAt: LATER }));
    expect(trackSplit(song({ status: "ready", finishedAt: LATER }))).toBeNull();
    resetSplitTracking();
    expect(trackSplit(song({ status: "ready", finishedAt: EARLIER, error: "x" }))).toBeNull();
  });
});

describe("splitting again", () => {
  let app: TestApp;

  afterEach(() => app.stop());

  async function openFinishedSong(options = {}): Promise<Session> {
    app = await startApp(options);
    await openSongById("golden-hour");
    return sessionStore.getState().current!;
  }

  it("starts from the last choices, loads the estimate and goes back untouched", async () => {
    const before = await openFinishedSong();
    openSplitChoices();
    const state = sessionStore.getState();
    expect(state.choosingSplit).toBe(true);
    expect(isChoosingSplit(state)).toBe(true);
    expect(state.splitOptions).toEqual({
      mode: before.split!.mode,
      quality: before.split!.quality,
    });
    await waitFor(() => sessionStore.getState().estimate !== null, "the estimate");
    expect(sessionStore.getState().peaks.mix).toBeDefined();

    closeSplitChoices();
    expect(sessionStore.getState().choosingSplit).toBe(false);
    expect(sessionStore.getState().current).toEqual(before);
  });

  it("only opens for a song that has stems", async () => {
    app = await startApp();
    await openSongById("velvet-static");
    openSplitChoices();
    expect(sessionStore.getState().choosingSplit).toBe(false);
  });

  it("reveals the new stems and draws new waveforms", async () => {
    await openFinishedSong();
    const oldVocals = sessionStore.getState().peaks.vocals;
    expect(oldVocals).toBeDefined();

    openSplitChoices();
    await requestStartSplit("golden-hour", BAND_FAST);
    expect(status()).toBe("splitting");
    expect(sessionStore.getState().choosingSplit).toBe(false);

    await waitFor(() => status() === "ready", "the split");
    expect(sessionStore.getState().revealing).toBe(true);
    await waitFor(() => sessionStore.getState().peaks.vocals !== undefined, "new peaks");
    expect(sessionStore.getState().peaks.vocals).not.toBe(oldVocals);
    expect(sessionStore.getState().peaks.guitar).toBeUndefined();
    expect(sessionStore.getState().peaks.mix).toBeDefined();
  });

  it("returns to the stems without a reveal when cancelled", async () => {
    const before = await openFinishedSong();
    const { revealToken } = sessionStore.getState();
    openSplitChoices();
    await requestStartSplit("golden-hour", BAND_FAST);
    await requestCancelSplit();
    // The engine takes a moment to stop, and the screen says so until it has.
    expect(status()).toBe("splitting");
    expect(sessionStore.getState().cancellingSplit).toBe(true);
    expect(app.notices).toEqual([]);

    await waitFor(() => status() === "ready", "the cancel");
    const state = sessionStore.getState();
    expect(state.current?.split).toEqual(before.split);
    expect(state.current?.stems).toEqual(before.stems);
    expect(state.cancellingSplit).toBe(false);
    expect(state.revealing).toBe(false);
    expect(state.revealToken).toBe(revealToken);
    expect(app.notices).toEqual([COPY.splitCancelled]);
  });

  it("keeps the earlier stems and says so when the new split fails", async () => {
    const before = await openFinishedSong({ failModelDownloads: true });
    openSplitChoices();
    await requestStartSplit("golden-hour", { mode: "band", quality: "best" });
    await waitFor(() => status() === "ready", "the failure");

    const state = sessionStore.getState();
    expect(state.current?.stems).toEqual(before.stems);
    expect(state.revealing).toBe(false);
    const { notice } = uiStore.getState();
    expect(notice?.tone).toBe("error");
    expect(notice?.text).toContain("the earlier stems were kept");

    // It is said again when the song is opened later on.
    await goHome();
    uiStore.reset();
    await openSongById("golden-hour");
    expect(uiStore.getState().notice?.text).toContain("the earlier stems were kept");
  });

  it("lets Cancel be pressed again when the command itself fails", async () => {
    await openFinishedSong();
    await requestStartSplit("golden-hour", BAND_FAST);
    overrideCommand(app.backend, "cancel_split", () =>
      Promise.reject({ code: "internal", message: "Not now" }),
    );
    await requestCancelSplit();
    expect(sessionStore.getState().cancellingSplit).toBe(false);
    expect(app.notices).toEqual(["Not now."]);
  });
});

describe("splits in the background", () => {
  let app: TestApp;

  afterEach(() => app.stop());

  it("announces a song that finished while the user was elsewhere", async () => {
    app = await startApp();
    await openSongById("velvet-static");
    await requestStartSplit("velvet-static", BAND_FAST);
    await goHome();
    await waitFor(() => app.notices.length > 0, "the notice");
    const { notice } = uiStore.getState();
    expect(notice?.text).toBe("Velvet Static is split.");
    expect(notice?.actionLabel).toBe("Open");
    notice?.onAction?.();
    await waitFor(() => status() === "ready", "the song");
    expect(sessionStore.getState().revealing).toBe(false);
  });

  it("does not report the downloads of a split as failed ones of their own", async () => {
    app = await startApp({ failModelDownloads: true });
    await openSongById("velvet-static");
    markUserTriggeredDownloads([]);
    await requestStartSplit("velvet-static", { mode: "band", quality: "best" });
    await waitFor(() => status() === "failed", "the failure");
    expect(app.notices).toEqual([COPY.modelDownloadFailed]);
  });

  it("clears the loading state when a song can't be opened", async () => {
    app = await startApp();
    overrideCommand(app.backend, "get_session", () =>
      Promise.reject({ code: "not_found", message: "That song is no longer in the library." }),
    );
    await openSongById("golden-hour");
    expect(sessionStore.getState().loading).toBe(false);
    expect(app.notices).toEqual(["That song is no longer in the library."]);
  });
});
