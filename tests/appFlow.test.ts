import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  bootstrapApp,
  goHome,
  importAudioPaths,
  openSongById,
  showUpdateAvailableNotice,
  startInstallUpdate,
} from "../src/stores/index";
import { libraryStore } from "../src/stores/libraryStore";
import { modelsStore } from "../src/stores/modelsStore";
import {
  applyPlaybackTick,
  clearLoopRegion,
  getInterpolatedPositionSec,
  loadPlaybackSession,
  playbackStore,
  setLoopRegion,
  toggleLoop,
  unloadPlaybackSession,
} from "../src/stores/playbackStore";
import { sessionStore } from "../src/stores/sessionStore";
import {
  dismissNotice,
  openPanel,
  reportErrors,
  showNotice,
  uiStore,
  type ImportProgress,
} from "../src/stores/uiStore";
import { overrideCommand, startApp, wait, waitFor, type TestApp } from "./helpers";

let app: TestApp;

beforeEach(async () => {
  app = await startApp();
});

afterEach(() => app.stop());

function openTitle(): string | undefined {
  return sessionStore.getState().current?.track.title;
}

describe("notices", () => {
  it("reports a command nothing waits for when it fails", async () => {
    reportErrors(Promise.reject({ code: "internal", message: "The model is in use" }));
    await wait(0);
    expect(uiStore.getState().notice).toMatchObject({
      tone: "error",
      text: "The model is in use.",
    });
  });

  it("brings the update offer back after another notice", () => {
    showUpdateAvailableNotice({ version: "26.48.0", notes: "" });
    showNotice("Split cancelled.");
    expect(uiStore.getState().notice?.text).toBe("Split cancelled.");
    dismissNotice();
    expect(uiStore.getState().notice?.text).toBe("SplitSound 26.48.0 is available.");
    // "Later" answers the offer for good.
    dismissNotice();
    expect(uiStore.getState().notice).toBeNull();
    showNotice("Something else");
    dismissNotice();
    expect(uiStore.getState().notice).toBeNull();
  });

  it("brings the update offer back when another notice times out", async () => {
    showUpdateAvailableNotice({ version: "26.48.0", notes: "" });
    showNotice("Exported 1 file", { autoDismissMs: 5 });
    await wait(20);
    expect(uiStore.getState().notice?.text).toBe("SplitSound 26.48.0 is available.");
  });
});

describe("updating", () => {
  it("asks first only while a song is being split or waits for it", async () => {
    const installs: string[] = [];
    overrideCommand(app.backend, "install_update", async () => {
      installs.push("install");
      return null;
    });
    await startInstallUpdate();
    expect(uiStore.getState().panel.type).toBe("confirm-update");
    expect(installs).toEqual([]);

    uiStore.reset();
    libraryStore.setState((prev) => ({
      ...prev,
      sessions: prev.sessions.filter((s) => s.status === "ready"),
    }));
    await startInstallUpdate();
    expect(uiStore.getState().panel.type).toBe("none");
    expect(installs).toEqual(["install"]);
  });

  it("tells the backend that the user agreed to stop the work", async () => {
    const answers: boolean[] = [];
    overrideCommand(app.backend, "install_update", async ({ stopWork }) => {
      answers.push(stopWork);
      return null;
    });
    await startInstallUpdate(true);
    expect(answers).toEqual([true]);
  });

  it("asks after all when the backend knows of work this window doesn't", async () => {
    showUpdateAvailableNotice({ version: "26.48.0", notes: "" });
    libraryStore.setState((prev) => ({ ...prev, sessions: [] }));
    overrideCommand(app.backend, "install_update", () =>
      Promise.reject({ code: "busy", message: "A split or an export is still running." }),
    );
    await startInstallUpdate();
    expect(uiStore.getState().panel.type).toBe("confirm-update");
    expect(uiStore.getState().notice?.text).toBe("SplitSound 26.48.0 is available.");
  });

  it("keeps the offer when the connection was the problem", async () => {
    showUpdateAvailableNotice({ version: "26.48.0", notes: "" });
    overrideCommand(app.backend, "install_update", () =>
      Promise.reject({ code: "offline", message: "Couldn't reach the update server." }),
    );
    await startInstallUpdate(true);
    expect(uiStore.getState().notice?.text).toMatch(/^Couldn't reach the update server/);
    dismissNotice();
    expect(uiStore.getState().notice?.text).toBe("SplitSound 26.48.0 is available.");
  });
});

describe("adding songs", () => {
  it("shows which file is being added and names the ones that failed", async () => {
    const seen: ImportProgress[] = [];
    const unsubscribe = uiStore.subscribe(() => {
      const { importing } = uiStore.getState();
      if (importing && importing !== seen[seen.length - 1]) seen.push(importing);
    });
    await importAudioPaths(["/tmp/One.wav", "/tmp/broken.mp3", "/tmp/Two.wav", "/tmp/notes.txt"]);
    unsubscribe();

    expect(seen.map((p) => `${p.fileName} ${p.index}/${p.total}`)).toEqual([
      "One.wav 1/4",
      "broken.mp3 2/4",
      "Two.wav 3/4",
      "notes.txt 4/4",
    ]);
    expect(uiStore.getState().importing).toBeNull();
    expect(openTitle()).toBe("One");
    const { notice } = uiStore.getState();
    expect(notice?.tone).toBe("error");
    expect(notice?.text).toContain("broken.mp3: ");
    expect(notice?.text).toContain("notes.txt: ");
  });

  it("adds files dropped meanwhile to the same run", async () => {
    const first = importAudioPaths(["/tmp/One.wav"]);
    const second = importAudioPaths(["/tmp/Two.wav"]);
    await Promise.all([first, second]);
    expect(openTitle()).toBe("One");
    const titles = libraryStore.getState().sessions.map((s) => s.title);
    expect(titles).toEqual(expect.arrayContaining(["One", "Two"]));
    expect(app.notices).toEqual(["Added 2 songs to the library."]);
  });

  it("doesn't pull the user away from a song they opened in the meantime", async () => {
    overrideCommand(app.backend, "import_track", async (_args, original) => {
      await wait(20);
      return original();
    });
    const importing = importAudioPaths(["/tmp/Late_Take.wav"]);
    await openSongById("golden-hour");
    await importing;
    expect(openTitle()).toBe("Golden Hour on Larkin Street");
    const { notice } = uiStore.getState();
    expect(notice?.text).toBe("Added Late Take to the library.");
    notice?.onAction?.();
    await waitFor(() => openTitle() === "Late Take", "the added song");
  });
});

describe("starting and moving around", () => {
  it("loads what it can and says what it couldn't", async () => {
    const { backend } = app;
    libraryStore.reset();
    modelsStore.reset();
    overrideCommand(backend, "list_models", () =>
      Promise.reject({ code: "internal", message: "The engine did not start" }),
    );
    const unlisten = await bootstrapApp();
    expect(libraryStore.getState().loaded).toBe(true);
    expect(uiStore.getState().notice?.text).toBe("The engine did not start.");
    unlisten();
  });

  it("closes panels about a song when it is left, and keeps the others", async () => {
    await openSongById("golden-hour");
    openPanel({ type: "export" });
    await openSongById("velvet-static");
    expect(uiStore.getState().panel.type).toBe("none");

    openPanel({ type: "settings" });
    await goHome();
    expect(uiStore.getState().panel.type).toBe("settings");
  });

  it("closes the export panel when its song is removed", async () => {
    await openSongById("golden-hour");
    openPanel({ type: "export" });
    await app.backend.invoke("delete_session", { sessionId: "golden-hour" });
    expect(sessionStore.getState().current).toBeNull();
    expect(uiStore.getState().panel.type).toBe("none");
  });
});

describe("playback position and loop", () => {
  it("goes back to the start of the loop only from inside it", async () => {
    await openSongById("golden-hour");
    await setLoopRegion({ startSec: 40, endSec: 60 });
    playbackStore.setState((prev) => ({
      ...prev,
      playback: { ...prev.playback, playing: true },
    }));

    applyPlaybackTick({ positionSec: 59.99, levels: [] });
    expect(getInterpolatedPositionSec(performance.now() + 100)).toBe(40);

    applyPlaybackTick({ positionSec: 100, levels: [] });
    const beyond = getInterpolatedPositionSec(performance.now() + 100);
    expect(beyond).toBeGreaterThanOrEqual(100);
    expect(beyond).toBeLessThan(101);

    // A head just at the end is already outside.
    applyPlaybackTick({ positionSec: 60, levels: [] });
    expect(getInterpolatedPositionSec(performance.now() + 100)).toBeGreaterThanOrEqual(60);
  });

  it("forgets the marked section when it is cleared", async () => {
    await openSongById("golden-hour");
    await setLoopRegion({ startSec: 40, endSec: 60 });
    await clearLoopRegion();
    expect(playbackStore.getState().playback.loop).toBeNull();
    await toggleLoop();
    expect(playbackStore.getState().playback.loop).toEqual({ startSec: 0, endSec: 231 });
  });

  it("ignores an unload that ends after another song was loaded", async () => {
    await openSongById("golden-hour");
    overrideCommand(app.backend, "playback_unload", async () => {
      await wait(20);
      return null;
    });
    const unloading = unloadPlaybackSession();
    await loadPlaybackSession("velvet-static");
    await unloading;
    expect(playbackStore.getState().playback.sessionId).toBe("velvet-static");
  });
});
