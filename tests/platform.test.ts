import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import tauriConfig from "../src-tauri/tauri.conf.json";
import { startNativeStemDrag, subscribeWindowFileDrop } from "../src/ipc/platform";
import { AUDIO_EXTENSIONS } from "../src/utils/stems";

type Listener = (event: { payload: { paths?: string[] } }) => void;

const listeners = vi.hoisted(() => new Map<string, unknown>());

vi.mock("@tauri-apps/api/event", () => ({
  listen: async (event: string, listener: unknown) => {
    listeners.set(event, listener);
    return () => listeners.delete(event);
  },
}));
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async () => null,
  Channel: class {},
}));
vi.mock("@crabnebula/tauri-plugin-drag", () => ({ startDrag: async () => {} }));

function send(event: string, paths?: string[]): void {
  (listeners.get(`tauri://${event}`) as Listener)({ payload: { paths } });
}

describe("files dragged over the window", () => {
  let unlisten: () => void;
  const entered = vi.fn();
  const dropped = vi.fn();

  beforeEach(async () => {
    vi.stubGlobal("window", { __TAURI_INTERNALS__: {} });
    entered.mockClear();
    dropped.mockClear();
    unlisten = await subscribeWindowFileDrop({
      onDragEnter: entered,
      onDragLeave: () => {},
      onDrop: dropped,
    });
  });

  afterEach(() => {
    unlisten();
    vi.unstubAllGlobals();
  });

  it("doesn't add a stem that was dragged out and let go over the window", async () => {
    await startNativeStemDrag(["/library/Vocals.wav"], "data:image/png;base64,");
    send("drag-enter", ["/library/Vocals.wav"]);
    send("drag-over");
    send("drag-drop", ["/library/Vocals.wav"]);
    expect(entered).not.toHaveBeenCalled();
    expect(dropped).not.toHaveBeenCalled();
  });

  it("still takes songs from elsewhere", () => {
    send("drag-enter", ["/music/Song.flac"]);
    send("drag-drop", ["/music/Song.flac"]);
    expect(entered).toHaveBeenCalled();
    expect(dropped).toHaveBeenCalledWith(["/music/Song.flac"]);
  });
});

describe("choosing a file", () => {
  it("offers every type the app is registered to open", () => {
    const registered = tauriConfig.bundle.fileAssociations.flatMap((type) => type.ext);
    expect(registered.length).toBeGreaterThan(0);
    for (const ext of registered) {
      expect(AUDIO_EXTENSIONS).toContain(ext);
    }
  });
});
