import { afterEach, describe, expect, it } from "vitest";
import type { ExportOptions } from "../src/ipc/contract";
import { cancelExport, exportStore, startExport } from "../src/stores/exportStore";
import { goHome, openSongById, startInstallUpdate } from "../src/stores/index";
import { settingsStore } from "../src/stores/settingsStore";
import { openPanel, uiStore } from "../src/stores/uiStore";
import { COPY } from "../src/utils/errors";
import { overrideCommand, startApp, type TestApp } from "./helpers";

const OPTIONS: ExportOptions = {
  stemIds: ["vocals", "drums"],
  format: "flac",
  destinationDir: "/Users/demo/Music/SplitSound",
  includeMixdown: false,
};

describe("exporting", () => {
  let app: TestApp;

  afterEach(() => app.stop());

  async function openExport(): Promise<void> {
    app = await startApp();
    await openSongById("golden-hour");
    openPanel({ type: "export" });
  }

  it("offers the backend's default folder until one has been used", async () => {
    await openExport();
    const { settings, appInfo } = settingsStore.getState();
    expect(settings.exportDir).toBeNull();
    expect(appInfo.defaultExportDir).toBe("/Users/demo/Music/SplitSound");
  });

  it("closes the panel, remembers the folder and shows the first file", async () => {
    await openExport();
    const revealed: string[] = [];
    overrideCommand(app.backend, "reveal_path", async ({ path }) => {
      revealed.push(path);
      return null;
    });

    await startExport("golden-hour", OPTIONS);
    expect(uiStore.getState().panel.type).toBe("none");
    expect(settingsStore.getState().settings.exportDir).toBe(OPTIONS.destinationDir);

    const { notice } = uiStore.getState();
    expect(notice?.text).toBe("Exported 2 files");
    notice?.onAction?.();
    await Promise.resolve();
    await Promise.resolve();
    expect(revealed).toEqual([
      "/Users/demo/Music/SplitSound/Golden Hour on Larkin Street (Vocals).flac",
    ]);
  });

  it("stops when cancelled and says that the export was, not a split", async () => {
    await openExport();
    const exporting = startExport("golden-hour", OPTIONS);
    await cancelExport();
    expect(exportStore.getState().running).toEqual({
      sessionId: "golden-hour",
      cancelling: true,
    });
    await exporting;
    expect(exportStore.getState().running).toBeNull();
    expect(uiStore.getState().panel.type).toBe("none");
    expect(app.notices).toEqual([COPY.exportCancelled]);
    expect(uiStore.getState().notice?.tone).toBe("info");
  });

  it("does not close a panel that was opened while it ran", async () => {
    await openExport();
    const exporting = startExport("golden-hour", OPTIONS);
    openPanel({ type: "settings" });
    await exporting;
    expect(uiStore.getState().panel.type).toBe("settings");
  });

  it("does not close the export panel of another song", async () => {
    await openExport();
    const exporting = startExport("golden-hour", OPTIONS);
    await openSongById("silver-lines");
    openPanel({ type: "export" });
    await exporting;
    expect(uiStore.getState().panel.type).toBe("export");
  });

  it("still reports the files when the folder can't be remembered", async () => {
    await openExport();
    overrideCommand(app.backend, "update_settings", () =>
      Promise.reject({ code: "disk_full", message: "" }),
    );
    await startExport("golden-hour", OPTIONS);
    const { notice, panel } = uiStore.getState();
    expect(panel.type).toBe("none");
    expect(notice?.tone).toBe("info");
    expect(notice?.text).toContain("Exported 2 files.");
    expect(notice?.text).toContain("couldn't be remembered");
    expect(notice?.actionLabel).toBe("Show in folder");
  });

  it("keeps the panel open and names the problem when it fails", async () => {
    await openExport();
    overrideCommand(app.backend, "export_stems", () =>
      Promise.reject({ code: "disk_full", message: "There is not enough free disk space" }),
    );
    await startExport("golden-hour", OPTIONS);
    expect(uiStore.getState().panel.type).toBe("export");
    expect(uiStore.getState().notice?.text).toBe(COPY.diskFull);
    expect(exportStore.getState().running).toBeNull();
  });

  it("closes the panel when its song is left, and asks before updating meanwhile", async () => {
    await openExport();
    const exporting = startExport("golden-hour", OPTIONS);
    await goHome();
    expect(uiStore.getState().panel.type).toBe("none");

    await startInstallUpdate();
    expect(uiStore.getState().panel.type).toBe("confirm-update");
    await exporting;
  });
});
