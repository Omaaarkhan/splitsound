import { afterEach, describe, expect, it } from "vitest";
import type { ModelStatus } from "../src/ipc/contract";
import { createInitialModels } from "../src/ipc/mock/fixtures";
import { importModelFiles } from "../src/stores/index";
import {
  applyModelProgress,
  applyModelsChanged,
  markUserCancelledDownloads,
  markUserTriggeredDownloads,
  modelsStore,
  resetModelDownloadTracking,
} from "../src/stores/modelsStore";
import { uiStore } from "../src/stores/uiStore";
import { startApp, type TestApp } from "./helpers";

const LARGE = "scnet_large";
const VOCALS = "melband_roformer_vocals";

/** The list as the backend sends it, with these models installed on top of the usual ones. */
function modelList(...installed: string[]): ModelStatus[] {
  return createInitialModels().map((m) =>
    installed.includes(m.id) ? { ...m, installed: true } : m,
  );
}

function progress(modelId: string): void {
  applyModelProgress({ modelId, receivedBytes: 10, totalBytes: 100 });
}

describe("downloads the user asked for", () => {
  function begin(): void {
    resetModelDownloadTracking();
    modelsStore.reset();
    applyModelsChanged(modelList());
  }

  it("reports one that started and ended without its model", () => {
    begin();
    markUserTriggeredDownloads([LARGE]);
    progress(LARGE);
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([LARGE]);
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([]);
  });

  it("doesn't report one that is still waiting when another ends", () => {
    begin();
    markUserTriggeredDownloads([LARGE]);
    markUserTriggeredDownloads([VOCALS]);
    expect(modelsStore.getState().waitingIds).toEqual([LARGE, VOCALS]);

    progress(LARGE);
    expect(modelsStore.getState().waitingIds).toEqual([VOCALS]);
    expect(applyModelsChanged(modelList(LARGE)).failedModelIds).toEqual([]);
    expect(modelsStore.getState().waitingIds).toEqual([VOCALS]);

    progress(VOCALS);
    expect(applyModelsChanged(modelList(LARGE, VOCALS)).failedModelIds).toEqual([]);
    expect(modelsStore.getState().waitingIds).toEqual([]);
  });

  it("doesn't blame a waiting one when another model is added or removed", () => {
    begin();
    markUserTriggeredDownloads([LARGE]);
    expect(applyModelsChanged(modelList(VOCALS)).failedModelIds).toEqual([]);
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([]);
    expect(modelsStore.getState().waitingIds).toEqual([LARGE]);
  });

  it("reports one that ended before its first byte, as when offline", () => {
    begin();
    markUserTriggeredDownloads([LARGE]);
    markUserTriggeredDownloads([VOCALS]);
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([LARGE]);
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([VOCALS]);
  });

  it("doesn't report a cancelled one, even if it is asked for again at once", () => {
    begin();
    markUserTriggeredDownloads([LARGE]);
    progress(LARGE);
    markUserCancelledDownloads();
    markUserTriggeredDownloads([LARGE]);
    // The end of the cancelled download.
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([]);
    // The end of the second one.
    progress(LARGE);
    expect(applyModelsChanged(modelList()).failedModelIds).toEqual([LARGE]);
  });
});

describe("adding model files by hand", () => {
  let app: TestApp;

  afterEach(() => app.stop());

  it("asks for consent for the restricted model and then adds it", async () => {
    app = await startApp();
    const paths = ["/tmp/htdemucs_6s.onnx"];
    await importModelFiles(paths);
    const { panel } = uiStore.getState();
    expect(panel).toMatchObject({ type: "consent", request: { kind: "import", paths } });
    expect(app.notices).toEqual([]);

    await importModelFiles(paths, true);
    const added = modelsStore.getState().models.find((m) => m.id === "htdemucs_6s");
    expect(added?.installed).toBe(true);
    expect(app.notices).toEqual(["Added 1 model"]);
  });
});
