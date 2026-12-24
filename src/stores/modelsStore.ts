import type { ModelDownloadProgress, ModelStatus } from "../ipc/contract";
import { invoke } from "../ipc/client";
import { getScanModels } from "../utils/format";
import { createStore } from "./createStore";

export interface ModelsState {
  models: ModelStatus[];
  progressById: Record<string, ModelDownloadProgress>;
  /** Models belonging to the active scan-model download batch so sequential progress stays monotonic. */
  scanBatchIds: string[];
  /** Models the user asked for whose download has not started yet. */
  waitingIds: string[];
  loaded: boolean;
}

const initialModelsState = (): ModelsState => ({
  models: [],
  progressById: {},
  scanBatchIds: [],
  waitingIds: [],
  loaded: false,
});

export const modelsStore = createStore<ModelsState>(initialModelsState);

/**
 * Downloads the user asked for by name, oldest first, one entry per request. The backend
 * works through them in this order and sends one `models:changed` when each one ends.
 * Downloads that belong to a split are not in here: the split reports how they went.
 */
let requestedDownloads: string[][] = [];
/** Models that have reported download progress and whose download has not ended yet. */
const progressedIds = new Set<string>();
/** Running downloads the user cancelled. They still have to end, which is then no failure. */
const cancelledIds = new Set<string>();

function syncWaitingIds(): void {
  const waitingIds: string[] = [];
  for (const id of requestedDownloads.flat()) {
    if (!progressedIds.has(id)) waitingIds.push(id);
  }
  modelsStore.setState((prev) => ({ ...prev, waitingIds }));
}

export function resetModelDownloadTracking(): void {
  requestedDownloads = [];
  progressedIds.clear();
  cancelledIds.clear();
  syncWaitingIds();
}

export function markUserTriggeredDownloads(modelIds: readonly string[]): void {
  requestedDownloads.push([...modelIds]);
  syncWaitingIds();
}

/** Forgets requested downloads (all of them by default), so their end is not reported as a failure. */
export function markUserCancelledDownloads(modelIds?: readonly string[]): void {
  const targets = new Set(modelIds ?? requestedDownloads.flat());
  for (const id of targets) {
    if (progressedIds.has(id)) cancelledIds.add(id);
  }
  requestedDownloads = requestedDownloads
    .map((ids) => ids.filter((id) => !targets.has(id)))
    .filter((ids) => ids.length > 0);
  syncWaitingIds();
}

export async function refreshModels(): Promise<ModelStatus[]> {
  const models = await invoke("list_models");
  modelsStore.setState((prev) => {
    const anyDownloading = models.some((m) => m.downloadProgress !== null);
    const scanBatchIds = anyDownloading
      ? getScanModels(models)
          .filter((m) => !m.installed)
          .map((m) => m.id)
      : [];
    return {
      ...prev,
      models,
      scanBatchIds: scanBatchIds.length > 0 ? scanBatchIds : prev.scanBatchIds,
      loaded: true,
    };
  });
  return models;
}

/**
 * Takes in a new model list and returns the requested models whose download failed.
 *
 * The list doesn't say why it changed, so a failure is only assumed when a download was
 * running and has stopped without its model being installed. The one exception is a list
 * with nothing new in it: that is a download that ended before its first byte (offline,
 * for example), and as they run in order it is the oldest one.
 */
export function applyModelsChanged(models: ModelStatus[]): { failedModelIds: string[] } {
  const prevById = new Map(modelsStore.getState().models.map((m) => [m.id, m]));
  /** Requested or not: installed now, or stopped without being installed. */
  const settledIds = new Set<string>();
  const failedModelIds: string[] = [];
  let anythingNew = false;
  let anythingRunning = false;

  for (const next of models) {
    const prev = prevById.get(next.id);
    if (next.downloadProgress !== null) {
      anythingRunning = true;
      continue;
    }
    if (prev?.installed !== next.installed) {
      anythingNew = true;
    }
    const wasRunning = progressedIds.has(next.id) || (prev?.downloadProgress ?? null) !== null;
    if (wasRunning) {
      anythingNew = true;
      progressedIds.delete(next.id);
    }

    if (next.installed) {
      cancelledIds.delete(next.id);
      settledIds.add(next.id);
    } else if (cancelledIds.has(next.id)) {
      // A request for it that is still listed was made after the cancel.
      cancelledIds.delete(next.id);
    } else if (wasRunning) {
      settledIds.add(next.id);
      if (requestedDownloads.some((ids) => ids.includes(next.id))) {
        failedModelIds.push(next.id);
      }
    }
  }

  // A request ends as a whole, so one settled model settles the rest of it.
  requestedDownloads = requestedDownloads.filter((ids) => !ids.some((id) => settledIds.has(id)));

  if (!anythingNew && !anythingRunning) {
    failedModelIds.push(...(requestedDownloads.shift() ?? []));
  }

  modelsStore.setState((prev) => {
    const progressById: Record<string, ModelDownloadProgress> = {};
    for (const m of models) {
      if (m.downloadProgress !== null && prev.progressById[m.id]) {
        progressById[m.id] = prev.progressById[m.id];
      }
    }
    const stillDownloading = models.some((m) => m.downloadProgress !== null);
    return {
      ...prev,
      models,
      progressById,
      scanBatchIds: stillDownloading ? prev.scanBatchIds : [],
      loaded: true,
    };
  });
  syncWaitingIds();

  return { failedModelIds };
}

export function applyModelProgress(progress: ModelDownloadProgress): void {
  if (!progressedIds.has(progress.modelId)) {
    progressedIds.add(progress.modelId);
    syncWaitingIds();
  }
  modelsStore.setState((prev) => {
    const scanIds = new Set(getScanModels(prev.models).map((m) => m.id));
    let nextBatch = prev.scanBatchIds;
    if (nextBatch.length === 0 && scanIds.has(progress.modelId)) {
      nextBatch = getScanModels(prev.models)
        .filter((m) => !m.installed || m.id === progress.modelId)
        .map((m) => m.id);
    }
    return {
      ...prev,
      scanBatchIds: nextBatch,
      progressById: {
        ...prev.progressById,
        [progress.modelId]: progress,
      },
      models: prev.models.map((m) =>
        m.id === progress.modelId
          ? {
              ...m,
              downloadProgress:
                progress.totalBytes > 0 ? progress.receivedBytes / progress.totalBytes : 0,
            }
          : m,
      ),
    };
  });
}

export async function downloadModels(
  modelIds: string[],
  acceptRestricted?: boolean,
): Promise<void> {
  await invoke("download_models", { modelIds, acceptRestricted });
}

export async function cancelModelDownloads(): Promise<void> {
  markUserCancelledDownloads();
  await invoke("cancel_model_downloads");
}

export async function removeModel(modelId: string): Promise<void> {
  await invoke("remove_model", { modelId });
}

export function findUninstalledRestrictedModel(): ModelStatus | undefined {
  return modelsStore.getState().models.find((m) => m.restricted && !m.installed);
}
