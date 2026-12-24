import type {
  ModelStatus,
  Session,
  SplitOptions,
  UpdateInfo,
  UpdateProgress,
} from "../ipc/contract";
import { getTransport, invoke, isTauriRuntime, listen, type UnlistenFn } from "../ipc/client";
import { COPY, formatBackendMessage, formatIpcError, isIpcError } from "../utils/errors";
import {
  formatImportedModelsNotice,
  formatImportFailures,
  getScanModels,
  shortName,
  type ImportFailure,
} from "../utils/format";
import { exportStore } from "./exportStore";
import {
  applyLibraryChanged,
  applyLibraryProgress,
  libraryStore,
  refreshLibrary,
  seedLibraryProgress,
} from "./libraryStore";
import {
  applySessionSplitProgress,
  applySessionUpdated,
  closeSession,
  isChoosingSplit,
  navigationToken,
  openSession,
  openSplitChoices,
  refreshSplitEstimate,
  sessionStore,
  setCancellingSplit,
} from "./sessionStore";
import {
  applyPlaybackState,
  applyPlaybackTick,
  loadPlaybackSession,
  seedPlaybackLevels,
  unloadPlaybackSession,
} from "./playbackStore";
import {
  applyModelProgress,
  applyModelsChanged,
  downloadModels,
  findUninstalledRestrictedModel,
  markUserCancelledDownloads,
  markUserTriggeredDownloads,
  modelsStore,
  refreshModels,
} from "./modelsStore";
import { refreshAppInfo, refreshSettingsAndInfo, settingsStore } from "./settingsStore";
import { isSplitRunning, noteRunningSplit, trackSplit, type SplitOutcome } from "./splitOutcome";
import {
  clearStandingNotice,
  closeSessionPanels,
  dismissNotice,
  openPanel,
  restoreStandingNotice,
  setImporting,
  showNotice,
  uiStore,
} from "./uiStore";

let startupUpdateCheckDone = false;

export function resetStartupUpdateCheckForTesting(): void {
  startupUpdateCheckDone = false;
}

export function formatUpdateProgressNotice(progress: UpdateProgress): string {
  if (progress.totalBytes !== null && progress.totalBytes > 0) {
    const pct = Math.max(
      0,
      Math.min(100, Math.round((progress.downloadedBytes / progress.totalBytes) * 100)),
    );
    return `Downloading the update, ${pct} %`;
  }
  return "Downloading the update";
}

/** Whether restarting now would throw away work: a split, the splits behind it, or an export. */
function isWorkRunning(): boolean {
  const { sessions } = libraryStore.getState();
  return exportStore.getState().running !== null || sessions.some((s) => isSplitRunning(s.status));
}

/** Installs the update and restarts, asking first if that would stop a split or an export. */
export async function startInstallUpdate(stopWork = false): Promise<void> {
  if (!stopWork && isWorkRunning()) {
    openPanel({ type: "confirm-update" });
    return;
  }
  const offer = uiStore.getState().standingNotice;
  clearStandingNotice();
  showNotice("Downloading the update", {
    autoDismissMs: null,
    dismissLabel: null,
  });
  try {
    await invoke("install_update", { stopWork });
  } catch (err) {
    const code = isIpcError(err) ? err.code : null;
    if (code === "busy") {
      // Something was started that this window had not heard of yet.
      restoreStandingNotice(offer);
      dismissNotice();
      openPanel({ type: "confirm-update" });
    } else if (code === "offline") {
      // The update that was found is still there to be tried again.
      restoreStandingNotice(offer);
      showNotice(COPY.updateOffline, { tone: "error" });
    } else {
      showNotice("Couldn't install the update. Try again later.", { tone: "error" });
    }
  }
}

export function showUpdateAvailableNotice(update: UpdateInfo): void {
  showNotice(`SplitSound ${update.version} is available.`, {
    actionLabel: "Update and restart",
    dismissLabel: "Later",
    standing: true,
    onAction: () => {
      void startInstallUpdate();
    },
  });
}

export async function runStartupUpdateCheck(): Promise<void> {
  if (startupUpdateCheckDone) return;
  startupUpdateCheckDone = true;
  if (!settingsStore.getState().settings.checkForUpdates) return;
  try {
    const update = await invoke("check_for_update");
    if (update) {
      showUpdateAvailableNotice(update);
    }
  } catch {
    // Missing or failing updater must stay silent on automatic startup check
  }
}

export async function checkForUpdatesManually(): Promise<
  { status: "up-to-date" } | { status: "available"; update: UpdateInfo } | { status: "error" }
> {
  try {
    const update = await invoke("check_for_update");
    if (!update) {
      return { status: "up-to-date" };
    }
    return { status: "available", update };
  } catch {
    showNotice("Couldn't check for updates. Try again later.", { tone: "error" });
    return { status: "error" };
  }
}

/** Says that a split failed although the song still has the stems from an earlier one. */
function formatFailedResplit(session: Session): string {
  const reason = formatBackendMessage(session.error);
  return `The new split didn't finish, so the earlier stems were kept. ${reason}`;
}

export async function openSongById(sessionId: string): Promise<void> {
  if (sessionStore.getState().current?.id !== sessionId) {
    closeSessionPanels();
  }
  try {
    const defaultQuality = settingsStore.getState().settings.defaultQuality;
    const [session] = await Promise.all([
      openSession(sessionId, defaultQuality),
      loadPlaybackSession(sessionId),
    ]);
    const isOpen = sessionStore.getState().current?.id === sessionId;
    if (isOpen && session.status === "ready" && session.error !== null) {
      showNotice(formatFailedResplit(session), { tone: "error" });
    }
  } catch (err) {
    showNotice(formatIpcError(err), { tone: "error" });
  }
}

export async function goHome(): Promise<void> {
  closeSessionPanels();
  closeSession();
  try {
    await unloadPlaybackSession();
  } catch {
    // ignore unload failure
  }
}

function fileNameOf(path: string): string {
  return path.split(/[/\\]/).pop() || path;
}

/** The import under way. Files dropped in the meantime join its `paths`. */
let importRun: { paths: string[]; done: Promise<void> } | null = null;

/** Adds songs to the library one by one and opens the first, unless the user has moved on. */
export function importAudioPaths(paths: string[]): Promise<void> {
  if (importRun) {
    importRun.paths.push(...paths);
    return importRun.done;
  }
  if (paths.length === 0) return Promise.resolve();
  const queue = [...paths];
  importRun = { paths: queue, done: runImport(queue) };
  return importRun.done;
}

async function runImport(paths: string[]): Promise<void> {
  const startedAt = navigationToken();
  const imported: Session[] = [];
  const failures: ImportFailure[] = [];
  let opening: Promise<void> | null = null;

  // `paths` can grow while this runs.
  for (let i = 0; i < paths.length; i++) {
    const fileName = fileNameOf(paths[i]);
    setImporting({ fileName, index: i + 1, total: paths.length });
    try {
      const session = await invoke("import_track", { path: paths[i] });
      imported.push(session);
      if (!opening && navigationToken() === startedAt) {
        opening = openSongById(session.id);
      }
    } catch (err) {
      failures.push({ fileName, message: formatIpcError(err) });
    }
  }
  importRun = null;
  setImporting(null);
  await opening;

  if (failures.length > 0) {
    showNotice(formatImportFailures(failures), { tone: "error" });
  } else if (imported.length > 1) {
    showNotice(`Added ${imported.length} songs to the library.`);
  } else if (!opening) {
    const [song] = imported;
    showNotice(`Added ${shortName(song.track.title)} to the library.`, {
      actionLabel: "Open",
      onAction: () => {
        void openSongById(song.id);
      },
    });
  }
}

export async function requestStartSplit(
  sessionId: string,
  options: SplitOptions,
  acceptRestricted = false,
): Promise<void> {
  const est = await invoke("estimate_split", { sessionId, options }).catch(
    () => sessionStore.getState().estimate,
  );
  const restrictedModel: ModelStatus | undefined =
    est?.models.find((m) => m.restricted && !m.installed) ??
    (options.mode === "all" ? findUninstalledRestrictedModel() : undefined);

  if (restrictedModel && !acceptRestricted) {
    openPanel({
      type: "consent",
      request: { kind: "split", sessionId, options, model: restrictedModel },
    });
    return;
  }

  try {
    await invoke("start_split", {
      sessionId,
      options,
      acceptRestricted: acceptRestricted || undefined,
    });
  } catch (err) {
    if (isIpcError(err) && err.code === "terms_required") {
      const model =
        est?.models.find((m) => m.restricted) ??
        modelsStore.getState().models.find((m) => m.restricted);
      if (model) {
        openPanel({
          type: "consent",
          request: { kind: "split", sessionId, options, model },
        });
        return;
      }
    }
    showNotice(formatIpcError(err), { tone: "error" });
  }
}

/** Asks for the open song's split to stop. `session:updated` says when it has. */
export async function requestCancelSplit(): Promise<void> {
  const { current, cancellingSplit } = sessionStore.getState();
  if (!current || cancellingSplit) return;
  setCancellingSplit(current.id, true);
  try {
    await invoke("cancel_split", { sessionId: current.id });
  } catch (err) {
    setCancellingSplit(current.id, false);
    showNotice(formatIpcError(err), { tone: "error" });
  }
}

/** Tells the user how a split ended, unless the screen they are looking at already does. */
function announceSplitOutcome(session: Session, outcome: SplitOutcome, wasDownloading: boolean) {
  const title = shortName(session.track.title);
  const openAction = {
    actionLabel: "Open",
    onAction: () => {
      void openSongById(session.id);
    },
  };

  if (outcome === "cancelled") {
    showNotice(COPY.splitCancelled);
    return;
  }

  if (sessionStore.getState().current?.id === session.id) {
    if (outcome === "finished") return;
    if (session.status === "ready") {
      showNotice(formatFailedResplit(session), { tone: "error", autoDismissMs: null });
    } else if (wasDownloading) {
      showNotice(formatBackendMessage(session.error, COPY.modelDownloadFailed), { tone: "error" });
    }
    return;
  }

  if (outcome === "finished") {
    showNotice(`${title} is split.`, openAction);
  } else if (session.status === "ready") {
    showNotice(`${title}: ${formatFailedResplit(session)}`, { tone: "error", ...openAction });
  } else {
    showNotice(`${title} couldn't be split. ${formatBackendMessage(session.error)}`, {
      tone: "error",
      ...openAction,
    });
  }
}

/** Installs model files fetched by hand, asking for consent first if one of them is restricted. */
export async function importModelFiles(paths: string[], acceptRestricted = false): Promise<void> {
  if (paths.length === 0) return;
  try {
    const recognised = await invoke("import_model_files", {
      paths,
      acceptRestricted: acceptRestricted || undefined,
    });
    showNotice(formatImportedModelsNotice(recognised.length), {
      tone: recognised.length === 0 ? "error" : "info",
    });
  } catch (err) {
    const model = findUninstalledRestrictedModel();
    if (isIpcError(err) && err.code === "terms_required" && model) {
      openPanel({ type: "consent", request: { kind: "import", model, paths } });
      return;
    }
    showNotice(formatIpcError(err), { tone: "error" });
  }
}

export async function requestModelDownload(
  model: ModelStatus,
  acceptRestricted = false,
): Promise<void> {
  if (model.restricted && !model.installed && !acceptRestricted) {
    openPanel({
      type: "consent",
      request: { kind: "model", model },
    });
    return;
  }
  markUserTriggeredDownloads([model.id]);
  try {
    await downloadModels([model.id], acceptRestricted || undefined);
  } catch (err) {
    markUserCancelledDownloads([model.id]);
    if (isIpcError(err) && err.code === "terms_required") {
      openPanel({
        type: "consent",
        request: { kind: "model", model },
      });
      return;
    }
    showNotice(formatIpcError(err), { tone: "error" });
  }
}

export async function retryInstrumentScan(): Promise<void> {
  const missingScanIds = getScanModels(modelsStore.getState().models)
    .filter((m) => !m.installed)
    .map((m) => m.id);
  if (missingScanIds.length === 0) return;
  markUserTriggeredDownloads(missingScanIds);
  try {
    await downloadModels(missingScanIds);
  } catch (err) {
    markUserCancelledDownloads(missingScanIds);
    showNotice(formatIpcError(err), { tone: "error" });
  }
}

export async function bootstrapApp(): Promise<UnlistenFn> {
  const unlisteners = await Promise.all([
    listen("library:changed", (sessions) => {
      const prev = libraryStore.getState();
      let prevBytes = 0;
      for (const s of prev.sessions) prevBytes += s.sizeBytes;
      let nextBytes = 0;
      for (const s of sessions) nextBytes += s.sizeBytes;
      const storageChanged =
        !prev.loaded || prev.sessions.length !== sessions.length || prevBytes !== nextBytes;

      applyLibraryChanged(sessions);
      const current = sessionStore.getState().current;
      if (current && !sessions.some((s) => s.id === current.id)) {
        closeSessionPanels();
        closeSession();
      }
      if (storageChanged) {
        // Only refreshes the size shown in Settings, so a failure is not worth a notice.
        refreshAppInfo().catch(() => {});
      }
    }),
    listen("session:updated", (session) => {
      // The library list is updated after this event, so it still has the previous status.
      const listed = libraryStore.getState().sessions.find((s) => s.id === session.id);
      if (listed && isSplitRunning(listed.status) && !isSplitRunning(session.status)) {
        noteRunningSplit(session.id);
      }
      const wasDownloading = sessionStore.getState().splitProgress?.stage === "downloading";
      const outcome = trackSplit(session);
      applySessionUpdated(session, outcome);
      if (outcome) {
        announceSplitOutcome(session, outcome, wasDownloading);
      }
    }),
    listen("split:progress", (progress) => {
      applyLibraryProgress(progress);
      applySessionSplitProgress(progress);
    }),
    listen("playback:state", (state) => {
      applyPlaybackState(state);
    }),
    listen("playback:tick", (tick) => {
      applyPlaybackTick(tick);
    }),
    listen("models:changed", (models) => {
      const { failedModelIds } = applyModelsChanged(models);
      if (failedModelIds.length > 0) {
        showNotice(COPY.modelDownloadFailed, { tone: "error" });
      }
      if (isChoosingSplit(sessionStore.getState())) {
        void refreshSplitEstimate();
      }
    }),
    listen("models:progress", (progress) => {
      applyModelProgress(progress);
    }),
    listen("app:open-files", ({ paths }) => {
      void importAudioPaths(paths);
    }),
    listen("update:progress", (progress) => {
      showNotice(formatUpdateProgressNotice(progress), {
        autoDismissMs: null,
        dismissLabel: null,
      });
    }),
  ]);

  // One part failing (the engine, for example) must not take the others down with it.
  const loads = await Promise.allSettled([
    refreshSettingsAndInfo(),
    refreshModels(),
    refreshLibrary(),
  ]);
  const failed = loads.find((load) => load.status === "rejected");
  if (failed) {
    showNotice(formatIpcError(failed.reason), { tone: "error" });
  }

  // Seed deterministic scene state when running against the browser mock
  if (!isTauriRuntime()) {
    const transport = await getTransport();
    const initialProgress = transport.getInitialSplitProgress?.();
    if (initialProgress) {
      seedLibraryProgress(initialProgress);
    }

    const scene =
      typeof window !== "undefined"
        ? new URLSearchParams(window.location.search).get("scene")
        : null;

    if (
      scene === "imported" ||
      scene === "consent" ||
      scene === "error" ||
      scene === "scan-downloading" ||
      scene === "scan-unavailable"
    ) {
      await openSongById("velvet-static");
      if (scene === "consent") {
        const restricted = modelsStore.getState().models.find((m) => m.restricted);
        const cur = sessionStore.getState().current;
        if (restricted && cur) {
          openPanel({
            type: "consent",
            request: {
              kind: "split",
              sessionId: cur.id,
              options: sessionStore.getState().splitOptions,
              model: restricted,
            },
          });
        }
      }
    } else if (scene === "splitting") {
      await openSongById("silver-lines");
    } else if (
      scene === "ready" ||
      scene === "ready-solo" ||
      scene === "loop" ||
      scene === "export" ||
      scene === "export-mix" ||
      scene === "split-again" ||
      scene === "settings" ||
      scene === "update"
    ) {
      await openSongById("golden-hour");
      const initialLevels = transport.getInitialPlaybackLevels?.();
      if (initialLevels) {
        seedPlaybackLevels(initialLevels);
      }
      if (scene === "export" || scene === "export-mix") {
        openPanel({ type: "export" });
      } else if (scene === "split-again") {
        openSplitChoices();
      } else if (scene === "settings") {
        openPanel({ type: "settings" });
      } else if (scene === "update") {
        await runStartupUpdateCheck();
      }
    }
  } else {
    void runStartupUpdateCheck();
  }

  return () => {
    for (const unlisten of unlisteners) {
      unlisten();
    }
  };
}
