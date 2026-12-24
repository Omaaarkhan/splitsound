import { useCallback, useEffect } from "react";
import type { StemId } from "./ipc/contract";
import { pickAudioFiles, subscribeWindowFileDrop } from "./ipc/platform";
import { useShallowStore } from "./stores/createStore";
import {
  bootstrapApp,
  goHome,
  importAudioPaths,
  importModelFiles,
  openSongById,
  requestCancelSplit,
  requestModelDownload,
  requestStartSplit,
  startInstallUpdate,
} from "./stores/index";
import { clearAllLibrary, deleteLibrarySession } from "./stores/libraryStore";
import {
  seekPlayback,
  seekPlaybackBy,
  toggleChannelMute,
  toggleChannelSolo,
  togglePlayback,
} from "./stores/playbackStore";
import { closeSplitChoices, sessionStore, setSplitMode } from "./stores/sessionStore";
import { settingsStore } from "./stores/settingsStore";
import { closePanel, openPanel, reportErrors, setDraggingFiles, uiStore } from "./stores/uiStore";
import { COPY } from "./utils/errors";
import { resolveShortcut, type Shortcut } from "./utils/shortcuts";
import { sortStemsForDisplay } from "./utils/stems";
import { TopBar } from "./components/TopBar";
import { TransportBar } from "./components/TransportBar";
import { NoticeStack } from "./components/NoticeBar";
import { TooltipLayer } from "./components/primitives/Tooltip";
import { HomeView } from "./screens/HomeView";
import { PreSplitView } from "./screens/PreSplitView";
import { SplittingView } from "./screens/SplittingView";
import { StemsView } from "./screens/StemsView";
import { ExportPanel } from "./panels/ExportPanel";
import { SettingsPanel } from "./panels/SettingsPanel";
import { ConsentPanel } from "./panels/ConsentPanel";
import { ConfirmPanel } from "./panels/ConfirmPanel";
import { LicensesPanel } from "./panels/LicensesPanel";
import "./App.css";

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.isContentEditable) return true;
  return false;
}

const ARROW_KEY_ROLES = new Set(["slider", "listbox", "option", "radio"]);

function targetUsesArrows(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.getAttribute("aria-haspopup") === "listbox") return true;
  return ARROW_KEY_ROLES.has(target.getAttribute("role") ?? "");
}

/**
 * The button last clicked with the pointer, until Tab moves the focus on. `:focus-visible`
 * can't tell: it starts to match such a button as soon as any key is pressed.
 */
let clickedButton: Element | null = null;

function targetUsesSpace(target: EventTarget | null): boolean {
  return target instanceof HTMLButtonElement && target !== clickedButton;
}

/** The stem in the given lane, counted from 1 at the top. */
function stemInLane(lane: number): StemId | null {
  const { current } = sessionStore.getState();
  if (!current) return null;
  const present = sortStemsForDisplay(current.stems).filter((s) => s.present);
  return present[lane - 1]?.id ?? null;
}

async function chooseFile(): Promise<void> {
  const paths = await pickAudioFiles();
  if (paths.length > 0) {
    await importAudioPaths(paths);
  }
}

function runShortcut(shortcut: Shortcut): void {
  switch (shortcut.type) {
    case "choose-file":
      reportErrors(chooseFile());
      break;
    case "open-settings":
      openPanel({ type: "settings" });
      break;
    case "open-export":
      openPanel({ type: "export" });
      break;
    case "toggle-playback":
      reportErrors(togglePlayback());
      break;
    case "seek-by":
      reportErrors(seekPlaybackBy(shortcut.deltaSec));
      break;
    case "seek-to-start":
      reportErrors(seekPlayback(0));
      break;
    case "solo":
    case "mute": {
      const stemId = stemInLane(shortcut.lane);
      if (stemId === null) break;
      const toggle = shortcut.type === "solo" ? toggleChannelSolo : toggleChannelMute;
      reportErrors(toggle(stemId));
      break;
    }
    case "swallow":
      break;
  }
}

export default function App() {
  const { session, choosingSplit } = useShallowStore(sessionStore, (s) => ({
    session: s.current,
    choosingSplit: s.choosingSplit,
  }));
  const { platform } = useShallowStore(settingsStore, (s) => ({
    platform: s.appInfo.platform,
  }));
  const { panel, notice, importing, draggingFiles } = useShallowStore(uiStore, (s) => ({
    panel: s.panel,
    notice: s.notice,
    importing: s.importing,
    draggingFiles: s.draggingFiles,
  }));

  useEffect(() => {
    let disposed = false;
    let unlistenEvents: (() => void) | null = null;
    let unlistenDrop: (() => void) | null = null;

    const events = bootstrapApp().then((fn) => {
      if (disposed) fn();
      else unlistenEvents = fn;
    });
    reportErrors(events);

    const drops = subscribeWindowFileDrop({
      onDragEnter: () => setDraggingFiles(true),
      onDragLeave: () => setDraggingFiles(false),
      onDrop: (paths) => reportErrors(importAudioPaths(paths)),
    }).then((fn) => {
      if (disposed) fn();
      else unlistenDrop = fn;
    });
    reportErrors(drops);

    return () => {
      disposed = true;
      unlistenEvents?.();
      unlistenDrop?.();
    };
  }, []);

  const handleChooseFile = useCallback(() => {
    reportErrors(chooseFile());
  }, []);

  const handleGoHome = useCallback(() => {
    void goHome();
  }, []);

  const handleOpenSettings = useCallback(() => {
    openPanel({ type: "settings" });
  }, []);

  const handleOpenExport = useCallback(() => {
    openPanel({ type: "export" });
  }, []);

  const handleOpenSession = useCallback((id: string) => {
    void openSongById(id);
  }, []);

  const handleRequestRemove = useCallback((sessionId: string, title: string) => {
    openPanel({ type: "confirm-remove", sessionId, title });
  }, []);

  const handleStartSplit = useCallback(() => {
    const { current: cur, splitOptions: opts } = sessionStore.getState();
    if (cur) {
      void requestStartSplit(cur.id, opts);
    }
  }, []);

  const handleCancelSplit = useCallback(() => {
    void requestCancelSplit();
  }, []);

  useEffect(() => {
    const onPointerDown = (e: PointerEvent) => {
      clickedButton = e.target instanceof Element ? e.target.closest("button") : null;
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Tab") clickedButton = null;
      const { current, choosingSplit: choosing } = sessionStore.getState();
      const shortcut = resolveShortcut(e, {
        panelOpen: uiStore.getState().panel.type !== "none",
        songOpen: current !== null,
        stemsShown: current?.status === "ready" && !choosing,
        editing: isEditableTarget(e.target),
        targetUsesArrows: targetUsesArrows(e.target),
        targetUsesSpace: targetUsesSpace(e.target),
      });
      if (!shortcut) return;
      e.preventDefault();
      runShortcut(shortcut);
    };

    window.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  const showTransport = session !== null;

  return (
    <div className={showTransport ? "app-shell app-shell--with-transport" : "app-shell"}>
      <TopBar
        platform={platform}
        session={session}
        onGoHome={handleGoHome}
        onOpenSettings={handleOpenSettings}
      />

      {session === null ? (
        <HomeView
          draggingFiles={draggingFiles}
          onChooseFile={handleChooseFile}
          onOpenSession={handleOpenSession}
          onRequestRemove={handleRequestRemove}
        />
      ) : session.status === "ready" && !choosingSplit ? (
        <StemsView session={session} />
      ) : session.status === "splitting" || session.status === "queued" ? (
        <SplittingView session={session} onCancel={handleCancelSplit} />
      ) : (
        <PreSplitView
          session={session}
          onStartSplit={handleStartSplit}
          onBackToStems={session.status === "ready" ? closeSplitChoices : undefined}
        />
      )}

      {showTransport ? (
        <TransportBar
          session={session}
          showExport={!choosingSplit}
          onOpenExport={handleOpenExport}
        />
      ) : null}

      {panel.type === "export" && session?.status === "ready" ? (
        <ExportPanel key={session.id} session={session} onClose={closePanel} />
      ) : null}

      {panel.type === "settings" ? (
        <SettingsPanel
          onClose={closePanel}
          onDownloadModel={(model) => void requestModelDownload(model)}
          onRequestClearLibrary={() => openPanel({ type: "confirm-clear" })}
          onOpenLicenses={() => openPanel({ type: "licenses" })}
        />
      ) : null}

      {panel.type === "consent" ? (
        <ConsentPanel
          request={panel.request}
          onCancel={() => {
            if (panel.request.kind === "split") {
              closePanel();
            } else {
              openPanel({ type: "settings" });
            }
          }}
          onAccept={() => {
            const req = panel.request;
            if (req.kind === "split") {
              closePanel();
              void requestStartSplit(req.sessionId, req.options, true);
            } else {
              openPanel({ type: "settings" });
              if (req.kind === "import") {
                void importModelFiles(req.paths, true);
              } else {
                void requestModelDownload(req.model, true);
              }
            }
          }}
          onSplitWithout={
            panel.request.kind === "split"
              ? () => {
                  const req = panel.request;
                  if (req.kind !== "split") return;
                  closePanel();
                  if (sessionStore.getState().current?.id === req.sessionId) {
                    setSplitMode("band");
                  }
                  void requestStartSplit(req.sessionId, { ...req.options, mode: "band" }, false);
                }
              : undefined
          }
        />
      ) : null}

      {panel.type === "confirm-remove" ? (
        <ConfirmPanel
          title="Remove song"
          body={COPY.confirmRemove}
          confirmLabel="Remove"
          onCancel={closePanel}
          onConfirm={() => {
            const id = panel.sessionId;
            closePanel();
            reportErrors(deleteLibrarySession(id));
          }}
        />
      ) : null}

      {panel.type === "confirm-clear" ? (
        <ConfirmPanel
          title="Clear library"
          body={COPY.confirmClearLibrary}
          confirmLabel="Clear library"
          onCancel={() => openPanel({ type: "settings" })}
          onConfirm={() => {
            openPanel({ type: "settings" });
            reportErrors(clearAllLibrary());
          }}
        />
      ) : null}

      {panel.type === "confirm-update" ? (
        <ConfirmPanel
          title="Update and restart"
          body={COPY.confirmUpdate}
          confirmLabel="Update and restart"
          onCancel={closePanel}
          onConfirm={() => {
            closePanel();
            void startInstallUpdate(true);
          }}
        />
      ) : null}

      {panel.type === "licenses" ? (
        <LicensesPanel onClose={() => openPanel({ type: "settings" })} />
      ) : null}

      <NoticeStack notice={notice} importing={importing} aboveTransport={showTransport} />

      {draggingFiles && session !== null ? (
        <div className="drop-overlay">
          <p className="drop-overlay__text">Drop to add to your library</p>
        </div>
      ) : null}

      <TooltipLayer
        resetKey={`${session?.id ?? ""}:${session?.status ?? ""}:${choosingSplit}:${panel.type}`}
      />
    </div>
  );
}
