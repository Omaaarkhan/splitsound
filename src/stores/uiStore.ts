import type { ModelStatus, SplitOptions } from "../ipc/contract";
import { formatIpcError } from "../utils/errors";
import { createStore } from "./createStore";

export type ConsentRequest =
  | {
      kind: "split";
      sessionId: string;
      options: SplitOptions;
      model: ModelStatus;
    }
  | {
      kind: "model";
      model: ModelStatus;
    }
  | {
      /** Model files the user fetched by hand, one of which is restricted. */
      kind: "import";
      model: ModelStatus;
      paths: string[];
    };

export type ActivePanel =
  | { type: "none" }
  | { type: "export" }
  | { type: "settings" }
  | { type: "consent"; request: ConsentRequest }
  | { type: "confirm-remove"; sessionId: string; title: string }
  | { type: "confirm-clear" }
  | { type: "confirm-update" }
  | { type: "licenses" };

export interface Notice {
  id: number;
  tone: "info" | "error";
  text: string;
  actionLabel?: string;
  onAction?: () => void;
  /** Label for the dismiss button; pass null to hide dismiss (e.g. while downloading an update). */
  dismissLabel?: string | null;
  /** Comes back after other notices until the user answers it (an update offer). */
  standing: boolean;
}

/** The song being added right now. `index` counts from 1. */
export interface ImportProgress {
  fileName: string;
  index: number;
  total: number;
}

export interface UiState {
  panel: ActivePanel;
  notice: Notice | null;
  /** The standing notice, shown whenever no other notice is. */
  standingNotice: Notice | null;
  importing: ImportProgress | null;
  draggingFiles: boolean;
}

const initialUiState = (): UiState => ({
  panel: { type: "none" },
  notice: null,
  standingNotice: null,
  importing: null,
  draggingFiles: false,
});

export const uiStore = createStore<UiState>(initialUiState);

let noticeSeq = 1;
let noticeTimer: ReturnType<typeof setTimeout> | null = null;

function clearNoticeTimer(): void {
  if (noticeTimer !== null) {
    clearTimeout(noticeTimer);
    noticeTimer = null;
  }
}

export function openPanel(panel: ActivePanel): void {
  uiStore.setState((prev) => ({ ...prev, panel }));
}

export function closePanel(): void {
  uiStore.setState((prev) => ({ ...prev, panel: { type: "none" } }));
}

/** Closes a panel that is about the open song. Call it when that song is left. */
export function closeSessionPanels(): void {
  const { panel } = uiStore.getState();
  const isAboutSong =
    panel.type === "export" || (panel.type === "consent" && panel.request.kind === "split");
  if (isAboutSong) {
    closePanel();
  }
}

export function showNotice(
  text: string,
  options?: {
    tone?: "info" | "error";
    actionLabel?: string;
    onAction?: () => void;
    dismissLabel?: string | null;
    autoDismissMs?: number | null;
    standing?: boolean;
  },
): void {
  clearNoticeTimer();
  const tone = options?.tone ?? "info";
  const id = noticeSeq++;
  const notice: Notice = {
    id,
    tone,
    text,
    actionLabel: options?.actionLabel,
    onAction: options?.onAction,
    dismissLabel: options?.dismissLabel === undefined ? "Dismiss" : options.dismissLabel,
    standing: options?.standing ?? false,
  };
  uiStore.setState((prev) => ({
    ...prev,
    notice,
    standingNotice: notice.standing ? notice : prev.standingNotice,
  }));
  if (notice.standing) return;

  const autoMs =
    options?.autoDismissMs === undefined ? (tone === "error" ? 9000 : 7000) : options.autoDismissMs;
  if (autoMs !== null && autoMs > 0) {
    noticeTimer = setTimeout(() => {
      noticeTimer = null;
      uiStore.setState((prev) =>
        prev.notice?.id === id ? { ...prev, notice: prev.standingNotice } : prev,
      );
    }, autoMs);
  }
}

export function dismissNotice(): void {
  clearNoticeTimer();
  uiStore.setState((prev) => {
    if (!prev.notice) return prev;
    const standingNotice = prev.notice.standing ? null : prev.standingNotice;
    return { ...prev, notice: standingNotice, standingNotice };
  });
}

/** Withdraws the standing notice, for when what it offers has been taken up. */
export function clearStandingNotice(): void {
  uiStore.setState((prev) => ({
    ...prev,
    notice: prev.notice?.standing ? null : prev.notice,
    standingNotice: null,
  }));
}

/** Puts back a standing notice that was withdrawn. It shows when no other notice does. */
export function restoreStandingNotice(standingNotice: Notice | null): void {
  uiStore.setState((prev) => ({ ...prev, standingNotice }));
}

/** Shows a notice if `task` fails. For commands nothing else waits for. */
export function reportErrors(task: Promise<unknown>): void {
  task.catch((err) => {
    showNotice(formatIpcError(err), { tone: "error" });
  });
}

export function setImporting(importing: ImportProgress | null): void {
  uiStore.setState((prev) => ({ ...prev, importing }));
}

export function setDraggingFiles(draggingFiles: boolean): void {
  uiStore.setState((prev) =>
    prev.draggingFiles === draggingFiles ? prev : { ...prev, draggingFiles },
  );
}
