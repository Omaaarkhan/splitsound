import type { ExportOptions } from "../ipc/contract";
import { invoke } from "../ipc/client";
import { COPY, formatIpcError, isCancelledError } from "../utils/errors";
import { countFiles } from "../utils/format";
import { createStore } from "./createStore";
import { sessionStore } from "./sessionStore";
import { updateSettings } from "./settingsStore";
import { closePanel, reportErrors, showNotice, uiStore } from "./uiStore";

export interface ExportState {
  /** The export under way. It carries on if its panel is closed. */
  running: { sessionId: string; cancelling: boolean } | null;
}

export const exportStore = createStore<ExportState>(() => ({ running: null }));

/** Closes the export panel, but only if it is still the one this export was started from. */
function closeExportPanel(sessionId: string): void {
  const isOpen = uiStore.getState().panel.type === "export";
  if (isOpen && sessionStore.getState().current?.id === sessionId) {
    closePanel();
  }
}

export async function startExport(sessionId: string, options: ExportOptions): Promise<void> {
  if (exportStore.getState().running) return;
  exportStore.setState({ running: { sessionId, cancelling: false } });

  let files: string[];
  let destinationDir: string;
  try {
    const result = await invoke("export_stems", { sessionId, options });
    files = result.files;
    destinationDir = result.destinationDir;
  } catch (err) {
    exportStore.setState({ running: null });
    if (isCancelledError(err)) {
      closeExportPanel(sessionId);
      showNotice(COPY.exportCancelled);
    } else {
      // The panel stays open, so another folder or format can be tried.
      showNotice(formatIpcError(err), { tone: "error" });
    }
    return;
  }

  // The files are written, so nothing below may turn this into a failure.
  const remembered = await updateSettings({
    exportFormat: options.format,
    exportDir: options.destinationDir,
  }).then(
    () => true,
    () => false,
  );
  exportStore.setState({ running: null });
  closeExportPanel(sessionId);

  let text = `Exported ${countFiles(files.length)}`;
  if (!remembered) {
    text += ". The folder and format couldn't be remembered for next time.";
  }
  showNotice(text, {
    actionLabel: "Show in folder",
    onAction: () => {
      // Revealing selects the item inside its folder, so it has to be one of the files.
      reportErrors(invoke("reveal_path", { path: files[0] ?? destinationDir }));
    },
  });
}

/** Asks the running export to stop. `startExport` reports it once it has. */
export async function cancelExport(): Promise<void> {
  const { running } = exportStore.getState();
  if (!running || running.cancelling) return;
  exportStore.setState({ running: { ...running, cancelling: true } });
  try {
    await invoke("cancel_export");
  } catch (err) {
    exportStore.setState((prev) =>
      prev.running ? { running: { ...prev.running, cancelling: false } } : prev,
    );
    showNotice(formatIpcError(err), { tone: "error" });
  }
}
