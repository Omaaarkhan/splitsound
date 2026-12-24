import { invoke as tauriInvoke } from "@tauri-apps/api/core";
import { listen as tauriListen } from "@tauri-apps/api/event";
import { ENABLE_MOCK, isTauriRuntime, type UnlistenFn } from "./client";
import { AUDIO_EXTENSIONS } from "../utils/stems";

interface DialogOpenOptions {
  title?: string;
  directory?: boolean;
  multiple?: boolean;
  defaultPath?: string;
  canCreateDirectories?: boolean;
  filters?: { name: string; extensions: string[] }[];
}

async function openNativeDialog(options: DialogOpenOptions): Promise<string | string[] | null> {
  return tauriInvoke<string | string[] | null>("plugin:dialog|open", { options });
}

export async function pickAudioFiles(): Promise<string[]> {
  if (isTauriRuntime()) {
    const selected = await openNativeDialog({
      title: "Choose a song",
      multiple: true,
      filters: [{ name: "Audio", extensions: [...AUDIO_EXTENSIONS] }],
    });
    if (!selected) return [];
    return Array.isArray(selected) ? selected : [selected];
  }

  return new Promise<string[]>((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.accept = AUDIO_EXTENSIONS.map((ext) => `.${ext}`).join(",");
    let settled = false;
    const finish = (files: string[]) => {
      if (settled) return;
      settled = true;
      resolve(files);
    };
    input.addEventListener("change", () => {
      const list = Array.from(input.files ?? []).map((f) => f.name);
      finish(list);
    });
    input.addEventListener("cancel", () => finish([]));
    input.click();
  });
}

export async function pickDirectory(defaultPath?: string | null): Promise<string | null> {
  if (isTauriRuntime()) {
    const selected = await openNativeDialog({
      title: "Choose export folder",
      directory: true,
      multiple: false,
      defaultPath: defaultPath ?? undefined,
    });
    if (typeof selected === "string") return selected;
    return null;
  }

  if (!ENABLE_MOCK) return null;
  const { pickMockDirectory } = await import("./mock/index");
  return pickMockDirectory(defaultPath ?? null);
}

export async function pickAnyFiles(): Promise<string[]> {
  if (isTauriRuntime()) {
    const selected = await openNativeDialog({
      title: "Add model files",
      multiple: true,
    });
    if (!selected) return [];
    return Array.isArray(selected) ? selected : [selected];
  }

  return new Promise<string[]>((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    let settled = false;
    const finish = (files: string[]) => {
      if (settled) return;
      settled = true;
      resolve(files);
    };
    input.addEventListener("change", () => {
      const list = Array.from(input.files ?? []).map((f) => f.name);
      finish(list);
    });
    input.addEventListener("cancel", () => finish([]));
    input.click();
  });
}

export interface FileDropHandlers {
  onDragEnter: () => void;
  onDragLeave: () => void;
  onDrop: (paths: string[]) => void;
}

/**
 * Stem files this window has offered to other apps. When one of them lands back on the
 * window, the user let go of a stem and is not adding a song.
 */
const draggedOutPaths = new Set<string>();

function withoutOwnFiles(paths: readonly string[]): string[] {
  return paths.filter((path) => !draggedOutPaths.has(path));
}

export async function subscribeWindowFileDrop(handlers: FileDropHandlers): Promise<UnlistenFn> {
  if (isTauriRuntime()) {
    // Only the enter and drop events say which files are being dragged.
    let hasNewFiles = false;
    const unlisteners = await Promise.all([
      tauriListen<{ paths?: string[] }>("tauri://drag-enter", (event) => {
        hasNewFiles = withoutOwnFiles(event.payload?.paths ?? []).length > 0;
        if (hasNewFiles) handlers.onDragEnter();
      }),
      tauriListen("tauri://drag-over", () => {
        if (hasNewFiles) handlers.onDragEnter();
      }),
      tauriListen("tauri://drag-leave", () => handlers.onDragLeave()),
      tauriListen<{ paths?: string[] }>("tauri://drag-drop", (event) => {
        handlers.onDragLeave();
        const paths = withoutOwnFiles(event.payload?.paths ?? []);
        if (paths.length > 0) {
          handlers.onDrop(paths);
        }
      }),
    ]);
    return () => {
      for (const unlisten of unlisteners) {
        unlisten();
      }
    };
  }

  let depth = 0;
  const hasFiles = (e: DragEvent): boolean =>
    Array.from(e.dataTransfer?.types ?? []).includes("Files");

  const onDragEnter = (e: DragEvent) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth++;
    handlers.onDragEnter();
  };
  const onDragOver = (e: DragEvent) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = "copy";
    }
  };
  const onDragLeave = (e: DragEvent) => {
    if (!hasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (depth === 0) {
      handlers.onDragLeave();
    }
  };
  const onDrop = (e: DragEvent) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    handlers.onDragLeave();
    const files = Array.from(e.dataTransfer?.files ?? []).map((f) => f.name);
    if (files.length > 0) {
      handlers.onDrop(files);
    }
  };

  window.addEventListener("dragenter", onDragEnter);
  window.addEventListener("dragover", onDragOver);
  window.addEventListener("dragleave", onDragLeave);
  window.addEventListener("drop", onDrop);

  return () => {
    window.removeEventListener("dragenter", onDragEnter);
    window.removeEventListener("dragover", onDragOver);
    window.removeEventListener("dragleave", onDragLeave);
    window.removeEventListener("drop", onDrop);
  };
}

export async function startNativeStemDrag(paths: string[], iconDataUrl?: string): Promise<void> {
  if (!isTauriRuntime() || paths.length === 0) return;
  for (const path of paths) {
    draggedOutPaths.add(path);
  }
  try {
    const { startDrag } = await import("@crabnebula/tauri-plugin-drag");
    const fallbackIcon =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    await startDrag({ item: paths, icon: iconDataUrl || fallbackIcon, mode: "copy" });
  } catch {
    // Ignore native drag cancellation or unsupported host errors
  }
}
