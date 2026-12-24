import type { IpcError } from "../ipc/contract";

export const COPY = {
  unsupportedFile:
    "SplitSound can't read this file. It opens MP3, WAV, FLAC, Opus, OGG, M4A and AIFF.",
  damagedFile: "This file is damaged or incomplete, so it couldn't be opened.",
  /** For any failure whose reason is not known: it must not blame the connection. */
  modelDownloadFailed: "The model couldn't be downloaded. Try again.",
  modelDownloadOffline: "The model couldn't be downloaded. Check your connection and try again.",
  updateOffline: "Couldn't reach the update server. Check your connection and try again.",
  notEnoughMemory:
    "This song needs more memory than is free right now. Close other apps and try again.",
  diskFull: "There isn't enough free disk space. Free some up and try again.",
  noAudioDevice:
    "No audio output was found, so nothing can be played. Splitting and exporting still work.",
  cancelled: "Cancelled.",
  splitCancelled: "Split cancelled.",
  exportCancelled: "Export cancelled.",
  confirmRemove:
    "Remove this song and its stems from the library? The original file is not touched.",
  confirmClearLibrary:
    "Remove every song and its stems from the library? Your original files are not touched.",
  confirmUpdate:
    "SplitSound is still splitting a song or exporting. Updating now stops that work, and you would have to start it again.",
} as const;

const SOMETHING_WENT_WRONG = "Something went wrong.";

/**
 * Messages the engine uses when it has nothing specific to say, and the fuller
 * wording the interface shows instead. Every other message is shown as it comes.
 */
const FULLER_WORDING: Readonly<Record<string, string>> = {
  "SplitSound cannot read this kind of file": COPY.unsupportedFile,
  "This file is damaged and could not be read": COPY.damagedFile,
  "This file is damaged or incomplete and could not be read": COPY.damagedFile,
  "SplitSound could not reach the internet to download a model": COPY.modelDownloadOffline,
  "The model download did not complete correctly. Please try again": COPY.modelDownloadFailed,
  "There is not enough memory to finish this": COPY.notEnoughMemory,
  "There is not enough free disk space": COPY.diskFull,
};

/** Turns a message from the backend into a sentence to show, with `fallback` for an empty one. */
export function formatBackendMessage(
  message: string | null | undefined,
  fallback: string = SOMETHING_WENT_WRONG,
): string {
  const text = (message ?? "").trim();
  if (text === "") return fallback;
  const fuller = FULLER_WORDING[text.replace(/\.$/, "")];
  if (fuller) return fuller;
  return /[.!?\u2026]$/.test(text) ? text : `${text}.`;
}

export function isIpcError(err: unknown): err is IpcError {
  return (
    typeof err === "object" &&
    err !== null &&
    "code" in err &&
    "message" in err &&
    typeof (err as { code: unknown }).code === "string" &&
    typeof (err as { message: unknown }).message === "string"
  );
}

export function isCancelledError(err: unknown): boolean {
  return isIpcError(err) && err.code === "cancelled";
}

/** What to show when the backend gives a code but an empty message. */
function fallbackForCode(code: IpcError["code"]): string {
  switch (code) {
    case "unsupported_format":
      return COPY.unsupportedFile;
    case "decode_failed":
      return COPY.damagedFile;
    case "model_download_failed":
      return COPY.modelDownloadFailed;
    case "out_of_memory":
      return COPY.notEnoughMemory;
    case "disk_full":
      return COPY.diskFull;
    default:
      return SOMETHING_WENT_WRONG;
  }
}

export function formatIpcError(err: unknown): string {
  if (isIpcError(err)) {
    switch (err.code) {
      case "offline":
        return COPY.modelDownloadOffline;
      case "audio_device":
        return COPY.noAudioDevice;
      case "cancelled":
        return COPY.cancelled;
      default:
        return formatBackendMessage(err.message, fallbackForCode(err.code));
    }
  }
  if (err instanceof Error) {
    return formatBackendMessage(err.message);
  }
  return SOMETHING_WENT_WRONG;
}
