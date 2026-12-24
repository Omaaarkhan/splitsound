/** What a key press means, before anything is done about it. */
export type Shortcut =
  | { type: "choose-file" }
  | { type: "open-settings" }
  | { type: "open-export" }
  | { type: "toggle-playback" }
  | { type: "seek-by"; deltaSec: number }
  | { type: "seek-to-start" }
  | { type: "solo"; lane: number }
  | { type: "mute"; lane: number }
  /** One of the app's keys held down. It must neither act again nor reach the browser. */
  | { type: "swallow" };

export interface KeyPress {
  key: string;
  code: string;
  shiftKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  repeat: boolean;
}

export interface ShortcutContext {
  panelOpen: boolean;
  /** A song is open, so there is something to play. */
  songOpen: boolean;
  /** The stem lanes are on screen. */
  stemsShown: boolean;
  /** The key press landed in a text field, a checkbox or the like. */
  editing: boolean;
  /** The focused control uses the arrow keys and Home itself (faders, option groups, lists). */
  targetUsesArrows: boolean;
  /**
   * The focused control was reached with the keyboard and Space presses it. A button
   * that merely kept the focus after a mouse click doesn't count: Windows leaves the
   * focus there, and Space has to play and pause all the same.
   */
  targetUsesSpace: boolean;
}

const SEEK_STEP_SEC = 5;

export function resolveShortcut(press: KeyPress, context: ShortcutContext): Shortcut | null {
  const mod = press.metaKey || press.ctrlKey;

  if (mod) {
    switch (press.key.toLowerCase()) {
      case "o":
        return press.repeat ? { type: "swallow" } : { type: "choose-file" };
      case ",":
        return { type: "open-settings" };
      case "e":
        return context.stemsShown ? { type: "open-export" } : null;
    }
  }

  if (mod || press.altKey) return null;
  if (context.panelOpen || context.editing || !context.songOpen) return null;

  if (press.code === "Space") {
    if (context.targetUsesSpace) return null;
    return press.repeat ? { type: "swallow" } : { type: "toggle-playback" };
  }

  if (!context.targetUsesArrows) {
    switch (press.key) {
      case "ArrowLeft":
        return { type: "seek-by", deltaSec: -SEEK_STEP_SEC };
      case "ArrowRight":
        return { type: "seek-by", deltaSec: SEEK_STEP_SEC };
      case "Home":
        return { type: "seek-to-start" };
    }
  }

  const digit = /^Digit([1-6])$/.exec(press.code);
  if (digit && context.stemsShown) {
    if (press.repeat) return { type: "swallow" };
    return { type: press.shiftKey ? "mute" : "solo", lane: Number(digit[1]) };
  }

  return null;
}

/**
 * The option an arrow key moves to in a group of `count` options, going round at the
 * ends, or null when the key does nothing there.
 */
export function nextOptionIndex(key: string, current: number, count: number): number | null {
  if (count === 0) return null;
  switch (key) {
    case "ArrowRight":
    case "ArrowDown":
      return (current + 1) % count;
    case "ArrowLeft":
    case "ArrowUp":
      return current <= 0 ? count - 1 : current - 1;
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return null;
  }
}
