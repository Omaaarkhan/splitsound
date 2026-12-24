import { describe, expect, it } from "vitest";
import {
  nextOptionIndex,
  resolveShortcut,
  type KeyPress,
  type ShortcutContext,
} from "../src/utils/shortcuts";

function press(key: string, over: Partial<KeyPress> = {}): KeyPress {
  return {
    key,
    code: key,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    repeat: false,
    ...over,
  };
}

const SPACE = press(" ", { code: "Space" });

const stems: ShortcutContext = {
  panelOpen: false,
  songOpen: true,
  stemsShown: true,
  editing: false,
  targetUsesArrows: false,
  targetUsesSpace: false,
};

describe("keyboard shortcuts", () => {
  it("plays, seeks, solos and mutes in the stems view", () => {
    expect(resolveShortcut(SPACE, stems)).toEqual({ type: "toggle-playback" });
    expect(resolveShortcut(press("ArrowLeft"), stems)).toEqual({ type: "seek-by", deltaSec: -5 });
    expect(resolveShortcut(press("ArrowRight"), stems)).toEqual({ type: "seek-by", deltaSec: 5 });
    expect(resolveShortcut(press("Home"), stems)).toEqual({ type: "seek-to-start" });
    expect(resolveShortcut(press("2", { code: "Digit2" }), stems)).toEqual({
      type: "solo",
      lane: 2,
    });
    expect(resolveShortcut(press("@", { code: "Digit2", shiftKey: true }), stems)).toEqual({
      type: "mute",
      lane: 2,
    });
  });

  it("leaves arrows, Home and Space alone when a modifier is held", () => {
    for (const modifier of ["ctrlKey", "metaKey", "altKey"] as const) {
      for (const key of [press("ArrowLeft"), press("ArrowRight"), press("Home"), SPACE]) {
        expect(resolveShortcut({ ...key, [modifier]: true }, stems)).toBeNull();
      }
    }
  });

  it("presses a button with Space only when the keyboard put the focus there", () => {
    expect(resolveShortcut(SPACE, { ...stems, targetUsesSpace: true })).toBeNull();
    expect(resolveShortcut(SPACE, stems)).toEqual({ type: "toggle-playback" });
  });

  it("doesn't act again while a key is held", () => {
    expect(resolveShortcut({ ...SPACE, repeat: true }, stems)).toEqual({ type: "swallow" });
    expect(resolveShortcut(press("1", { code: "Digit1", repeat: true }), stems)).toEqual({
      type: "swallow",
    });
    // Holding an arrow keeps moving.
    expect(resolveShortcut(press("ArrowRight", { repeat: true }), stems)?.type).toBe("seek-by");
  });

  it("lets faders keep the arrow keys but not the digits", () => {
    const onFader = { ...stems, targetUsesArrows: true };
    expect(resolveShortcut(press("ArrowLeft"), onFader)).toBeNull();
    expect(resolveShortcut(press("Home"), onFader)).toBeNull();
    expect(resolveShortcut(press("3", { code: "Digit3" }), onFader)?.type).toBe("solo");
  });

  it("keeps stem shortcuts to the stems view", () => {
    const choosing = { ...stems, stemsShown: false };
    expect(resolveShortcut(press("1", { code: "Digit1" }), choosing)).toBeNull();
    expect(resolveShortcut(press("e", { metaKey: true }), choosing)).toBeNull();
    expect(resolveShortcut(press("e", { metaKey: true }), stems)).toEqual({ type: "open-export" });
    expect(resolveShortcut(SPACE, choosing)?.type).toBe("toggle-playback");
  });

  it("stays quiet behind a panel, while typing and with no song open", () => {
    expect(resolveShortcut(SPACE, { ...stems, panelOpen: true })).toBeNull();
    expect(resolveShortcut(SPACE, { ...stems, editing: true })).toBeNull();
    expect(resolveShortcut(SPACE, { ...stems, songOpen: false })).toBeNull();
  });
});

describe("option groups", () => {
  it("moves with the arrow keys and goes round at the ends", () => {
    expect(nextOptionIndex("ArrowDown", 0, 3)).toBe(1);
    expect(nextOptionIndex("ArrowRight", 2, 3)).toBe(0);
    expect(nextOptionIndex("ArrowUp", 0, 3)).toBe(2);
    expect(nextOptionIndex("Home", 2, 3)).toBe(0);
    expect(nextOptionIndex("End", 0, 3)).toBe(2);
    expect(nextOptionIndex("a", 0, 3)).toBeNull();
    expect(nextOptionIndex("ArrowDown", 0, 0)).toBeNull();
  });
});
