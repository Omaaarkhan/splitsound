import { describe, expect, it } from "vitest";
import type { ChannelState, StemId } from "../src/ipc/contract";
import { describeMix, isMixChanged } from "../src/utils/mix";

const STEMS: { id: StemId; present: boolean }[] = [
  { id: "vocals", present: true },
  { id: "drums", present: true },
  { id: "piano", present: false },
];

function channel(id: StemId, changes: Partial<ChannelState> = {}): ChannelState {
  return { id, gainDb: 0, muted: false, solo: false, ...changes };
}

describe("the mix that gets exported", () => {
  it("leaves muted vocals out and keeps the rest", () => {
    const channels = [channel("vocals", { muted: true }), channel("drums")];
    expect(describeMix(STEMS, channels)).toEqual([
      { id: "vocals", heard: false, note: "Muted" },
      { id: "drums", heard: true, note: null },
    ]);
  });

  it("holds only soloed stems while there is a solo, even muted ones", () => {
    const channels = [channel("vocals"), channel("drums", { solo: true, muted: true })];
    expect(describeMix(STEMS, channels)).toEqual([
      { id: "vocals", heard: false, note: "Not soloed" },
      { id: "drums", heard: true, note: null },
    ]);
  });

  it("names moved faders and treats the bottom one as silence", () => {
    const channels = [channel("vocals", { gainDb: -60 }), channel("drums", { gainDb: -4.5 })];
    expect(describeMix(STEMS, channels)).toEqual([
      { id: "vocals", heard: false, note: "Turned all the way down" },
      { id: "drums", heard: true, note: "-4.5 dB" },
    ]);
  });

  it("holds every found stem unchanged while the song isn't loaded", () => {
    const lines = describeMix(STEMS, []);
    expect(lines.map((line) => line.id)).toEqual(["vocals", "drums"]);
    expect(lines.every((line) => line.heard)).toBe(true);
  });

  it("does not count the muting of stems that were never found as a change", () => {
    const untouched = [channel("vocals"), channel("drums"), channel("piano", { muted: true })];
    expect(isMixChanged(STEMS, untouched)).toBe(false);
    const muted = [channel("vocals", { muted: true }), channel("drums"), channel("piano")];
    expect(isMixChanged(STEMS, muted)).toBe(true);
  });
});
