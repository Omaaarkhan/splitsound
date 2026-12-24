import type { ChannelState, StemId } from "../ipc/contract";
import { FADER_MIN_DB } from "./fader";
import { formatDb } from "./format";

/** One stem as it goes into the exported mix. */
export interface MixLine {
  id: StemId;
  heard: boolean;
  /** What the mixer does to the stem, or null when it is heard unchanged. */
  note: string | null;
}

function findChannel(channels: readonly ChannelState[], id: StemId): ChannelState | undefined {
  return channels.find((channel) => channel.id === id);
}

function hasSolo(channels: readonly ChannelState[]): boolean {
  return channels.some((channel) => channel.solo);
}

/**
 * What each found stem of a song adds to its mix, by the rules of the mixer: with a
 * solo only soloed stems are heard, and without one every stem that isn't muted.
 * Without channels the song isn't loaded, and all stems are mixed unchanged.
 */
export function describeMix(
  stems: readonly { id: StemId; present: boolean }[],
  channels: readonly ChannelState[],
): MixLine[] {
  const anySolo = hasSolo(channels);
  const lines: MixLine[] = [];
  for (const stem of stems) {
    if (!stem.present) continue;
    const channel = findChannel(channels, stem.id);
    if (!channel) {
      lines.push({ id: stem.id, heard: true, note: null });
    } else if (anySolo ? !channel.solo : channel.muted) {
      lines.push({ id: stem.id, heard: false, note: anySolo ? "Not soloed" : "Muted" });
    } else if (channel.gainDb <= FADER_MIN_DB) {
      lines.push({ id: stem.id, heard: false, note: "Turned all the way down" });
    } else if (channel.gainDb !== 0) {
      lines.push({ id: stem.id, heard: true, note: `${formatDb(channel.gainDb)} dB` });
    } else {
      lines.push({ id: stem.id, heard: true, note: null });
    }
  }
  return lines;
}

/** True once the user has muted, soloed or moved the fader of a stem the split found. */
export function isMixChanged(
  stems: readonly { id: StemId; present: boolean }[],
  channels: readonly ChannelState[],
): boolean {
  return describeMix(stems, channels).some((line) => line.note !== null);
}
