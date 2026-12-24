import { afterEach, describe, expect, it, vi } from "vitest";
import {
  computeFirstRunDownloadBytes,
  computeModelDownloadFraction,
  formatBytes,
  formatDb,
  formatDurationEstimate,
  formatElapsed,
  formatEta,
  formatImportedModelsNotice,
  formatImportFailures,
  formatModelMeta,
  formatSessionDate,
  formatTime,
  formatTimeTenths,
  getScanModels,
  joinNames,
  rulerTickInterval,
  shortName,
} from "../src/utils/format";
import { createInitialModels } from "../src/ipc/mock/fixtures";
import { dbToFaderFraction, faderFractionToDb, snapDb } from "../src/utils/fader";
import {
  decodePeaks,
  decodeSessionPeaksBinary,
  encodePeaks,
  isDecodedPeaks,
  nextCutFraction,
  subscribePixelRatio,
} from "../src/utils/waveform";
import { AUDIO_EXTENSIONS, clippedStemNames, sortStemsForDisplay } from "../src/utils/stems";
import { COPY, formatBackendMessage, formatIpcError } from "../src/utils/errors";

describe("formatters", () => {
  it("formats time and tenths with tabular stability", () => {
    expect(formatTime(0)).toBe("0:00");
    expect(formatTime(84.3)).toBe("1:24");
    expect(formatTime(231)).toBe("3:51");
    expect(formatTimeTenths(0)).toBe("0:00.0");
    expect(formatTimeTenths(84.3)).toBe("1:24.3");
    expect(formatTimeTenths(-5)).toBe("0:00.0");
  });

  it("formats decibels cleanly", () => {
    expect(formatDb(0)).toBe("0.0");
    expect(formatDb(-4.5)).toBe("-4.5");
    expect(formatDb(2)).toBe("+2.0");
    expect(formatDb(-60)).toBe("-60");
  });

  it("formats byte sizes, elapsed seconds, estimates, and dates", () => {
    expect(formatBytes(57_671_680)).toBe("55 MB");
    expect(formatBytes(41_943_040)).toBe("40 MB");
    expect(formatBytes(2_147_483_648)).toBe("2.0 GB");
    expect(formatElapsed(48)).toBe("48 s");
    expect(formatElapsed(120)).toBe("2 m");
    expect(formatElapsed(198)).toBe("3 m 18 s");
    expect(formatDurationEstimate(41, "fast")).toBe("About 40 seconds");
    expect(formatDurationEstimate(235, "best")).toBe("About 4 minutes, cleaner result");
    expect(formatDurationEstimate(520, "studio")).toBe("About 9 minutes, cleanest vocals");
    expect(formatEta(null)).toBe("Estimating time left");
    expect(formatEta(58)).toBe("About a minute left");
    expect(rulerTickInterval(231)).toBe(30);
    expect(rulerTickInterval(40)).toBe(5);
  });

  it("formats model metadata without middle dots, import notices, and first-run scan size", () => {
    const models = createInitialModels();
    const small = models.find((m) => m.id === "scnet_small")!;
    const demucs = models.find((m) => m.id === "htdemucs_6s")!;
    expect(formatModelMeta(small)).toBe("21 MB, from GitHub, MIT licence");
    expect(formatModelMeta(demucs)).toBe("55 MB, from Meta, research use (CC BY-NC)");
    expect(formatModelMeta(small)).not.toContain("·");

    expect(formatImportedModelsNotice(0)).toBe("None of those files is a SplitSound model.");
    expect(formatImportedModelsNotice(1)).toBe("Added 1 model");
    expect(formatImportedModelsNotice(2)).toBe("Added 2 models");

    // Recognises both mock "tagger" and real engine "efficientat_mn10_as" plus "scnet_small"
    const realIds = models.map((m) =>
      m.id === "tagger" ? { ...m, id: "efficientat_mn10_as", name: "Instrument tagger" } : m,
    );
    expect(getScanModels(realIds).map((m) => m.id)).toEqual(["scnet_small", "efficientat_mn10_as"]);

    // When all models are uninstalled, scnet_small (20 MB) + detector (19 MB) = 39 MB
    const noneInstalled = models.map((m) => ({ ...m, installed: false }));
    expect(formatBytes(computeFirstRunDownloadBytes(noneInstalled))).toBe("39 MB");
    expect(computeFirstRunDownloadBytes(models)).toBe(0);

    // Overall progress across two scan models (sequentially downloading)
    const downloading = noneInstalled.map((m) =>
      m.id === "scnet_small" ? { ...m, downloadProgress: 0.78 } : m,
    );
    const frac = computeModelDownloadFraction(downloading, {}, new Set(["scnet_small", "tagger"]));
    expect(Math.round((frac ?? 0) * 100)).toBe(40);
  });

  it("shows the backend's own message, and fuller wording for its general ones", () => {
    // Something specific is shown as it is, as a sentence.
    expect(formatIpcError({ code: "decode_failed", message: "This file has no audio in it" })).toBe(
      "This file has no audio in it.",
    );
    expect(
      formatIpcError({ code: "model_download_failed", message: "The server answered 503." }),
    ).toBe("The server answered 503.");

    // The general messages, with or without a full stop, get the interface's wording.
    expect(
      formatIpcError({
        code: "unsupported_format",
        message: "SplitSound cannot read this kind of file",
      }),
    ).toBe(COPY.unsupportedFile);
    expect(formatBackendMessage("There is not enough free disk space.")).toBe(COPY.diskFull);
    expect(formatBackendMessage("There is not enough memory to finish this")).toBe(
      COPY.notEnoughMemory,
    );

    // An empty message falls back to what the code means.
    expect(formatIpcError({ code: "disk_full", message: "" })).toBe(COPY.diskFull);
    expect(formatIpcError({ code: "decode_failed", message: " " })).toBe(COPY.damagedFile);
    expect(formatIpcError({ code: "internal", message: "" })).toBe("Something went wrong.");
    expect(formatIpcError({ code: "audio_device", message: "raw" })).toBe(COPY.noAudioDevice);
  });

  it("only blames the connection when the backend says it is offline", () => {
    expect(formatIpcError({ code: "offline", message: "raw" })).toContain("connection");
    expect(formatIpcError({ code: "model_download_failed", message: "" })).toBe(
      COPY.modelDownloadFailed,
    );
    expect(COPY.modelDownloadFailed).not.toContain("connection");
  });

  it("never calls something else that was cancelled a split", () => {
    expect(formatIpcError({ code: "cancelled", message: "raw" })).toBe("Cancelled.");
  });

  it("lists files that couldn't be added by name, up to three", () => {
    const failure = (fileName: string) => ({ fileName, message: "It is damaged." });
    expect(formatImportFailures([failure("a.mp3")])).toBe("a.mp3: It is damaged.");
    expect(formatImportFailures(["a", "b", "c", "d", "e"].map(failure))).toBe(
      "a: It is damaged. b: It is damaged. c: It is damaged. 2 more couldn't be added.",
    );
  });

  it("shortens long titles and joins names for sentences", () => {
    expect(shortName("Golden Hour")).toBe("Golden Hour");
    const short = shortName("x".repeat(300));
    expect(short.length).toBe(60);
    expect(short.endsWith("\u2026")).toBe(true);
    expect(joinNames(["Drums"])).toBe("Drums");
    expect(joinNames(["Vocals", "Drums", "Bass"])).toBe("Vocals, Drums and Bass");
  });

  it("keeps ruler labels readable for songs of any length", () => {
    for (const minutes of [1, 4, 12, 20, 45, 90, 150, 300, 600]) {
      const durationSec = minutes * 60;
      expect(durationSec / rulerTickInterval(durationSec)).toBeLessThanOrEqual(16);
    }
  });
});

describe("dates in the library", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("counts days on the user's own calendar", () => {
    for (const zone of ["UTC", "America/Los_Angeles", "Asia/Tokyo"]) {
      vi.stubEnv("TZ", zone);
      const now = new Date(2026, 10, 19, 23, 30).getTime();
      const dateAt = (...local: [number, number, number, number, number]) =>
        formatSessionDate(new Date(...local).toISOString(), now);

      expect(dateAt(2026, 10, 19, 0, 30)).toBe("Today");
      expect(dateAt(2026, 10, 18, 23, 59)).toBe("Yesterday");
      expect(dateAt(2026, 10, 14, 0, 5)).toBe("Nov 14");
      expect(dateAt(2025, 11, 31, 23, 30)).toBe("Dec 31, 2025");
    }
  });

  it("calls the day before a change of clocks yesterday", () => {
    vi.stubEnv("TZ", "America/Los_Angeles");
    // Clocks go forward in the night to 8 March 2026, so that day has 23 hours.
    const now = new Date(2026, 2, 9, 0, 10).getTime();
    expect(formatSessionDate(new Date(2026, 2, 8, 0, 5).toISOString(), now)).toBe("Yesterday");
  });
});

describe("export and waveform rules", () => {
  it("names the chosen stems a format would clip", () => {
    const stems = [
      { id: "vocals" as const, peakDb: 1.2 },
      { id: "drums" as const, peakDb: 0.1 },
      { id: "bass" as const, peakDb: 0 },
    ];
    const all = new Set(stems.map((s) => s.id));
    expect(clippedStemNames(stems, all, "wav24")).toEqual(["Vocals", "Drums"]);
    expect(clippedStemNames(stems, new Set(["drums" as const]), "mp3")).toEqual(["Drums"]);
    expect(clippedStemNames(stems, all, "wav32f")).toEqual([]);
  });

  it("accepts every file type the app is registered to open", () => {
    expect(AUDIO_EXTENSIONS).toEqual(expect.arrayContaining(["wave", "aifc", "oga"]));
  });

  it("moves the splitting cut straight to its place when nothing should animate", () => {
    expect(nextCutFraction(0.2, 0.6, false)).toBe(0.6);
    const glided = nextCutFraction(0.2, 0.6, true);
    expect(glided).toBeGreaterThan(0.2);
    expect(glided).toBeLessThan(0.6);
    expect(nextCutFraction(0.5999, 0.6, true)).toBe(0.6);
  });

  it("notices every change of the pixel ratio until it is told to stop", () => {
    const queries: { media: string; listeners: Set<() => void> }[] = [];
    const fakeWindow = {
      devicePixelRatio: 1,
      matchMedia: (media: string) => {
        const listeners = new Set<() => void>();
        queries.push({ media, listeners });
        return {
          addEventListener: (_type: string, listener: () => void) => listeners.add(listener),
          removeEventListener: (_type: string, listener: () => void) => listeners.delete(listener),
        };
      },
    };
    vi.stubGlobal("window", fakeWindow);
    const moveToScreen = (ratio: number) => {
      fakeWindow.devicePixelRatio = ratio;
      for (const listener of [...queries[queries.length - 1].listeners]) listener();
    };

    let changes = 0;
    const unsubscribe = subscribePixelRatio(() => changes++);
    moveToScreen(2);
    moveToScreen(1.5);
    expect(changes).toBe(2);
    expect(queries[queries.length - 1].media).toBe("(resolution: 1.5dppx)");

    unsubscribe();
    moveToScreen(1);
    expect(changes).toBe(2);
    vi.unstubAllGlobals();
  });
});

describe("fader taper and peaks encoding", () => {
  it("maps 0 dB near 68%, -4.5 dB near 55%, +2 dB near 74% and round-trips", () => {
    expect(dbToFaderFraction(0)).toBeCloseTo(0.68, 2);
    expect(dbToFaderFraction(-4.5)).toBeCloseTo(0.545, 2);
    expect(dbToFaderFraction(2)).toBeCloseTo(0.744, 2);
    expect(faderFractionToDb(dbToFaderFraction(0))).toBe(0);
    expect(faderFractionToDb(dbToFaderFraction(-4.5))).toBe(-4.5);
    expect(faderFractionToDb(dbToFaderFraction(2))).toBe(2);
    expect(snapDb(1.3)).toBe(1.5);
  });

  it("encodes and decodes signed byte waveform peaks", () => {
    const min = new Float32Array([-0.5, -1, 0, -0.25]);
    const max = new Float32Array([0.5, 1, 0, 0.75]);
    const encoded = encodePeaks(min, max);
    const decoded = decodePeaks(encoded);
    expect(isDecodedPeaks(encoded)).toBe(false);
    expect(isDecodedPeaks(decoded)).toBe(true);
    expect(decoded.buckets).toBe(4);
    expect(decoded.min[1]).toBeCloseTo(-1, 2);
    expect(decoded.max[1]).toBeCloseTo(1, 2);
    expect(decoded.max[3]).toBeCloseTo(0.75, 1);

    const enc = new TextEncoder();
    const id = enc.encode("vocals");
    const raw = Uint8Array.from(atob(encoded.data), (c) => c.charCodeAt(0));
    const packet = new Uint8Array(1 + 1 + id.length + 4 + raw.length);
    const dv = new DataView(packet.buffer);
    packet[0] = 1;
    packet[1] = id.length;
    packet.set(id, 2);
    dv.setUint32(2 + id.length, encoded.buckets, true);
    packet.set(raw, 2 + id.length + 4);

    const parsed = decodeSessionPeaksBinary(packet.buffer);
    expect(parsed.vocals?.buckets).toBe(4);
    expect(parsed.vocals?.min[1]).toBeCloseTo(-1, 2);
    expect(parsed.vocals?.max[3]).toBeCloseTo(0.75, 1);
  });

  it("places absent stems at the bottom while preserving canonical order", () => {
    const sorted = sortStemsForDisplay([
      { id: "other", present: true },
      { id: "piano", present: false },
      { id: "vocals", present: true },
      { id: "drums", present: true },
    ]);
    expect(sorted.map((s) => s.id)).toEqual(["vocals", "drums", "other", "piano"]);
  });
});
