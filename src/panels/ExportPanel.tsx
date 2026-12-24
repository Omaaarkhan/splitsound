import { useMemo, useState } from "react";
import type { ExportFormat, Session, StemId } from "../ipc/contract";
import { pickDirectory } from "../ipc/platform";
import { useShallowStore, useStore } from "../stores/createStore";
import { cancelExport, exportStore, startExport } from "../stores/exportStore";
import { playbackStore } from "../stores/playbackStore";
import { settingsStore } from "../stores/settingsStore";
import { reportErrors } from "../stores/uiStore";
import { FADER_MIN_DB } from "../utils/fader";
import { countFiles, formatDb, joinNames } from "../utils/format";
import { describeMix, isMixChanged } from "../utils/mix";
import { clippedStemNames, EXPORT_FORMATS, sortStemsForDisplay } from "../utils/stems";
import { Checkbox } from "../components/primitives/Checkbox";
import { DialogPanel } from "../components/primitives/DialogPanel";
import { RadioGroup } from "../components/primitives/RadioGroup";
import { SelectMenu } from "../components/primitives/SelectMenu";
import { TapeLabel } from "../components/primitives/TapeLabel";
import { tip } from "../components/primitives/Tooltip";
import "./ExportPanel.css";

type ExportContent = "mix" | "stems";

const EXPORT_CONTENTS: readonly { value: ExportContent; label: string; detail: string }[] = [
  {
    value: "mix",
    label: "What you hear",
    detail: "One file with your mutes, solos and levels. Mute the vocals to get an instrumental.",
  },
  {
    value: "stems",
    label: "Separate stems",
    detail: "One file for each stem, at its original level.",
  },
];

interface ExportPanelProps {
  session: Session;
  onClose: () => void;
}

export function ExportPanel({ session, onClose }: ExportPanelProps) {
  const { settings, appInfo } = useStore(settingsStore);
  const { running } = useStore(exportStore);
  const { loadedSessionId, loadedChannels, loadedMasterDb, source } = useShallowStore(
    playbackStore,
    (s) => ({
      loadedSessionId: s.playback.sessionId,
      loadedChannels: s.playback.channels,
      loadedMasterDb: s.playback.masterGainDb,
      source: s.playback.source,
    }),
  );
  const isLoaded = loadedSessionId === session.id;
  const channels = isLoaded ? loadedChannels : [];
  const masterDb = isLoaded ? loadedMasterDb : 0;
  const orderedStems = useMemo(() => sortStemsForDisplay(session.stems), [session.stems]);

  // Someone who has just muted or soloed something most likely wants that mix.
  const [content, setContent] = useState<ExportContent>(() =>
    isMixChanged(orderedStems, channels) ? "mix" : "stems",
  );
  const [selected, setSelected] = useState<Set<StemId>>(
    () => new Set(orderedStems.filter((s) => s.present).map((s) => s.id)),
  );
  const [format, setFormat] = useState<ExportFormat>(settings.exportFormat);
  const [includeMixdown, setIncludeMixdown] = useState(false);
  const [chosenDir, setChosenDir] = useState<string | null>(null);

  // Null when the computer has no music folder and none was chosen before.
  const destinationDir = chosenDir ?? settings.exportDir ?? appInfo.defaultExportDir;
  const exporting = running?.sessionId === session.id;
  const cancelling = exporting && running.cancelling;
  const otherSongExporting = running !== null && !exporting;
  const exportsMix = content === "mix";
  const mixLines = describeMix(orderedStems, channels);
  const isMasterDown = masterDb <= FADER_MIN_DB;
  const isMixSilent = isMasterDown || !mixLines.some((line) => line.heard);
  const clippedNames = exportsMix ? [] : clippedStemNames(orderedStems, selected, format);
  const addsMixFile = includeMixdown && selected.size > 0;
  const fileCount = selected.size + (addsMixFile ? 1 : 0);
  const hasContent = exportsMix ? !isMixSilent : fileCount > 0;

  const toggleStem = (id: StemId, checked: boolean) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (checked) next.add(id);
      else next.delete(id);
      return next;
    });
  };

  const handleChangeDir = async () => {
    const picked = await pickDirectory(destinationDir);
    if (picked) {
      setChosenDir(picked);
    }
  };

  const handleExport = () => {
    if (!hasContent || destinationDir === null) return;
    if (exportsMix) {
      // Without chosen stems the mix holds all of them, as the mixer has them now.
      void startExport(session.id, { stemIds: [], format, destinationDir, includeMixdown: true });
      return;
    }
    const stemIds = orderedStems.filter((s) => selected.has(s.id)).map((s) => s.id);
    void startExport(session.id, { stemIds, format, destinationDir, includeMixdown: addsMixFile });
  };

  const handleCancel = () => {
    if (exporting) {
      void cancelExport();
    } else {
      onClose();
    }
  };

  let exportLabel = "Export";
  if (exporting) exportLabel = "Exporting";
  else if (exportsMix) exportLabel = "Export the mix";
  else if (fileCount > 0) exportLabel = `Export ${countFiles(fileCount)}`;

  return (
    <DialogPanel
      title="Export"
      onClose={handleCancel}
      closeOnBackdrop={!exporting}
      footer={
        <>
          <button
            type="button"
            className="console-key"
            disabled={cancelling}
            onClick={handleCancel}
          >
            {cancelling ? "Cancelling" : "Cancel"}
          </button>
          <button
            type="button"
            className="primary-btn"
            disabled={!hasContent || destinationDir === null || running !== null}
            onClick={handleExport}
          >
            {exportLabel}
          </button>
        </>
      }
    >
      <div className="export-form">
        <RadioGroup className="export-content" label="What to export">
          {EXPORT_CONTENTS.map(({ value, label, detail }) => {
            const active = content === value;
            return (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={active}
                tabIndex={active ? 0 : -1}
                className={active ? "console-key console-key--selected" : "console-key"}
                onClick={() => setContent(value)}
                {...tip(label, { detail, placement: "bottom" })}
              >
                {label}
              </button>
            );
          })}
        </RadioGroup>

        {exportsMix ? (
          <div className="export-group">
            <span className="export-group__label">In the mix</span>
            <ul className="export-stems">
              {mixLines.map((line) => (
                <li key={line.id} className="export-stem-row">
                  <TapeLabel stemId={line.id} size={line.heard ? "compact" : "absent"} />
                  {line.note !== null ? (
                    <span className="export-stem-row__note">{line.note}</span>
                  ) : null}
                </li>
              ))}
            </ul>
            {isMixSilent ? (
              <p className="export-note" role="status">
                {isMasterDown
                  ? "The master level is all the way down, so there is no mix to export. Turn it up first."
                  : "Nothing can be heard, so there is no mix to export. Unmute a stem first."}
              </p>
            ) : null}
            {!isMixSilent && masterDb !== 0 ? (
              <p className="export-note">
                The master level, {formatDb(masterDb)} dB, applies to the whole file.
              </p>
            ) : null}
            {source === "original" && isLoaded ? (
              <p className="export-note">
                You are hearing the original song. This exports your stems, not the original.
              </p>
            ) : null}
          </div>
        ) : (
          <div className="export-group">
            <span className="export-group__label">Stems</span>
            <ul className="export-stems">
              {orderedStems.map((stem) => {
                const checked = selected.has(stem.id);
                return (
                  <li key={stem.id} className="export-stem-row">
                    <Checkbox checked={checked} onChange={(next) => toggleStem(stem.id, next)}>
                      <TapeLabel stemId={stem.id} size={stem.present ? "compact" : "absent"} />
                    </Checkbox>
                    {!stem.present ? (
                      <span className="export-stem-row__note">None heard in this song</span>
                    ) : null}
                  </li>
                );
              })}
            </ul>
            {selected.size > 0 ? (
              <Checkbox checked={includeMixdown} onChange={setIncludeMixdown}>
                Also export one file with these stems mixed at the current levels
              </Checkbox>
            ) : null}
          </div>
        )}

        <div className="export-row">
          <span
            className="export-group__label"
            {...tip("Audio format", {
              detail: "WAV and FLAC are lossless. MP3 is smaller and easier to share.",
              placement: "top",
            })}
          >
            Format
          </span>
          <SelectMenu
            label="Export format"
            value={format}
            options={EXPORT_FORMATS}
            onChange={setFormat}
          />
        </div>

        {clippedNames.length > 0 ? (
          <p className="export-note">
            Some peaks in {joinNames(clippedNames)} are louder than this format can hold and will be
            clipped. WAV 32-bit float keeps them.
          </p>
        ) : null}

        <div className="export-group">
          <span className="export-group__label">Destination folder</span>
          <div className="export-folder">
            <div
              className="export-folder__path"
              {...(destinationDir === null
                ? {}
                : tip("Export folder", { detail: destinationDir, placement: "top" }))}
            >
              {destinationDir ?? "No folder chosen"}
            </div>
            <button
              type="button"
              className="console-key"
              onClick={() => reportErrors(handleChangeDir())}
            >
              {destinationDir === null ? "Choose a folder" : "Change"}
            </button>
          </div>
        </div>

        {otherSongExporting ? (
          <p className="export-note" role="status">
            Another song is still being exported. You can export this one after that.
          </p>
        ) : null}
      </div>
    </DialogPanel>
  );
}
