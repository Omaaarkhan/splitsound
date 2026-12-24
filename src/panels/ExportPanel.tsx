import { useMemo, useState } from "react";
import type { ExportFormat, Session, StemId } from "../ipc/contract";
import { pickDirectory } from "../ipc/platform";
import { useStore } from "../stores/createStore";
import { cancelExport, exportStore, startExport } from "../stores/exportStore";
import { settingsStore } from "../stores/settingsStore";
import { reportErrors } from "../stores/uiStore";
import { countFiles, joinNames } from "../utils/format";
import { clippedStemNames, EXPORT_FORMATS, sortStemsForDisplay } from "../utils/stems";
import { Checkbox } from "../components/primitives/Checkbox";
import { DialogPanel } from "../components/primitives/DialogPanel";
import { SelectMenu } from "../components/primitives/SelectMenu";
import { TapeLabel } from "../components/primitives/TapeLabel";
import { tip } from "../components/primitives/Tooltip";
import "./ExportPanel.css";

interface ExportPanelProps {
  session: Session;
  onClose: () => void;
}

export function ExportPanel({ session, onClose }: ExportPanelProps) {
  const { settings, appInfo } = useStore(settingsStore);
  const { running } = useStore(exportStore);
  const orderedStems = useMemo(() => sortStemsForDisplay(session.stems), [session.stems]);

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
  const clippedNames = clippedStemNames(orderedStems, selected, format);
  const fileCount = selected.size + (includeMixdown ? 1 : 0);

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
    if (fileCount === 0 || destinationDir === null) return;
    const stemIds = orderedStems.filter((s) => selected.has(s.id)).map((s) => s.id);
    void startExport(session.id, { stemIds, format, destinationDir, includeMixdown });
  };

  const handleCancel = () => {
    if (exporting) {
      void cancelExport();
    } else {
      onClose();
    }
  };

  let exportLabel = "Export stems";
  if (exporting) exportLabel = "Exporting";
  else if (fileCount > 0) exportLabel = `Export ${countFiles(fileCount)}`;

  return (
    <DialogPanel
      title="Export stems"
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
            disabled={fileCount === 0 || destinationDir === null || running !== null}
            onClick={handleExport}
          >
            {exportLabel}
          </button>
        </>
      }
    >
      <div className="export-form">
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
                    <span className="export-stem-row__absent">None heard in this song</span>
                  ) : null}
                </li>
              );
            })}
          </ul>
        </div>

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

        <Checkbox
          checked={includeMixdown}
          onChange={setIncludeMixdown}
          tooltip={tip("Custom mixdown", {
            detail: "Saves one combined file using your current solo, mute, and volume faders.",
            placement: "top",
          })}
        >
          {selected.size > 0
            ? "Also export one file with these stems mixed at the current levels"
            : "Export one file with all stems mixed at the current levels"}
        </Checkbox>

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
