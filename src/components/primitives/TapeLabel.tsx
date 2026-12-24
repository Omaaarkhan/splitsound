import type { DragEvent } from "react";
import type { StemId } from "../../ipc/contract";
import { stemName } from "../../utils/stems";
import { tip } from "./Tooltip";
import "./TapeLabel.css";

interface TapeLabelProps {
  stemId: StemId;
  size?: "default" | "absent" | "compact";
  draggableHandle?: boolean;
  onStartDragOut?: () => void;
  className?: string;
}

export function TapeLabel({
  stemId,
  size = "default",
  draggableHandle = false,
  onStartDragOut,
  className,
}: TapeLabelProps) {
  const name = stemName(stemId);
  const sizeClass = size === "absent" ? "tape--absent" : size === "compact" ? "tape--compact" : "";
  const classes = [
    "tape",
    `stem-${stemId}`,
    sizeClass,
    draggableHandle ? "tape--draggable" : "",
    className ?? "",
  ]
    .filter(Boolean)
    .join(" ");

  if (!draggableHandle) {
    return <span className={classes}>{name}</span>;
  }

  // Dragging needs a pointer, so the label is not a control for the keyboard or a screen
  // reader. "Export stems" does the same job there.
  const handleDragStart = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    onStartDragOut?.();
  };

  return (
    <div className="tape-wrap">
      <div
        className={classes}
        draggable
        onDragStart={handleDragStart}
        {...tip("Drag into a DAW or folder", {
          detail: "Copies this stem as a WAV file.",
          placement: "right",
        })}
      >
        {name}
      </div>
    </div>
  );
}
