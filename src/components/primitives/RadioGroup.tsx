import type { KeyboardEvent, ReactNode } from "react";
import { nextOptionIndex } from "../../utils/shortcuts";

interface RadioGroupProps {
  label: string;
  className?: string;
  /** Buttons with `role="radio"`, of which only the checked one has `tabIndex={0}`. */
  children: ReactNode;
}

/** An option group that works like native radio buttons: Tab reaches it once, arrows choose. */
export function RadioGroup({ label, className, children }: RadioGroupProps) {
  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const options = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('[role="radio"]'));
    const current = options.findIndex((option) => option === document.activeElement);
    const next = nextOptionIndex(e.key, current, options.length);
    if (next === null) return;
    e.preventDefault();
    e.stopPropagation();
    options[next].focus();
    options[next].click();
  };

  return (
    <div role="radiogroup" aria-label={label} className={className} onKeyDown={handleKeyDown}>
      {children}
    </div>
  );
}
