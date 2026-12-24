import { useEffect, useId, useRef, type ReactNode } from "react";
import "./DialogPanel.css";

interface DialogPanelProps {
  title: string;
  size?: "narrow" | "default" | "wide";
  onClose: () => void;
  /** Set to false while a stray click next to the panel would stop something. */
  closeOnBackdrop?: boolean;
  headerAction?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}

/** True while the keys go to an open drop-down inside the panel. Escape closes that first. */
function isUsingMenu(panel: HTMLElement): boolean {
  const trigger = panel.querySelector('[aria-haspopup="listbox"][aria-expanded="true"]');
  return trigger !== null && trigger === document.activeElement;
}

/** What Tab goes through: the panel, then the notices shown on top of it. */
function getTabStops(panel: HTMLElement): HTMLElement[] {
  const stops = getFocusableElements(panel);
  for (const notices of document.querySelectorAll<HTMLElement>(".notice-stack")) {
    stops.push(...getFocusableElements(notices));
  }
  return stops;
}

function getFocusableElements(container: HTMLElement): HTMLElement[] {
  const selector = [
    "button:not(:disabled)",
    "[href]",
    "input:not(:disabled)",
    "select:not(:disabled)",
    "textarea:not(:disabled)",
    "[tabindex]",
  ].join(",");
  return Array.from(container.querySelectorAll<HTMLElement>(selector)).filter(
    (el) => el.tabIndex >= 0 && el.offsetParent !== null,
  );
}

export function DialogPanel({
  title,
  size = "default",
  onClose,
  closeOnBackdrop = true,
  headerAction,
  footer,
  children,
}: DialogPanelProps) {
  const titleId = useId();
  const panelRef = useRef<HTMLDivElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  // Runs once per panel. Running it again would take the focus away from the control in use.
  useEffect(() => {
    previousFocusRef.current =
      document.activeElement instanceof HTMLElement ? document.activeElement : null;

    const panel = panelRef.current;
    if (panel) {
      panel.focus({ preventScroll: true });
    }

    const onKeyDown = (e: KeyboardEvent) => {
      const openPanel = panelRef.current;
      if (!openPanel) return;
      if (e.key === "Escape") {
        if (isUsingMenu(openPanel)) return;
        e.preventDefault();
        e.stopPropagation();
        onCloseRef.current();
        return;
      }
      if (e.key === "Tab") {
        const focusable = getTabStops(openPanel);
        if (focusable.length === 0) {
          e.preventDefault();
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        const active = document.activeElement;
        if (active !== openPanel && !focusable.some((el) => el === active)) {
          // The focus was on something that is gone, such as a dismissed notice.
          e.preventDefault();
          first.focus();
          return;
        }
        if (e.shiftKey && (active === first || active === openPanel)) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && active === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      previousFocusRef.current?.focus();
    };
  }, []);

  const sizeClass =
    size === "wide"
      ? "dialog-panel dialog-panel--wide"
      : size === "narrow"
        ? "dialog-panel dialog-panel--narrow"
        : "dialog-panel";

  return (
    <div
      className="dialog-backdrop"
      onMouseDown={(e) => {
        if (closeOnBackdrop && e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={panelRef}
        className={sizeClass}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
      >
        <div className="dialog-panel__head">
          <h2 id={titleId} className="dialog-panel__title">
            {title}
          </h2>
          {headerAction}
        </div>
        <div className="dialog-panel__body">{children}</div>
        {footer ? <div className="dialog-panel__foot">{footer}</div> : null}
      </div>
    </div>
  );
}
