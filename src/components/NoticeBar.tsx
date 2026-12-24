import { dismissNotice, uiStore, type ImportProgress, type Notice } from "../stores/uiStore";
import "./NoticeBar.css";

function NoticeBar({ notice }: { notice: Notice }) {
  const dismissLabel = notice.dismissLabel === undefined ? "Dismiss" : notice.dismissLabel;

  return (
    <div
      className={notice.tone === "error" ? "notice notice--error" : "notice"}
      role={notice.tone === "error" ? "alert" : "status"}
      aria-live={notice.tone === "error" ? "assertive" : "polite"}
    >
      <p className="notice__text">{notice.text}</p>
      <div className="notice__actions">
        {notice.actionLabel && notice.onAction ? (
          <button
            type="button"
            className="console-key console-key--compact"
            onClick={() => {
              const prevId = notice.id;
              notice.onAction?.();
              // A standing notice stays until its action has really started.
              if (!notice.standing && uiStore.getState().notice?.id === prevId) {
                dismissNotice();
              }
            }}
          >
            {notice.actionLabel}
          </button>
        ) : null}
        {dismissLabel ? (
          <button
            type="button"
            className="console-key console-key--compact"
            onClick={dismissNotice}
          >
            {dismissLabel}
          </button>
        ) : null}
      </div>
    </div>
  );
}

interface NoticeStackProps {
  notice: Notice | null;
  importing: ImportProgress | null;
  aboveTransport: boolean;
}

/**
 * The messages at the bottom of the window. They sit above an open panel and take part
 * in its Tab order (see DialogPanel), so they have to come after the panels in the page.
 */
export function NoticeStack({ notice, importing, aboveTransport }: NoticeStackProps) {
  if (!notice && !importing) return null;
  return (
    <div className={aboveTransport ? "notice-stack notice-stack--above-transport" : "notice-stack"}>
      {importing ? (
        <div className="notice" role="status" aria-live="polite">
          <p className="notice__text">
            Adding <span className="notice__file">{importing.fileName}</span>
            {importing.total > 1 ? `, ${importing.index} of ${importing.total}` : null}
          </p>
        </div>
      ) : null}
      {notice ? <NoticeBar key={notice.id} notice={notice} /> : null}
    </div>
  );
}
