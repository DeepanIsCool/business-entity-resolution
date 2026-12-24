import { useState, type ReactNode } from "react";

const FIRST = 8;

/** The first eight rows, then a button for the rest. Focus moves to the first new row. */
export function More({ rows, children }: { rows: number[]; children: (shown: number[]) => ReactNode }) {
  const [all, setAll] = useState(false);
  const left = rows.length - FIRST;
  const showAll = () => {
    setAll(true);
    requestAnimationFrame(() => {
      const next = document.querySelector<HTMLElement>(`[data-row="${rows[FIRST]}"]`);
      (next?.querySelector<HTMLElement>("button") ?? next)?.focus({ preventScroll: true });
    });
  };
  return (
    <>
      {children(all ? rows : rows.slice(0, FIRST))}
      {!all && left > 0 && (
        <p className="actions">
          <button type="button" className="link" onClick={showAll}>
            Show {left} more
          </button>
        </p>
      )}
    </>
  );
}
