/** A length from 0 to 1. The number is always printed beside it, so the bar itself is hidden from screen readers. */
export const Bar = ({ value, strong = false }: { value: number; strong?: boolean }) => (
  <span className={strong ? "bar is-strong" : "bar"} aria-hidden="true">
    <span style={{ width: `${Math.min(1, Math.max(0, value)) * 100}%` }} />
  </span>
);
