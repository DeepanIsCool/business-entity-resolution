import { useLayoutEffect, useRef } from "react";
import { addressOf, nameOf, type CountryTrace } from "../trace";

/** The business being matched. It is the one white thing on the page until a listing is accepted. */
export function Slip({ t, row, onTryAnother }: { t: CountryTrace; row: number; onTryAnother: () => void }) {
  const record = useRef<HTMLDivElement>(null);
  // On narrow screens the record stays at the top as a bar. Its height, one line or more, goes to styles.css.
  useLayoutEffect(() => {
    const watch = new ResizeObserver(([entry]) =>
      document.documentElement.style.setProperty("--bar", `${entry!.borderBoxSize[0]!.blockSize}px`),
    );
    watch.observe(record.current!, { box: "border-box" });
    return () => watch.disconnect();
  }, []);
  return (
    <div className="slip">
      <div className="slip-record" ref={record}>
        <p className="slip-name">{nameOf(t, row)}</p>
        <p className="slip-address">{addressOf(t, row)}</p>
      </div>
      <div className="slip-more">
        <p>Made-up business {t.records[row]![0]}</p>
        <button type="button" className="link" onClick={onTryAnother}>
          Try another business
        </button>
      </div>
    </div>
  );
}
