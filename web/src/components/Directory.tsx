import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { addressOf, alphabetical, listings, nameOf, type CountryTrace } from "../trace";

const YELLOW_INK = "92, 74, 0";
const LONGEST = { name: 34, address: 58 };
/** Room around the lines for the white plates. The canvas is this much larger on each side; see styles.css. */
const EDGE = 6;
/** Between the six columns; the guide words above them use the same gap. */
const GAP = 14;

interface Props {
  t: CountryTrace;
  /** Lines drawn in black. Null draws every line alike. */
  dark: Set<number> | null;
  /** Lines on a white plate. */
  white: Set<number>;
  /** The line under the pointer in the list beside it. */
  hot: number | null;
  caption: string;
}

/** The whole directory at once: one line per listing in alphabetical order, as long as its name and its address. */
export function Directory({ t, dark, white, hot, caption }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [over, setOver] = useState<{ row: number; x: number; y: number } | null>(null);
  const order = useMemo(() => alphabetical(t, listings(t)), [t]);
  const shades = useRef(new Map<number, number>());

  // The short strip on phones needs more, narrower columns.
  const columns = size.height > 250 ? 6 : 12;
  const perColumn = Math.ceil(order.length / columns);
  const gap = columns === 6 ? GAP : 5;
  const columnWidth = (size.width - 2 * EDGE - gap * (columns - 1)) / columns;
  const pitch = (size.height - 2 * EDGE) / perColumn;

  // Measured before the first paint, so the directory is there from the start.
  useLayoutEffect(() => {
    const el = canvas.current!;
    const measure = () => setSize({ width: el.clientWidth, height: el.clientHeight });
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, []);

  useLayoutEffect(() => {
    const el = canvas.current!;
    const ctx = el.getContext("2d");
    if (!ctx || !size.width) return;
    const ratio = window.devicePixelRatio || 1;
    el.width = Math.round(size.width * ratio);
    el.height = Math.round(size.height * ratio);
    const goal = (row: number) => (white.has(row) || dark?.has(row) ? 1 : dark ? 0.26 : 0.62);
    const from = new Map(order.map((row) => [row, shades.current.get(row) ?? goal(row)]));
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches || order.every((r) => from.get(r) === goal(r));
    const start = performance.now();
    let frame = 0;

    const draw = (now: number) => {
      const k = still ? 1 : Math.min(1, (now - start) / 250);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      ctx.clearRect(0, 0, size.width, size.height);
      const thick = Math.max(1, Math.min(2, pitch * 0.5));
      order.forEach((row, i) => {
        const x = EDGE + Math.floor(i / perColumn) * (columnWidth + gap);
        const y = EDGE + (i % perColumn) * pitch + (pitch - thick) / 2;
        const shade = from.get(row)! + (goal(row) - from.get(row)!) * k;
        shades.current.set(row, shade);
        const plate = white.has(row);
        const strong = plate || dark?.has(row);
        if (plate) {
          ctx.fillStyle = "#fff";
          ctx.fillRect(x - 3, y - 3, columnWidth + 6, thick + 6);
        }
        ctx.fillStyle = strong ? `rgba(0, 0, 0, ${shade})` : `rgba(${YELLOW_INK}, ${shade})`;
        const nameWidth = columnWidth * 0.37;
        const addressX = x + columnWidth * 0.42;
        ctx.fillRect(x, y, Math.max(2, nameWidth * Math.min(1, nameOf(t, row).length / LONGEST.name)), thick);
        const address = addressOf(t, row).length;
        if (address) ctx.fillRect(addressX, y, columnWidth * 0.58 * Math.min(1, address / LONGEST.address), thick);
        if (row === hot || row === over?.row) {
          ctx.strokeStyle = "#000";
          ctx.lineWidth = 2;
          ctx.strokeRect(x - 4, y - 4, columnWidth + 8, thick + 8);
        }
      });
      if (k < 1) frame = requestAnimationFrame(draw);
    };
    draw(start);
    return () => cancelAnimationFrame(frame);
  }, [t, order, size, dark, white, hot, over?.row, columns, perColumn, columnWidth, gap, pitch]);

  const point = (e: React.PointerEvent) => {
    const box = canvas.current!.getBoundingClientRect();
    const [x, y] = [e.clientX - box.left, e.clientY - box.top];
    const [column, line] = [Math.floor((x - EDGE) / (columnWidth + gap)), Math.floor((y - EDGE) / pitch)];
    const row = line >= 0 && line < perColumn ? order[column * perColumn + line] : undefined;
    setOver(row === undefined ? null : { row, x, y });
  };

  return (
    <figure className="directory" onPointerLeave={() => setOver(null)}>
      <div className="guide-words" aria-hidden="true">
        {Array.from({ length: 6 }, (_, c) => (
          <span key={c}>{nameOf(t, order[c * Math.ceil(order.length / 6)]!).slice(0, 3)}</span>
        ))}
      </div>
      <canvas ref={canvas} aria-hidden="true" onPointerMove={point} onPointerDown={point} />
      {over && (
        <div className="tip" aria-hidden="true" style={{ left: Math.min(over.x, size.width - 230), top: over.y + 34 }}>
          {nameOf(t, over.row)}
          <br />
          {addressOf(t, over.row) || "No address given"}
        </div>
      )}
      <figcaption>{caption}</figcaption>
    </figure>
  );
}
