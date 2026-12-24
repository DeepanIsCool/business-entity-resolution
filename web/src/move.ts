/** When the step changes, a row that is in both lists moves from its old place to its new one. That is the only motion. */
const TIME = 250;

const visible = (r: DOMRect) => r.bottom > 0 && r.top < innerHeight;

export function places(): Map<string, number> {
  const out = new Map<string, number>();
  for (const el of document.querySelectorAll<HTMLElement>("[data-row]")) {
    const box = el.getBoundingClientRect();
    if (visible(box)) out.set(el.dataset.row!, box.top);
  }
  return out;
}

export function moveFrom(before: Map<string, number>): void {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  for (const el of document.querySelectorAll<HTMLElement>("[data-row]")) {
    const box = el.getBoundingClientRect();
    if (!visible(box)) continue;
    const was = before.get(el.dataset.row!);
    const keys = was === undefined ? [{ opacity: 0 }, { opacity: 1 }] : [{ transform: `translateY(${was - box.top}px)` }, { transform: "none" }];
    el.animate(keys, { duration: TIME, easing: "ease-out" });
  }
}
