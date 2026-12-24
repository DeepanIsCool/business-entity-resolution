import { DEFAULT } from "./cases";

export const STEPS = ["search", "rank", "score", "decide"] as const;
export type Step = (typeof STEPS)[number];
/** "ask" is the first screen, before any step is open. */
export type View = Step | "ask";

export interface Place {
  business: string;
  view: View;
}

const isStep = (v: string | null): v is Step => STEPS.includes(v as Step);

export function readPlace(search: string): Place {
  const q = new URLSearchParams(search);
  const step = q.get("step");
  return { business: q.get("business") ?? DEFAULT, view: isStep(step) ? step : "ask" };
}

export function placeUrl({ business, view }: Place): string {
  const q = new URLSearchParams();
  if (business !== DEFAULT) q.set("business", business);
  if (view !== "ask") q.set("step", view);
  return q.size ? `?${q}` : "./";
}

/** What the visitor did with one business. `none` means "none of these" was ticked, which is an answer too. */
export interface Guess {
  ticks: number[];
  none: boolean;
  compared: boolean;
}
export const NO_GUESS: Guess = { ticks: [], none: false, compared: false };

export const answered = (g: Guess) => g.none || g.ticks.length > 0;

const key = (business: string) => `guess:${business}`;

export function readGuess(business: string): Guess {
  try {
    const g = JSON.parse(sessionStorage.getItem(key(business)) ?? "null") as Partial<Guess> | null;
    if (!g || !Array.isArray(g.ticks) || !g.ticks.every(Number.isInteger)) return NO_GUESS;
    return { ticks: g.ticks, none: g.none === true, compared: g.compared === true };
  } catch {
    return NO_GUESS;
  }
}

export function keepGuess(business: string, g: Guess): void {
  try {
    sessionStorage.setItem(key(business), JSON.stringify(g));
  } catch {
    // Storage can be blocked. The guess then lasts until the page is closed.
  }
}
