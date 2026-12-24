import { afterEach, expect, test, vi } from "vitest";
import { DEFAULT } from "../src/cases";
import { keepGuess, NO_GUESS, placeUrl, readGuess, readPlace, STEPS } from "../src/state";

afterEach(() => vi.unstubAllGlobals());

test("the business and the step survive a reload", () => {
  for (const business of [DEFAULT, "S1-FAKE002560"]) {
    for (const view of ["ask", ...STEPS] as const) {
      const url = new URL(placeUrl({ business, view }), "https://example.test/?business=old&step=rank");
      expect(readPlace(url.search)).toEqual({ business, view });
    }
  }
});

test("an unknown step opens the question", () => {
  expect(readPlace("?step=win")).toEqual({ business: DEFAULT, view: "ask" });
});

test("ticks survive a reload, and damaged or blocked storage is ignored", () => {
  const box = new Map<string, string>();
  vi.stubGlobal("sessionStorage", { getItem: (k: string) => box.get(k) ?? null, setItem: (k: string, v: string) => void box.set(k, v) });
  const guess = { ticks: [201, 340], none: false, compared: true };
  keepGuess("S1-FAKE1", guess);
  expect(readGuess("S1-FAKE1")).toEqual(guess);
  expect(readGuess("S1-FAKE2")).toEqual(NO_GUESS);
  box.set("guess:S1-FAKE1", '{"ticks":["x"]}');
  expect(readGuess("S1-FAKE1")).toEqual(NO_GUESS);
  vi.stubGlobal("sessionStorage", { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } });
  expect(() => keepGuess("S1-FAKE1", guess)).not.toThrow();
  expect(readGuess("S1-FAKE1")).toEqual(NO_GUESS);
});
