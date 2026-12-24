import { readFileSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { Walk } from "../src/components/Walk";
import { NO_GUESS, STEPS, type Guess, type View } from "../src/state";
import type { CountryTrace } from "../src/trace";
import { CASES } from "../src/cases";
import { countries, meta, open } from "./saved";

const nothing = () => {};
const show = (t: CountryTrace, row: number, view: View, guess: Guess = NO_GUESS) =>
  renderToStaticMarkup(
    <Walk t={t} meta={meta} row={row} view={view} guess={guess} onGo={nothing} onGuess={nothing} onCompare={nothing} onBusiness={nothing} onTryAnother={nothing} />,
  );
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
const shell = readFileSync(new URL("../index.html", import.meta.url), "utf8");

test("before the compare, nothing on the page depends on the choice or the answer", () => {
  for (const { id } of CASES) {
    const { trace, row, business } = open(id);
    const other: CountryTrace = {
      ...trace,
      businesses: trace.businesses.map((b, i) => (i === row ? { ...b, chosen: [trace.sources + 1], answer: [], expected: [0.3, 0.7], f05: 0 } : b)),
    };
    const page = show(trace, row, "ask");
    expect(page).toBe(show(other, row, "ask"));
    expect(text(page)).not.toMatch(/%|taken|scored it/);
    expect(business.kept.length).toBe(25);
  }
});

test("the visitor's column is there only when they answered", () => {
  const { trace, row, business } = open("S1-FAKE002592");
  expect(show(trace, row, "decide", { ...NO_GUESS, compared: true })).not.toContain("You");
  const none = text(show(trace, row, "decide", { ticks: [], none: true, compared: true }));
  expect(none).toContain("You Pipeline Answer");
  expect(none).toContain("F0.5 for this business 0.00 1.00");
  const same = text(show(trace, row, "decide", { ticks: business.chosen, none: false, compared: true }));
  expect(same).toContain("You and the pipeline took the same listings.");
});

test("the power is explained only when the run used one", () => {
  const { trace, row } = open("S1-FAKE002592");
  const page = (power: number) =>
    text(renderToStaticMarkup(<Walk t={trace} meta={{ ...meta, power }} row={row} view="decide" guess={NO_GUESS} onGo={nothing} onGuess={nothing} onCompare={nothing} onBusiness={nothing} onTryAnother={nothing} />));
  expect(page(1)).not.toContain("to the power");
  expect(page(1.25)).toContain("this run raises each probability to the power 1.25");
});

test("a true match that was not among the six is marked as not shown", () => {
  const found = countries.flatMap((t) => t.businesses.map((b, row) => ({ t, b, row }))).find(({ b }) => {
    const six = [...b.kept].sort((x, y) => y[1] - x[1]).slice(0, 6).map((k) => k[0]);
    return b.answer.some((r) => !six.includes(r));
  })!;
  expect(text(show(found.t, found.row, "decide", { ticks: found.b.chosen, none: false, compared: true }))).toContain("not shown no yes");
});

test("every step of every business renders without a gap in its sentences", { timeout: 60_000 }, () => {
  for (const t of countries) {
    t.businesses.forEach((_, row) => {
      for (const view of ["ask", ...STEPS] as const) {
        const page = text(show(t, row, view));
        expect(page).not.toMatch(/undefined|NaN|null|—/);
      }
    });
  }
});

test("the page says the data is made up without JavaScript, and makes no claim it should not", () => {
  const plain = text(shell);
  expect(plain).toContain("Every business here is made up.");
  expect(plain).toContain("macro F0.5 of 0.981 on the public leaderboard, up from 0.930 with the first upload");
  expect(plain).toContain("The extra lookalike businesses added for training");
  expect(plain).toContain(`learned from ${meta.learned_from.toLocaleString("en-US")} made-up businesses`);
  expect(plain).toContain(`keeps ${meta.keep} listings per business`);
  expect(plain).not.toMatch(/—|\bteam\b/i);
});
