import { expect, test } from "vitest";
import { decision, foundBy, note, percent, REASON_LABELS, scores, WAY_LABELS } from "../src/sentences";
import { addressOf, byProbability, nameOf } from "../src/trace";
import { everyBusiness, meta, open } from "./saved";

const plain = (n: ReturnType<typeof note>) => n && n.before + (n.rival ? ` ${n.rival.name} at ${n.rival.street}` : "") + (n.after ?? "");

test("a probability is never printed as certain", () => {
  expect([1, 0.997, 0.9899, 0.125, 0.0101, 0.0099, 0].map(percent)).toEqual(["over 99%", "over 99%", "99%", "13%", "1%", "under 1%", "under 1%"]);
});

test("two different scores never print as the same number", () => {
  expect(scores(0.9817, 0.794)).toEqual(["0.98", "0.79"]);
  expect(scores(0.9841, 0.9812)).toEqual(["0.984", "0.981"]);
  expect(scores(1, 0.99995)).toEqual(["1.0000", "0.9999"]);
});

test("the default business: three taken, and why not the fourth", () => {
  const { trace, business } = open("S1-FAKE002592");
  expect(decision(trace, business)).toEqual({
    took: "The pipeline takes three of them.",
    why: "Adding the fourth, SARL MOUDRAI MENUISERIE (31%), would lower the expected F0.5 from 0.95 to 0.83.",
  });
});

test("taking none names the listing it turned down", () => {
  const { trace, business } = open("S1-FAKE002560");
  const d = decision(trace, business);
  expect(d.took).toBe("The pipeline takes none of them.");
  expect(d.why).toBe("Taking the closest, Corp Trourktrais Plumbing Partners (31%), would lower the expected F0.5 from 0.68 to 0.31.");
});

test("when nothing is left to add, the reason is zero scores or another business", () => {
  const zero = open("S1-FAKE002657");
  expect(decision(zero.trace, zero.business)).toEqual({
    took: "The pipeline takes four of them.",
    why: "Every other listing scored zero.",
  });
  const contested = open("S1-FAKE002446");
  expect(decision(contested.trace, contested.business).why).toBe("Every other listing scored zero or fits another business better.");
  for (const { trace, business: b } of everyBusiness) {
    if (decision(trace, b).why !== "Every other listing scored zero.") continue;
    for (const [row, p] of b.kept) if (!b.chosen.includes(row)) expect(p).toBe(0);
  }
});

test("every decision reads as a fall, never as a rise or a tie", () => {
  for (const { trace, business } of everyBusiness) {
    const { why } = decision(trace, business);
    const m = why.match(/from ([\d.]+) to ([\d.]+)\.$/);
    if (m) expect(Number(m[1])).toBeGreaterThan(Number(m[2]));
    else expect(why).toMatch(/^Every (other )?listing scored zero/);
    expect(why).not.toMatch(/undefined|NaN|—/);
  }
});

test("a rival that took the listing reads differently from one that left it out", () => {
  const shared = open("S1-FAKE002763");
  const contested = byProbability(shared.business).filter((k) => k[2] >= 0 && k[1] > 0.01);
  expect(contested.map((k) => plain(note(shared.trace, shared.business, k[0]))).sort()).toEqual([
    "Another business, Mestais Fromagerie SARL at 151 Rue Londfleark, scored it higher and took it.",
    "Another business, Mestais Fromagerie SARL at 151 Rue Londfleark, scored it higher, then left it out too.",
  ]);
  const lost = open("S1-FAKE002446");
  const missed = lost.business.answer.find((r) => !lost.business.chosen.includes(r))!;
  expect(plain(note(lost.trace, lost.business, missed))).toBe(
    "Missed. Another business, Faszult Logistics Corp at 99 Trarkbour Road, scored it higher, then left it out too.",
  );
});

test("a rival is never mistaken for the listing or for the business itself", () => {
  let sameName = 0;
  for (const { trace, row, business: b } of everyBusiness) {
    for (const [listing] of b.kept) {
      const n = note(trace, b, listing);
      if (!n?.rival) continue;
      expect(plain(n)).toMatch(/^(Missed\. )?Another business, .+ at .+, scored it higher/);
      expect(addressOf(trace, row)).not.toContain(n.rival.street);
      if (n.rival.name === nameOf(trace, listing)) sameName++;
    }
  }
  expect(sameName).toBeGreaterThan(0);
});

test("a missed and a wrong match are both named", () => {
  const missed = open("S1-FAKE002468");
  const row = missed.business.answer.find((r) => !missed.business.chosen.includes(r))!;
  expect(plain(note(missed.trace, missed.business, row))).toBe("Missed. Adding it would have lowered the expected F0.5.");
  const wrong = open("S1-FAKE002446");
  const bad = wrong.business.chosen.find((r) => !wrong.business.answer.includes(r))!;
  expect(plain(note(wrong.trace, wrong.business, bad))).toBe("Wrong match. It belongs to another business.");
});

test("every mistake in the saved run has a note, and no right decision is called one", () => {
  for (const { trace, business: b } of everyBusiness) {
    for (const row of new Set([...b.chosen, ...b.answer, ...b.kept.map((k) => k[0])])) {
      const mistake = b.chosen.includes(row) !== b.answer.includes(row);
      const n = note(trace, b, row);
      expect(n?.mistake ?? false).toBe(mistake);
      if (n?.rival) expect(n.rival.id).toMatch(/^S1-FAKE/);
    }
  }
});

test("every way of finding and every reason in the run has a label", () => {
  expect(Object.keys(WAY_LABELS)).toEqual(meta.found_by);
  expect(Object.keys(REASON_LABELS)).toEqual(meta.reasons);
  expect(foundBy(meta, 0b000101)).toBe("Shared words, similar consonants");
  expect(foundBy(meta, 0b111111)).toBe("All six searches");
});
