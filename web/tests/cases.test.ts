import { expect, test } from "vitest";
import { CASES, DEFAULT } from "../src/cases";
import { addressOf, byProbability, nameOf, type Business, type CountryTrace } from "../src/trace";
import { open } from "./saved";

const right = (b: Business) => b.chosen.length === b.answer.length && b.chosen.every((r) => b.answer.includes(r));
const written = (t: CountryTrace, rows: number[]) => rows.map((r) => nameOf(t, r));
const at = (t: CountryTrace, row: number) => t.records[row]![5];

test("the first case is the one that opens", () => expect(CASES[0]!.id).toBe(DEFAULT));

test("Jearla Menuiserie: a renamed shop is accepted, another shop at the address is not", () => {
  const { trace, row, business: b } = open("S1-FAKE002592");
  expect(right(b)).toBe(true);
  const renamed = b.chosen.find((r) => nameOf(trace, r) === "Troultjurk Molclux")!;
  const stranger = b.kept.find(([r]) => nameOf(trace, r) === "SARL MOUDRAI MENUISERIE")!;
  expect([at(trace, renamed), at(trace, stranger[0])]).toEqual([at(trace, row), at(trace, row)]);
  expect(b.chosen).not.toContain(stranger[0]);
});

test("Nendpolt Foods: Hindi letters, a web address and no address", () => {
  const { trace, business: b } = open("S1-FAKE002657");
  expect(right(b)).toBe(true);
  const names = written(trace, b.chosen);
  expect(names.filter((n) => /\p{Script=Devanagari}/u.test(n))).toHaveLength(1);
  expect(names.filter((n) => n.startsWith("www."))).toHaveLength(1);
  expect(b.chosen.filter((r) => trace.records[r]![3] === "")).toHaveLength(1);
});

test("Trourktrais Plumbing: two near copies, and none is right", () => {
  const { trace, row, business: b } = open("S1-FAKE002560");
  expect([b.chosen, b.answer]).toEqual([[], []]);
  const near = byProbability(b).filter(([r]) => /Tr\w+ Plumbing Partners/.test(nameOf(trace, r)));
  expect(near.map(([r]) => at(trace, r))).toEqual(["", "1474 serquack avenue melhoul, oh"]);
  expect(at(trace, row)).toBe("1450 serquack avenue melhoul, oh");
});

test("Mestais Fromagerie: another business of the same name scores two listings higher", () => {
  const { trace, row, business: b } = open("S1-FAKE002763");
  expect(right(b)).toBe(true);
  const rivals = byProbability(b).filter(([, p, rival]) => rival >= 0 && p > 0.01);
  expect(rivals).toHaveLength(2);
  for (const [listing, , rival] of rivals) {
    expect(nameOf(trace, rival).split(" ").slice(0, 2)).toEqual(nameOf(trace, row).split(" ").slice(0, 2));
    expect(addressOf(trace, listing)).toBe("");
  }
  // It takes one of them and leaves the other out.
  expect(rivals.map(([listing, , rival]) => trace.businesses[rival]!.chosen.includes(listing)).sort()).toEqual([false, true]);
});

test("Wilhax Pharma: a 61% listing is left out, and it was a match", () => {
  const { business: b } = open("S1-FAKE002468");
  const missed = b.answer.filter((r) => !b.chosen.includes(r));
  expect(missed).toHaveLength(1);
  expect(Math.round(b.kept.find((k) => k[0] === missed[0])![1] * 100)).toBe(61);
});

test("Faszult Logistics: a different business at the same address is accepted", () => {
  const { trace, row, business: b } = open("S1-FAKE002446");
  const wrong = b.chosen.filter((r) => !b.answer.includes(r));
  expect(wrong).toHaveLength(1);
  expect(at(trace, wrong[0]!)).toBe(at(trace, row));
  expect(b.kept.find((k) => k[0] === wrong[0])![1]).toBeGreaterThan(0.99);
});
