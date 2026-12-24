import { expect, test } from "vitest";
import { f05 } from "../src/f05";
import { everyBusiness } from "./saved";

test("three chosen, two of them right, none missed", () => {
  expect(f05([1, 2, 3], [1, 3])).toBeCloseTo(0.714, 3);
});

test("nothing chosen is right only when there is nothing to find", () => {
  expect(f05([], [])).toBe(1);
  expect(f05([], [7])).toBe(0);
  expect(f05([7], [])).toBe(0);
});

test("gives every business the score the pipeline's own code gave it", () => {
  for (const { business: b } of everyBusiness) expect(f05(b.chosen, b.answer)).toBeCloseTo(b.f05, 3);
});
