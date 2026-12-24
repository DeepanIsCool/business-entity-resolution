import { expect, test } from "vitest";
import { search } from "../src/search";
import { meta } from "./saved";

const all = meta.businesses;
const find = (text: string) => search(all, text);
const countries = (text: string) => new Set(find(text).map((b) => b[3]));

test("a country finds all its businesses and no others", () => {
  for (const country of ["US", "India", "France"]) {
    for (const typed of [country, country.toLowerCase(), ` ${country}, `]) {
      expect(find(typed)).toHaveLength(meta.countries[country]!.businesses);
      expect(countries(typed)).toEqual(new Set([country]));
    }
  }
});

test("a longer name for a country or a state works too", () => {
  for (const typed of ["USA", "United States", "Texas", "ohio"]) expect(countries(typed)).toEqual(new Set(["US"]));
  expect(find("Texas")).toEqual(find("TX").filter((b) => b[2].endsWith(", TX")));
  expect(find("Texas").length).toBeGreaterThan(20);
});

test("a business is found as the list prints it", () => {
  for (const b of all) {
    const [, name, address, country] = b;
    for (const typed of [`${name}, ${country}`, `${name} ${address}, ${country}`]) {
      const hits = find(typed);
      expect(hits).toContain(b);
      expect(hits[0]![1]).toBe(name);
    }
  }
});

test("names that start with the word come before places and before the middle of a word", () => {
  const hits = find("me");
  const starts = (text: string) => text.toLowerCase().split(/[^a-z0-9]+/).some((w) => w.startsWith("me"));
  const order = hits.map((b) => (starts(b[1]) ? 0 : starts(b[2]) ? 1 : 2));
  expect(order).toEqual([...order].sort());
  expect(new Set(order)).toEqual(new Set([0, 1, 2]));
});

test("nothing typed and nothing found give an empty list", () => {
  for (const typed of ["", "  ", ",", "zzzz", "Texas France"]) expect(find(typed)).toEqual([]);
});
