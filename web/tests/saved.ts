import { readFileSync } from "node:fs";
import type { Business, CountryTrace, Meta } from "../src/trace";

const read = <T>(file: string): T => JSON.parse(readFileSync(new URL(`../public/trace/${file}`, import.meta.url), "utf8")) as T;

export const meta = read<Meta>("meta.json");
export const countries = Object.values(meta.countries).map((c) => read<CountryTrace>(c.file));

export function open(id: string): { trace: CountryTrace; row: number; business: Business } {
  for (const trace of countries) {
    const row = trace.records.findIndex((r) => r[0] === id);
    if (row >= 0) return { trace, row, business: trace.businesses[row]! };
  }
  throw new Error(`${id} is not in the saved run`);
}

export const everyBusiness = countries.flatMap((trace) => trace.businesses.map((business, row) => ({ trace, row, business })));
