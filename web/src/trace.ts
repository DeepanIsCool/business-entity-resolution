/** The saved run, as amazon/src/tools/export_trace.py writes it. A "row" is a position in `records`. */

/** id, source, name as written, address as written, name after cleaning, address after cleaning */
export type Entry = [id: string, source: number, name: string, address: string, cleanName: string, cleanAddress: string];

/** row, probability, row of the business that scored it higher (-1 if none), pushes in the order of `meta.reasons` */
export type Kept = [row: number, p: number, rival: number, pushes: number[]];

export interface Business {
  /** row and a bit set of the ways in `meta.found_by` */
  found: [row: number, ways: number][];
  /** in the ranker's order */
  kept: Kept[];
  chosen: number[];
  answer: number[];
  /** expected F0.5 of taking none, one, two, ... listings */
  expected: number[];
  f05: number;
}

export interface CountryTrace {
  country: string;
  made_up: true;
  /** the first `sources` records are the businesses to match; the rest are the listings to search */
  sources: number;
  records: Entry[];
  businesses: Business[];
}

export interface Meta {
  note: string;
  seed: number;
  learned_from: number;
  power: number;
  keep: number;
  found_by: string[];
  reasons: string[];
  source_hash: string;
  countries: Record<string, { file: string; businesses: number; listings: number }>;
  businesses: [id: string, name: string, address: string, country: string, f05: number][];
}

/** How many of the closest listings the visitor is asked about. */
export const SHORTLIST = 6;

export const nameOf = (t: CountryTrace, row: number) => t.records[row]![2].replace(/\s+/g, " ");
export const addressOf = (t: CountryTrace, row: number) => {
  const a = t.records[row]![3];
  return a === "nan" ? "" : a;
};

const sameLetters = new Intl.Collator("en", { sensitivity: "base", numeric: true });
export const alphabetical = (t: CountryTrace, rows: number[]) =>
  [...rows].sort((a, b) => sameLetters.compare(nameOf(t, a), nameOf(t, b)) || a - b);

/** Best probability first; equal ones keep the ranker's order. */
export const byProbability = (b: Business) => [...b.kept].sort((x, y) => y[1] - x[1]);

/** What the decoder can still take: no other business scored the listing higher, and it has some probability. */
export const available = (b: Business) => byProbability(b).filter(([, p, rival]) => rival < 0 && p > 0);

export const shortlist = (b: Business) => byProbability(b).slice(0, SHORTLIST).map(([row]) => row);

export const listings = (t: CountryTrace) => t.records.map((_, row) => row).slice(t.sources);

async function read<T>(file: string): Promise<T> {
  const answer = await fetch(`${import.meta.env.BASE_URL}trace/${file}`);
  if (!answer.ok) throw new Error(`${file}: ${answer.status}`);
  return answer.json() as Promise<T>;
}

const cache = new Map<string, Promise<unknown>>();
/** Each file is fetched once. A failed one is forgotten, so trying again fetches it again. */
export function load<T>(file: string): Promise<T> {
  let hit = cache.get(file);
  if (!hit) {
    hit = read<T>(file);
    hit.catch(() => cache.delete(file));
    cache.set(file, hit);
  }
  return hit as Promise<T>;
}
