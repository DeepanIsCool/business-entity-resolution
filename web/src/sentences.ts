import { addressOf, available, nameOf, type Business, type CountryTrace, type Meta } from "./trace";

/** Every sentence on the page that depends on the saved run is written here, and tested against all 600 businesses. */

export const WAY_LABELS: Record<string, string> = {
  words: "shared words",
  letters: "shared runs of three letters",
  consonants: "similar consonants",
  name_key: "same simplified name",
  address_key: "same house number and street or town",
  initials_key: "same initials and house number",
};

export const REASON_LABELS: Record<string, string> = {
  start: "Starting point",
  name: "The two names",
  address: "The two addresses",
  found: "How the search found it",
  ranking: "Its place in the ranking",
  siblings: "Likeness to the best other listing",
  rivals: "Whether another business fits it better",
};

const sentence = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

export function foundBy(meta: Meta, ways: number): string {
  const by = meta.found_by.filter((_, i) => (ways >> i) & 1).map((w) => WAY_LABELS[w]!);
  return by.length === meta.found_by.length ? `All ${count(by.length)} searches` : sentence(by.join(", "));
}

export const wayLabel = (way: string) => sentence(WAY_LABELS[way]!);

export function percent(p: number): string {
  if (p > 0.99) return "over 99%";
  if (p < 0.01) return "under 1%";
  return `${Math.round(p * 100)}%`;
}

/** Two decimals, or as many as it takes to tell the two apart. Rounded down, so nothing below 1 prints as 1. */
export function scores(a: number, b: number): [string, string] {
  for (const digits of [2, 3, 4]) {
    const [x, y] = [a.toFixed(digits), b.toFixed(digits)];
    if (x !== y) return [x, y];
  }
  return [a.toFixed(4), (Math.floor(b * 1e4) / 1e4).toFixed(4)];
}

const WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
const PLACES = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
export const count = (n: number) => WORDS[n] ?? String(n);

export function decision(t: CountryTrace, b: Business): { took: string; why: string } {
  const n = b.chosen.length;
  const took = `The pipeline takes ${count(n)} of them.`;
  const next = available(b)[n];
  if (!next) {
    const contested = b.kept.some(([row, p]) => p > 0 && !b.chosen.includes(row));
    return { took, why: `Every ${n ? "other " : ""}listing scored zero${contested ? " or fits another business better" : ""}.` };
  }
  const [now, then] = scores(b.expected[n]!, b.expected[n + 1]!);
  const which = n ? `Adding the ${PLACES[n]}` : "Taking the closest";
  return { took, why: `${which}, ${nameOf(t, next[0])} (${percent(next[1])}), would lower the expected F0.5 from ${now} to ${then}.` };
}

export interface Note {
  mistake: boolean;
  before: string;
  /** The business that scored the listing higher. Names repeat, so its street is given too. */
  rival?: { id: string; name: string; street: string };
  /** Follows the rival without a space. */
  after?: string;
}

/** Why a listing was left out, or what went wrong with it. Null when there is nothing to add to yes and no. */
export function note(t: CountryTrace, b: Business, row: number): Note | null {
  const chosen = b.chosen.includes(row);
  const right = b.answer.includes(row);
  if (chosen) return right ? null : { mistake: true, before: "Wrong match. It belongs to another business." };

  const kept = b.kept.find((k) => k[0] === row);
  if (kept && kept[2] >= 0 && (right || kept[1] >= 0.01)) {
    const took = t.businesses[kept[2]]!.chosen.includes(row);
    return {
      mistake: right,
      before: right ? "Missed. Another business," : "Another business,",
      rival: { id: t.records[kept[2]]![0], name: nameOf(t, kept[2]), street: addressOf(t, kept[2]).split(",")[0]! },
      after: took ? ", scored it higher and took it." : ", scored it higher, then left it out too.",
    };
  }
  if (!right) return null;
  if (kept) return { mistake: true, before: "Missed. Adding it would have lowered the expected F0.5." };
  const found = b.found.some((f) => f[0] === row);
  return { mistake: true, before: found ? "Missed. The ranker dropped it." : "Missed. The search never found it." };
}
