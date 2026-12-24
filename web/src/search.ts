import type { Meta } from "./trace";

type Listed = Meta["businesses"][number];

/** What a visitor may type for the short forms the listings use. */
const LONG: Record<string, string> = { US: "United States America", TX: "Texas", OH: "Ohio", OR: "Oregon" };

const words = (text: string) => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];

/** Every word must be somewhere in the listing. Names that start with a word come first, then places, then the rest. */
export function search(businesses: Listed[], text: string): Listed[] {
  const wanted = words(text).map((word) => (word === "usa" ? "us" : word));
  if (!wanted.length) return [];
  const countries = new Set(businesses.map((b) => b[3].toLowerCase()));

  const distance = ([id, name, address, country]: Listed): number => {
    const own = words(name);
    const region = address.split(", ").at(-1)!;
    const other = words([address, country, LONG[country], LONG[region], id].join(" "));
    let sum = 0;
    for (const word of wanted) {
      // "us" is a country here, not two letters in the middle of a name.
      if (countries.has(word)) {
        if (country.toLowerCase() !== word) return Infinity;
      } else if (own.some((w) => w.startsWith(word))) sum += 0;
      else if (other.some((w) => w.startsWith(word))) sum += 1;
      else if ([...own, ...other].some((w) => w.includes(word))) sum += 2;
      else return Infinity;
    }
    return sum;
  };

  return businesses
    .map((b) => [distance(b), b] as const)
    .filter(([d]) => d < Infinity)
    .sort(([a], [b]) => a - b)
    .map(([, b]) => b);
}
