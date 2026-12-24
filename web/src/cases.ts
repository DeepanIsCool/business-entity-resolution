/** Businesses worth opening first. tests/cases.test.ts checks every description against the saved run. */
export interface Case {
  id: string;
  shows: string;
}

export const CASES: Case[] = [
  { id: "S1-FAKE002592", shows: "A renamed shop is accepted. A different shop at the same address is not." },
  { id: "S1-FAKE002657", shows: "One listing in Hindi letters, one web address, one without an address." },
  { id: "S1-FAKE002560", shows: "Two near copies, one without an address, one at another number. The right answer is none." },
  { id: "S1-FAKE002763", shows: "Two businesses share a name and compete for the same listings." },
  { id: "S1-FAKE002468", shows: "A 61% listing is left out, and it was a match." },
  { id: "S1-FAKE002446", shows: "A mistake: a different business at the same address is accepted." },
];

export const DEFAULT = CASES[0]!.id;
