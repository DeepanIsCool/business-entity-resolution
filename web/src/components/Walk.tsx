import { useMemo, useState, type PointerEvent } from "react";
import type { Guess, Step, View } from "../state";
import type { Business, CountryTrace, Meta } from "../trace";
import { Ask } from "./Ask";
import { Decide } from "./Decide";
import { Directory } from "./Directory";
import { Rank } from "./Rank";
import { Score } from "./Score";
import { Search } from "./Search";
import { Slip } from "./Slip";
import { StepNav } from "./StepNav";

export interface WalkProps {
  t: CountryTrace;
  meta: Meta;
  row: number;
  view: View;
  guess: Guess;
  onGo: (view: View) => void;
  onGuess: (g: Guess) => void;
  onCompare: () => void;
  onBusiness: (id: string) => void;
  onTryAnother: () => void;
}

const FROM: Record<string, string> = { France: "French", India: "Indian", US: "US" };
const NEXT: Record<Exclude<Step, "decide">, [Step, string]> = {
  search: ["rank", "Next: Rank"],
  rank: ["score", "Next: Score"],
  score: ["decide", "Next: Decide"],
};

function drawn(view: View, b: Business, guess: Guess, t: CountryTrace): { dark: Set<number> | null; white: Set<number>; caption: string } {
  const all = t.records.length - t.sources;
  const kept = new Set(b.kept.map(([row]) => row));
  switch (view) {
    case "ask":
      return {
        dark: null,
        white: new Set(guess.ticks),
        caption: `Each line is one of the ${all} ${FROM[t.country] ?? t.country} listings, in alphabetical order and as long as its name and address. The ones you tick turn white.`,
      };
    case "search":
      return { dark: new Set(b.found.map(([row]) => row)), white: new Set(), caption: `The black lines are the ${b.found.length} listings the search found.` };
    case "rank":
      return { dark: kept, white: new Set(), caption: `The black lines are the ${kept.size} listings the ranker kept.` };
    case "score":
      return { dark: kept, white: new Set(), caption: `The black lines are the ${kept.size} listings that get a probability.` };
    case "decide":
      return {
        dark: new Set(),
        white: new Set(b.chosen),
        caption: b.chosen.length
          ? `The white lines are what the pipeline took: ${b.chosen.length} of ${all}.`
          : `No line is white: the pipeline took none of the ${all}.`,
      };
  }
}

/** Everything about one business. What it shows depends only on its props, so the tests can render it anywhere. */
export function Walk(props: WalkProps) {
  const { t, meta, row, view, guess, onGo } = props;
  const b = t.businesses[row]!;
  const id = t.records[row]![0];
  const [hot, setHot] = useState<number | null>(null);
  const lines = useMemo(() => drawn(view, b, guess, t), [view, b, guess, t]);
  const follow = (e: PointerEvent) => {
    const at = (e.target as Element).closest?.("[data-row]")?.getAttribute("data-row");
    setHot(at ? Number(at) : null);
  };
  const next = view === "ask" || view === "decide" ? null : NEXT[view];

  return (
    <div className="walk">
      <h1>Which of these {t.records.length - t.sources} listings belong to this business?</h1>
      <div className="side">
        <Slip t={t} row={row} onTryAnother={props.onTryAnother} />
        <Directory t={t} {...lines} hot={hot} />
      </div>
      <StepNav id={id} b={b} view={view} revealed={view === "decide" || guess.compared} onGo={onGo} />
      <section className="step" aria-labelledby="step-title" onPointerOver={follow} onPointerLeave={() => setHot(null)}>
        {view === "ask" && <Ask t={t} b={b} guess={guess} onGuess={props.onGuess} onCompare={props.onCompare} />}
        {view === "search" && <Search key={id} t={t} b={b} meta={meta} />}
        {view === "rank" && <Rank key={id} t={t} b={b} />}
        {view === "score" && <Score key={id} t={t} b={b} meta={meta} business={row} />}
        {view === "decide" && <Decide t={t} b={b} meta={meta} guess={guess} onBusiness={props.onBusiness} />}
        {next && (
          <p className="actions">
            <button type="button" className="button" onClick={() => onGo(next[0])}>
              {next[1]}
            </button>
          </p>
        )}
        {view === "decide" && (
          <p className="actions">
            <button type="button" className="button" onClick={() => onGo("search")}>
              See how it got there
            </button>
            <button type="button" className="button is-quiet" onClick={props.onTryAnother}>
              Try another business
            </button>
            <button type="button" className="link" onClick={() => onGo("ask")}>
              Back to your ticks
            </button>
          </p>
        )}
      </section>
    </div>
  );
}
