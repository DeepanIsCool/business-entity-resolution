import { useState } from "react";
import { percent } from "../sentences";
import { byProbability, type Business, type CountryTrace, type Kept, type Meta } from "../trace";
import { Bar } from "./Bar";
import { Listing } from "./Listing";
import { More } from "./More";
import { Pair } from "./Pair";
import { StepTitle } from "./StepTitle";

const doubt = (k: Kept) => Math.abs(k[1] - 0.5);

export function Score({ t, b, meta, business }: { t: CountryTrace; b: Business; meta: Meta; business: number }) {
  const pairs = byProbability(b);
  const byRow = new Map(pairs.map((k) => [k[0], k]));
  // Open on the pair the model is least sure of: it has the most to explain.
  const hardest = pairs.reduce((a, k) => (doubt(k) < doubt(a) ? k : a));
  const [open, setOpen] = useState<number | null>(hardest[0]);
  return (
    <>
      <StepTitle>Each of the {pairs.length} pairs gets a probability.</StepTitle>
      <p className="step-text">
        A second LightGBM model compares the two records and looks at the steps before it and at the other businesses
        that want the listing.{" "}
        {doubt(hardest) < 0.49 ? "The pair it is least sure of is open." : "It is sure of all of them here, so the first is open."}
      </p>
      <More rows={pairs.map(([row]) => row)}>
        {(shown) => (
          <ul className="rows">
            {shown.map((row) => {
              const k = byRow.get(row)!;
              const on = open === row;
              return (
                <li key={row} data-row={row} className={on ? "row is-open" : "row"}>
                  <button type="button" className="pair-toggle" aria-expanded={on} onClick={() => setOpen(on ? null : row)}>
                    <Listing t={t} row={row} />
                    <Bar value={k[1]} strong />
                    <span className="pair-p">{percent(k[1])}</span>
                    <span className="chevron" aria-hidden="true" />
                  </button>
                  {on && <Pair t={t} meta={meta} business={business} kept={k} />}
                </li>
              );
            })}
          </ul>
        )}
      </More>
    </>
  );
}
