import type { FormEvent } from "react";
import type { Guess } from "../state";
import { alphabetical, shortlist, type Business, type CountryTrace } from "../trace";
import { Listing } from "./Listing";
import { StepTitle } from "./StepTitle";

interface Props {
  t: CountryTrace;
  b: Business;
  guess: Guess;
  onGuess: (g: Guess) => void;
  onCompare: () => void;
}

/** The visitor's turn. Nothing here may depend on what the pipeline chose or on the answer. */
export function Ask({ t, b, guess, onGuess, onCompare }: Props) {
  const rows = alphabetical(t, shortlist(b));
  const tick = (row: number, on: boolean) =>
    onGuess({ ...guess, none: false, ticks: on ? [...guess.ticks, row] : guess.ticks.filter((r) => r !== row) });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    onCompare();
  };
  return (
    <form onSubmit={submit}>
      <StepTitle>These six are the closest, in alphabetical order. Tick the ones you would match.</StepTitle>
      <fieldset>
        <legend className="hidden">Listings that are the same business</legend>
        <ul className="rows">
          {rows.map((row) => {
            const on = guess.ticks.includes(row);
            return (
              <li key={row} data-row={row} className={on ? "row is-taken" : "row"}>
                <label className="tick">
                  <input type="checkbox" checked={on} onChange={(e) => tick(row, e.target.checked)} />
                  <Listing t={t} row={row} />
                </label>
              </li>
            );
          })}
          <li className="row">
            <label className="tick">
              <input
                type="checkbox"
                checked={guess.none}
                onChange={(e) => onGuess({ ...guess, none: e.target.checked, ticks: [] })}
              />
              <span className="listing">None of these</span>
            </label>
          </li>
        </ul>
      </fieldset>
      <p className="actions">
        <button type="submit" className="button">
          Compare with the pipeline
        </button>
      </p>
    </form>
  );
}
