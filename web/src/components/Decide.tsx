import type { MouseEvent } from "react";
import { f05 } from "../f05";
import { count, decision, note } from "../sentences";
import { answered, placeUrl, type Guess } from "../state";
import { byProbability, shortlist, type Business, type CountryTrace, type Meta } from "../trace";
import { Bar } from "./Bar";
import { Listing } from "./Listing";
import { StepTitle } from "./StepTitle";

interface Props {
  t: CountryTrace;
  b: Business;
  meta: Meta;
  guess: Guess;
  onBusiness: (id: string) => void;
}

const Cell = ({ yes }: { yes: boolean }) => <td className={yes ? "vote is-yes" : "vote"}>{yes ? "yes" : "no"}</td>;

export function Decide({ t, b, meta, guess, onBusiness }: Props) {
  const { took, why } = decision(t, b);
  const sizes = b.expected.slice(0, Math.max(b.chosen.length + 2, 4));
  const six = shortlist(b);
  const order = byProbability(b).map(([row]) => row);
  const rows = [...new Set([...b.chosen, ...six, ...b.answer])].sort(
    (x, y) => Number(b.chosen.includes(y)) - Number(b.chosen.includes(x)) || (order.indexOf(x) + 1 || 99) - (order.indexOf(y) + 1 || 99),
  );
  const took_part = answered(guess);
  const yours = f05(guess.ticks, b.answer);
  const same = took_part && guess.ticks.length === b.chosen.length && guess.ticks.every((r) => b.chosen.includes(r));
  const visit = (id: string) => (e: MouseEvent) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    onBusiness(id);
  };
  return (
    <>
      <StepTitle>{took}</StepTitle>
      <p className="step-text">
        It takes as many as give the highest expected F0.5, a score from 0 to 1 that counts a wrong match as worse than a
        missed one. {why}
      </p>
      <table className="bars sizes">
        <caption className="hidden">Expected F0.5 by the number of listings taken</caption>
        <tbody>
          {sizes.map((v, n) => {
            const best = n === b.chosen.length;
            return (
              <tr key={n} className={best ? "is-best" : undefined}>
                <th scope="row">Take {count(n)}</th>
                <td className="bars-bar">
                  <Bar value={v} strong={best} />
                </td>
                <td className="bars-value">{v.toFixed(2)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <table className="votes">
        <caption className="hidden">Who took which listing</caption>
        <thead>
          <tr>
            <th scope="col">Listing</th>
            {took_part && <th scope="col">You</th>}
            <th scope="col">Pipeline</th>
            <th scope="col">Answer</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const n = note(t, b, row);
            return (
              <tr key={row} data-row={row} className={b.chosen.includes(row) ? "is-taken" : undefined}>
                <th scope="row">
                  <Listing t={t} row={row} />
                  {n && (
                    <span className={n.mistake ? "note is-mistake" : "note"}>
                      {n.before}{" "}
                      {n.rival && (
                        <a href={placeUrl({ business: n.rival.id, view: "decide" })} onClick={visit(n.rival.id)}>
                          {n.rival.name} at {n.rival.street}
                        </a>
                      )}
                      {n.after}
                    </span>
                  )}
                </th>
                {took_part && (six.includes(row) ? <Cell yes={guess.ticks.includes(row)} /> : <td className="vote">not shown</td>)}
                <Cell yes={b.chosen.includes(row)} />
                <Cell yes={b.answer.includes(row)} />
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">F0.5 for this business</th>
            {took_part && <td className="vote">{yours.toFixed(2)}</td>}
            <td className="vote">{b.f05.toFixed(2)}</td>
            <td />
          </tr>
        </tfoot>
      </table>
      {same && <p className="step-text">You and the pipeline took the same listings.</p>}
      <p className="step-text is-small">
        {meta.power !== 1 &&
          `Before deciding, this run raises each probability to the power ${meta.power}, which lowers the doubtful ones. That setting was chosen on the training businesses. `}
        The answer is known because the listings were generated.
      </p>
    </>
  );
}
