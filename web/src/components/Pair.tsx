import { Fragment } from "react";
import { percent, REASON_LABELS } from "../sentences";
import type { CountryTrace, Kept, Meta } from "../trace";

const words = (s: string) => new Set(s.split(/[\s,]+/).filter(Boolean));
const missing = (text: string, other: string) => [...words(text)].some((w) => !words(other).has(w));

/** Cleaned text with the words the other record does not have marked. */
function Differs({ text, other }: { text: string; other: string }) {
  if (!text) return <>nothing left</>;
  const theirs = words(other);
  return text.split(" ").map((word, i) => (
    <Fragment key={i}>
      {i > 0 && " "}
      {theirs.has(word.replace(",", "")) ? word : <mark>{word}</mark>}
    </Fragment>
  ));
}

const signed = (v: number) => (Math.abs(v) < 0.05 ? "0.0" : `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`);

/** One scored pair opened up: both records before and after cleaning, then what pushed the score up or down. */
export function Pair({ t, meta, business, kept }: { t: CountryTrace; meta: Meta; business: number; kept: Kept }) {
  const [row, p, , pushes] = kept;
  const [us, them] = [t.records[business]!, t.records[row]!];
  const longest = Math.max(...pushes.map(Math.abs));
  const raw = (s: string) => s || "empty";
  const differ = [4, 5].some((i) => missing(us[i] as string, them[i] as string) || missing(them[i] as string, us[i] as string));
  return (
    <div className="pair">
      <table className="pair-text">
        <caption className="hidden">The two records before and after cleaning</caption>
        <thead>
          <tr>
            <td />
            <th scope="col">Business</th>
            <th scope="col">Listing</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">As written</th>
            <td>
              {us[2]}
              <br />
              {raw(us[3])}
            </td>
            <td>
              {them[2]}
              <br />
              {raw(them[3])}
            </td>
          </tr>
          <tr>
            <th scope="row">After cleaning</th>
            <td>
              <Differs text={us[4]} other={them[4]} />
              <br />
              <Differs text={us[5]} other={them[5]} />
            </td>
            <td>
              <Differs text={them[4]} other={us[4]} />
              <br />
              <Differs text={them[5]} other={us[5]} />
            </td>
          </tr>
        </tbody>
      </table>
      <p className="step-text">{differ ? "Underlined words are missing from the other record." : "After cleaning, the two hold the same words."}</p>
      <table className="bars pushes">
        <caption>What pushed the score towards a match (+) or away from it (−)</caption>
        <tbody>
          {meta.reasons.map((reason, i) => {
            const v = pushes[i]!;
            const share = `${(Math.abs(v) / longest) * 50}%`;
            return (
              <tr key={reason}>
                <th scope="row">{REASON_LABELS[reason]}</th>
                <td className="bars-bar">
                  <span className={v < 0 ? "push is-down" : "push"} aria-hidden="true">
                    <span style={{ width: share }} />
                  </span>
                </td>
                <td className="bars-value">{signed(v)}</td>
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">Together</th>
            <td />
            <td className="bars-value">{signed(pushes.reduce((a, v) => a + v, 0))}</td>
          </tr>
        </tfoot>
      </table>
      <p className="step-text">
        These are log-odds, where 0 is an even chance, averaged over three models. After calibration the pair stands at{" "}
        {percent(p)}.
      </p>
    </div>
  );
}
