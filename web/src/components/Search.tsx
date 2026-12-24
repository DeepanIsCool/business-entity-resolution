import { foundBy, wayLabel } from "../sentences";
import type { Business, CountryTrace, Meta } from "../trace";
import { Bar } from "./Bar";
import { Listing } from "./Listing";
import { More } from "./More";
import { StepTitle } from "./StepTitle";

const bits = (n: number) => n.toString(2).replaceAll("0", "").length;

export function Search({ t, b, meta }: { t: CountryTrace; b: Business; meta: Meta }) {
  const ways = new Map(b.found);
  const place = new Map(b.kept.map(([row], i) => [row, i]));
  const rows = [...ways.keys()].sort(
    (x, y) => bits(ways.get(y)!) - bits(ways.get(x)!) || (place.get(x) ?? 99) - (place.get(y) ?? 99),
  );
  const total = t.records.length - t.sources;
  return (
    <>
      <StepTitle>
        The search finds {b.found.length} of the {total} listings.
      </StepTitle>
      <p className="step-text">
        Comparing every business with every listing would take too long on the real data. So a listing goes on only if at
        least one of these six quick searches finds it.
      </p>
      <table className="bars finds">
        <caption className="hidden">Listings found by each search</caption>
        <tbody>
          {meta.found_by.map((way, i) => {
            const n = b.found.filter(([, w]) => (w >> i) & 1).length;
            return (
              <tr key={way}>
                <th scope="row">{wayLabel(way)}</th>
                <td className="bars-bar">
                  <Bar value={n / b.found.length} strong />
                </td>
                <td className="bars-value">{n}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="step-text">The listings found by the most searches come first.</p>
      <More rows={rows}>
        {(shown) => (
          <ul className="rows">
            {shown.map((row) => (
              <li key={row} data-row={row} className="row row-split" tabIndex={-1}>
                <Listing t={t} row={row} />
                <span className="row-side">{foundBy(meta, ways.get(row)!)}</span>
              </li>
            ))}
          </ul>
        )}
      </More>
    </>
  );
}
