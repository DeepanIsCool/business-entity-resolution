import { alphabetical, nameOf, type Business, type CountryTrace } from "../trace";
import { Listing } from "./Listing";
import { More } from "./More";
import { StepTitle } from "./StepTitle";

export function Rank({ t, b }: { t: CountryTrace; b: Business }) {
  const rows = b.kept.map(([row]) => row);
  const kept = new Set(rows);
  const dropped = alphabetical(t, b.found.map(([row]) => row).filter((row) => !kept.has(row)));
  return (
    <>
      <StepTitle>
        The ranker keeps {rows.length} and drops {dropped.length}.
      </StepTitle>
      <p className="step-text">
        A small LightGBM model orders the listings by how the search found them and how alike the names and addresses
        look. Only the first {rows.length} go on.
      </p>
      <More rows={rows}>
        {(shown) => (
          <ol className="rows">
            {shown.map((row, i) => (
              <li key={row} data-row={row} className="row row-ranked" tabIndex={-1}>
                <span className="rank">{i + 1}</span>
                <Listing t={t} row={row} />
              </li>
            ))}
          </ol>
        )}
      </More>
      {dropped.length > 0 && (
        <details className="dropped">
          <summary>See the {dropped.length} it dropped</summary>
          <ul>
            {dropped.map((row) => (
              <li key={row}>{nameOf(t, row)}</li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}
