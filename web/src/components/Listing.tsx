import { addressOf, nameOf, type CountryTrace } from "../trace";

/** One record the way a directory prints it: the name, then the address. */
export function Listing({ t, row }: { t: CountryTrace; row: number }) {
  const address = addressOf(t, row);
  return (
    <span className="listing">
      <span className="listing-name">{nameOf(t, row)}</span>
      <span className={address ? "listing-address" : "listing-address is-empty"}>{address || "No address given"}</span>
    </span>
  );
}
