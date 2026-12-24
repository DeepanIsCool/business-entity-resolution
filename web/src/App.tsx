import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Picker } from "./components/Picker";
import { Walk } from "./components/Walk";
import { DEFAULT } from "./cases";
import { moveFrom, places } from "./move";
import { keepGuess, NO_GUESS, placeUrl, readGuess, readPlace, type Guess, type Place, type View } from "./state";
import { load, type CountryTrace, type Meta } from "./trace";

interface Loaded {
  meta: Meta;
  t: CountryTrace;
  row: number;
  id: string;
}

async function open(business: string): Promise<Loaded> {
  // The default business is in France, so its file can come at the same time as the index.
  if (business === DEFAULT) load("france.json").catch(() => {});
  const meta = await load<Meta>("meta.json");
  const listed = meta.businesses.find((b) => b[0] === business) ?? meta.businesses.find((b) => b[0] === DEFAULT)!;
  const t = await load<CountryTrace>(meta.countries[listed[3]]!.file);
  return { meta, t, id: listed[0], row: t.records.findIndex((r) => r[0] === listed[0]) };
}

export function App() {
  const [place, setPlace] = useState<Place>(() => readPlace(location.search));
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [guess, setGuess] = useState<Guess>(NO_GUESS);
  const [picking, setPicking] = useState(false);
  /** Set just before a step changes, used once the new step is on the page. */
  const before = useRef<Map<string, number> | null>(null);

  useEffect(() => {
    let current = true;
    setFailed(false);
    open(place.business).then(
      (next) => {
        if (!current) return;
        if (next.id !== place.business) {
          // An address with a business that does not exist opens the default one and says so in the address bar.
          const fixed = { business: next.id, view: "ask" } as const;
          history.replaceState(null, "", placeUrl(fixed));
          setPlace(fixed);
          return;
        }
        setGuess(readGuess(next.id));
        setLoaded(next);
      },
      () => current && setFailed(true),
    );
    return () => {
      current = false;
    };
  }, [place.business, attempt]);

  useEffect(() => {
    const back = () => {
      before.current = places();
      setPlace(readPlace(location.search));
    };
    addEventListener("popstate", back);
    return () => removeEventListener("popstate", back);
  }, []);

  const go = useCallback((next: Place) => {
    before.current = places();
    history.pushState(null, "", placeUrl(next));
    setPlace(next);
  }, []);

  const onGuess = (g: Guess) => {
    setGuess(g);
    keepGuess(place.business, g);
  };
  const onGo = (view: View) => {
    if (view === "decide" && !guess.compared) onGuess({ ...guess, compared: true });
    go({ business: place.business, view });
  };
  const onBusiness = (id: string, view: View) => {
    setPicking(false);
    if (id !== place.business || view !== place.view) go({ business: id, view });
  };

  const shown = loaded?.id === place.business ? loaded : null;
  useLayoutEffect(() => {
    const from = before.current;
    if (!shown || !from) return;
    before.current = null;
    const title = document.getElementById("step-title");
    title?.focus({ preventScroll: true });
    const steps = document.querySelector<HTMLElement>(".steps");
    if (title && steps) {
      const top = title.getBoundingClientRect().top;
      if (top < 0 || top > innerHeight * 0.75 || steps.getBoundingClientRect().top < 0) steps.scrollIntoView({ block: "start" });
    }
    moveFrom(from);
  }, [shown, place.view]);

  if (failed) {
    return (
      <div className="waiting" role="alert">
        <h1>The saved run did not load.</h1>
        <p>Check the connection, then try again.</p>
        <button type="button" className="button" onClick={() => setAttempt((n) => n + 1)}>
          Try again
        </button>
      </div>
    );
  }
  if (!shown) {
    return (
      <div className="waiting">
        <h1>Which of these listings belong to this business?</h1>
        <p role="status">Loading the listings.</p>
      </div>
    );
  }
  return (
    <>
      <Walk
        t={shown.t}
        meta={shown.meta}
        row={shown.row}
        view={place.view}
        guess={guess}
        onGo={onGo}
        onGuess={onGuess}
        onCompare={() => onGo("decide")}
        onBusiness={(id) => onBusiness(id, "decide")}
        onTryAnother={() => setPicking(true)}
      />
      {picking && <Picker meta={shown.meta} current={shown.id} onPick={(id) => onBusiness(id, "ask")} onClose={() => setPicking(false)} />}
    </>
  );
}
