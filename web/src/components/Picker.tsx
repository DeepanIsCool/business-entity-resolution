import { useEffect, useRef, useState } from "react";
import { CASES } from "../cases";
import { search } from "../search";
import type { Meta } from "../trace";

const LIMIT = 30;

interface Props {
  meta: Meta;
  current: string;
  onPick: (id: string) => void;
  onClose: () => void;
}

/** Another business to follow: six chosen ones, a search over all of them, or a random one. */
export function Picker({ meta, current, onPick, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [text, setText] = useState("");
  useEffect(() => {
    dialog.current!.showModal();
  }, []);

  const byId = new Map(meta.businesses.map((b) => [b[0], b]));
  const hits = search(meta.businesses, text);
  const random = (from: Meta["businesses"]) => {
    const others = from.filter((b) => b[0] !== current);
    onPick(others[Math.floor(Math.random() * others.length)]![0]);
  };

  return (
    <dialog ref={dialog} className="picker" aria-labelledby="picker-title" onClose={onClose} onClick={(e) => e.target === dialog.current && dialog.current?.close()}>
      <div className="picker-inside">
        <div className="picker-top">
          <h2 id="picker-title">Try another business</h2>
          <button type="button" className="link" onClick={() => dialog.current?.close()}>
            Close
          </button>
        </div>
        <label className="picker-search">
          <span>Search all {meta.businesses.length} by name, place or country</span>
          <input type="search" value={text} onChange={(e) => setText(e.target.value)} autoComplete="off" spellCheck={false} />
        </label>
        {text.trim() ? (
          <>
            <p role="status">
              {hits.length === 0
                ? "No business matches. Try part of a name, or a country: US, India or France."
                : hits.length > LIMIT
                  ? `${hits.length} found. The first ${LIMIT} are listed.`
                  : `${hits.length} found.`}
            </p>
            <ul className="picker-list">
              {hits.slice(0, LIMIT).map(([id, name, address, country]) => (
                <li key={id}>
                  <button type="button" onClick={() => onPick(id)}>
                    <strong>{name}</strong>
                    <span>
                      {address}, {country}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <>
            <ul className="picker-list">
              {CASES.map(({ id, shows }) => (
                <li key={id}>
                  <button type="button" onClick={() => onPick(id)} aria-current={id === current ? "true" : undefined}>
                    <strong>
                      {byId.get(id)![1]}, {byId.get(id)![3]}
                    </strong>
                    <span>{shows}</span>
                  </button>
                </li>
              ))}
            </ul>
            <p className="actions">
              <button type="button" className="button" onClick={() => random(meta.businesses)}>
                Any business
              </button>
              <button type="button" className="button is-quiet" onClick={() => random(meta.businesses.filter((b) => b[4] < 1))}>
                One with a mistake
              </button>
            </p>
          </>
        )}
      </div>
    </dialog>
  );
}
