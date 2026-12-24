import type { MouseEvent } from "react";
import { count } from "../sentences";
import { placeUrl, STEPS, type Step, type View } from "../state";
import type { Business } from "../trace";

const TITLES: Record<Step, string> = { search: "Search", rank: "Rank", score: "Score", decide: "Decide" };

interface Props {
  id: string;
  b: Business;
  view: View;
  /** Whether the visitor has seen the decision. Until then its count would give the answer away. */
  revealed: boolean;
  onGo: (view: View) => void;
}

export function StepNav({ id, b, view, revealed, onGo }: Props) {
  const counts: Record<Step, string> = {
    search: `${b.found.length} found`,
    rank: `${b.kept.length} kept`,
    score: `${b.kept.length} scored`,
    decide: revealed ? `${count(b.chosen.length)} taken` : "which to take",
  };
  const open = (step: Step) => (e: MouseEvent) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    onGo(step);
  };
  return (
    <nav className="steps" aria-label="Steps of the pipeline">
      <ol>
        {STEPS.map((step) => (
          <li key={step}>
            <a href={placeUrl({ business: id, view: step })} aria-current={view === step ? "step" : undefined} onClick={open(step)}>
              <strong>{TITLES[step]}</strong> <span>{counts[step]}</span>
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
