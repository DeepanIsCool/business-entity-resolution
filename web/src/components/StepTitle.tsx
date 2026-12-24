import type { ReactNode } from "react";

/** The step's first sentence. It takes the focus when a step opens, so a screen reader starts there. */
export const StepTitle = ({ children }: { children: ReactNode }) => (
  <h2 className="step-title" id="step-title" tabIndex={-1}>
    {children}
  </h2>
);
