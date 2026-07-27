"use client";

import { useEffect, useRef } from "react";

/**
 * Full-screen loader. Two modes:
 *  - setup (default): polls GET /ready until the IDE container answers, then
 *    calls onReady() to reveal the interview.
 *  - scoring: just shows an "Evaluating…" loader (no polling; parent drives).
 */
export default function SetupScreen({
  backend,
  onReady,
  scoring = false,
}: {
  backend: string;
  onReady: () => void;
  scoring?: boolean;
}) {
  const done = useRef(false);
  useEffect(() => {
    if (scoring) return; // parent controls the transition out of scoring
    let stop = false;
    async function poll() {
      while (!stop && !done.current) {
        try {
          const r = await fetch(`${backend}/ready`);
          const d = await r.json();
          if (d.ready) {
            done.current = true;
            onReady();
            return;
          }
        } catch {
          /* keep polling */
        }
        await new Promise((res) => setTimeout(res, 1500));
      }
    }
    poll();
    return () => {
      stop = true;
    };
  }, [backend, onReady, scoring]);

  return (
    <div className="screen center">
      <div className="loader-box">
        <img src="/logo.png" alt="JIA" className="logo" />
        <div className="thinking big" aria-label="loading">
          <span></span>
          <span></span>
          <span></span>
        </div>
        <h2 className="loader-title">
          {scoring ? "Evaluating your interview…" : "Setting up your environment…"}
        </h2>
        <p className="card-sub">
          {scoring
            ? "Scoring your prompts and bundling your work. This takes a few seconds."
            : "Preparing your IDE and tools. This usually takes a few seconds."}
        </p>
      </div>
    </div>
  );
}
