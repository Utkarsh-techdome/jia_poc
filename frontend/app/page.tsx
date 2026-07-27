"use client";

import { useState } from "react";
import Lobby from "./Lobby";
import SetupScreen from "./SetupScreen";
import Interview from "./Interview";
import Results from "./Results";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND || "http://localhost:8000";

type Phase = "lobby" | "setup" | "interview" | "scoring" | "results";

export default function Home() {
  const [session] = useState(
    () => "sess-" + Math.random().toString(36).slice(2, 10),
  );
  const [name, setName] = useState("");
  const [phase, setPhase] = useState<Phase>("lobby");
  const [result, setResult] = useState<any>(null);

  // Lobby → register name, then show setup loader.
  async function startInterview(candidateName: string) {
    setName(candidateName);
    try {
      await fetch(`${BACKEND}/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session, name: candidateName }),
      });
    } catch {
      /* non-fatal */
    }
    setPhase("setup");
  }

  // Setup → IDE ready, enter interview.
  function onReady() {
    setPhase("interview");
  }

  // END → score, then results.
  async function endInterview() {
    setPhase("scoring");
    try {
      const res = await fetch(`${BACKEND}/score`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session }),
      });
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setResult({
        score: { out_of_10: 0, summary: "Could not compute the score." },
        metrics: {},
        conversation: [],
        code: {},
      });
    }
    setPhase("results");
  }

  if (phase === "lobby") return <Lobby onStart={startInterview} />;
  if (phase === "setup") return <SetupScreen backend={BACKEND} onReady={onReady} />;
  if (phase === "scoring") return <SetupScreen scoring onReady={() => {}} backend={BACKEND} />;
  if (phase === "results") return <Results result={result} candidate={name} />;
  return <Interview session={session} candidate={name} onEnd={endInterview} />;
}
