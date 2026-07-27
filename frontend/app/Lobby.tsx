"use client";

import { useState } from "react";

export default function Lobby({ onStart }: { onStart: (name: string) => void }) {
  const [name, setName] = useState("");
  return (
    <div className="screen center">
      <div className="card">
        <img src="/logo.png" alt="JIA" className="logo" />
        <h1 className="card-title">JIA · AI Coding Interview</h1>
        <p className="card-sub">
          You'll build a small app by instructing an AI assistant. Be specific —
          you're judged on how well you drive the AI.
        </p>
        <label className="field-label">Your name</label>
        <input
          className="field"
          value={name}
          autoFocus
          placeholder="e.g. Arbaaz"
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && name.trim()) onStart(name.trim());
          }}
        />
        <button
          className="btn-primary"
          disabled={!name.trim()}
          onClick={() => onStart(name.trim())}
        >
          Take Interview
        </button>
      </div>
    </div>
  );
}
