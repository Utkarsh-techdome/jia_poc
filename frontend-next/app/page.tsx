"use client";

import { useState } from "react";
import InterviewRoom from "./InterviewRoom";

const TOKEN_SERVER =
  process.env.NEXT_PUBLIC_TOKEN_SERVER || "http://localhost:8001";

type Conn = { url: string; token: string; room: string };

export default function Home() {
  const [name, setName] = useState("");
  const [conn, setConn] = useState<Conn | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function start() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${TOKEN_SERVER}/join`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ candidate_name: name || "Candidate" }),
      });
      if (!res.ok) throw new Error(`Token server returned ${res.status}`);
      const data = await res.json();
      setConn({ url: data.url, token: data.token, room: data.room });
    } catch (e: any) {
      setError(e.message || "Failed to reach the token server.");
    } finally {
      setLoading(false);
    }
  }

  if (conn) {
    return (
      <InterviewRoom
        serverUrl={conn.url}
        token={conn.token}
        room={conn.room}
        onLeave={() => setConn(null)}
      />
    );
  }

  return (
    <div className="center">
      <div className="card">
        <h1>AI Interview</h1>
        <p className="subtitle">
          You&apos;ll speak with Jia, your AI interviewer. Make sure your mic is on.
        </p>
        <label htmlFor="name">Your name</label>
        <input
          id="name"
          type="text"
          value={name}
          placeholder="e.g. Arbaaz"
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && start()}
        />
        <button className="primary" onClick={start} disabled={loading}>
          {loading ? "Connecting…" : "Start interview"}
        </button>
        {error && (
          <p style={{ color: "var(--danger)", marginTop: 14, fontSize: "0.9rem" }}>
            {error}
          </p>
        )}
      </div>
    </div>
  );
}
