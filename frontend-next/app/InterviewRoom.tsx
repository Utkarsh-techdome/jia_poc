"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  LiveKitRoom,
  RoomAudioRenderer,
  BarVisualizer,
  useVoiceAssistant,
  useTranscriptions,
  useRoomContext,
  useLocalParticipant,
  useStartAudio,
} from "@livekit/components-react";
import { RoomEvent } from "livekit-client";

// AgentState isn't re-exported from a stable path across versions; the union is
// small and stable, so we define it locally for the label/dot helpers.
type AgentState =
  | "disconnected"
  | "connecting"
  | "initializing"
  | "pre-connect-buffering"
  | "listening"
  | "thinking"
  | "speaking"
  | "idle"
  | "failed";

type Props = {
  serverUrl: string;
  token: string;
  room: string;
  onLeave: () => void;
};

type Transcript = {
  progress: string;
  finished: boolean;
  data: {
    candidate_name: string | null;
    total_questions: number;
    completed: boolean;
    qa: Array<{
      question_id: string;
      category: string;
      question: string;
      answer: string;
      followups: Array<{ question: string; answer: string }>;
    }>;
  };
};

export default function InterviewRoom({ serverUrl, token, room, onLeave }: Props) {
  return (
    <LiveKitRoom
      serverUrl={serverUrl}
      token={token}
      connect
      audio
      video={false}
      onDisconnected={onLeave}
    >
      <RoomAudioRenderer />
      <Stage room={room} onLeave={onLeave} />
    </LiveKitRoom>
  );
}

const STATE_LABEL: Record<string, string> = {
  disconnected: "Disconnected",
  connecting: "Connecting",
  initializing: "Connecting",
  "pre-connect-buffering": "Preparing",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
  idle: "Idle",
  failed: "Connection failed",
};

function dotClassFor(state: AgentState | string): string {
  switch (state) {
    case "listening":
      return "state-listening";
    case "speaking":
      return "state-speaking";
    case "thinking":
      return "state-thinking";
    default:
      return "state-idle";
  }
}

// Banner + button shown when the browser blocked audio autoplay. Clicking it
// (a user gesture) unblocks playback so the candidate can hear the agent.
function EnableSoundBanner() {
  const room = useRoomContext();
  const { canPlayAudio, mergedProps } = useStartAudio({ room, props: {} });
  if (canPlayAudio) return null;
  return (
    <div className="sound-banner">
      <span>🔇 Audio is blocked by your browser.</span>
      <button {...mergedProps} className="primary sound-btn">
        Enable sound
      </button>
    </div>
  );
}

function Stage({ room, onLeave }: { room: string; onLeave: () => void }) {
  const { state, agentTranscriptions, audioTrack } = useVoiceAssistant();
  const rc = useRoomContext();
  const { localParticipant } = useLocalParticipant();
  const localIdentity = localParticipant?.identity;

  const userTranscriptions = useTranscriptions(
    localIdentity ? { participantIdentities: [localIdentity] } : undefined,
  );
  const userIsForming = state === "listening";

  const [transcript, setTranscript] = useState<Transcript | null>(null);

  useEffect(() => {
    if (!rc) return;
    const onData = (
      payload: Uint8Array,
      _participant?: unknown,
      _kind?: unknown,
      topic?: string,
    ) => {
      if (topic !== "transcript") return;
      try {
        const msg = JSON.parse(new TextDecoder().decode(payload));
        if (msg.type === "transcript") setTranscript(msg as Transcript);
      } catch {
        /* ignore malformed frames */
      }
    };
    rc.on(RoomEvent.DataReceived, onData);
    return () => {
      rc.off(RoomEvent.DataReceived, onData);
    };
  }, [rc]);

  // Show the candidate's FULL speech for the CURRENT question — accumulate all
  // final segments (Sarvam sends each utterance as its own stream), but reset
  // when the question advances so Q2's panel doesn't still show Q1's words.
  const progress = transcript?.progress ?? "";
  const baselineIdsRef = useRef<Set<string>>(new Set());
  const lastProgressRef = useRef<string>("");
  useEffect(() => {
    if (progress && progress !== lastProgressRef.current) {
      // New question: everything spoken so far belongs to prior questions.
      baselineIdsRef.current = new Set(
        userTranscriptions.map((t, i) => t.streamInfo?.id ?? String(i)),
      );
      lastProgressRef.current = progress;
    }
  }, [progress, userTranscriptions]);

  const accumulatedUserText = useMemo(() => {
    const parts: string[] = [];
    userTranscriptions.forEach((t, i) => {
      const id = t.streamInfo?.id ?? String(i);
      if (!baselineIdsRef.current.has(id)) parts.push(t.text);
    });
    return parts.join(" ").trim();
  }, [userTranscriptions, progress]);

  // The AI question shown: prefer the latest thing the agent actually spoke
  // (covers follow-ups + free-form lines); fall back to the current question
  // from the worker's transcript data so text appears even before audio sync.
  const spokenLine = agentTranscriptions?.length
    ? agentTranscriptions[agentTranscriptions.length - 1].text
    : "";
  const currentQuestionFromData = useMemo(() => {
    if (!transcript) return "";
    // The current question = first one without a recorded answer yet.
    const q =
      transcript.data.qa.find((x) => !x.answer) ??
      transcript.data.qa[transcript.data.qa.length - 1];
    return q?.question ?? "";
  }, [transcript]);
  const aiQuestion = spokenLine || currentQuestionFromData || "…";

  const finished = transcript?.finished;

  function downloadJson() {
    if (!transcript) return;
    const blob = new Blob([JSON.stringify(transcript.data, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `interview-${room}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="interview">
      <div className="topbar">
        <div className="badge">
          <span className={`state-dot ${dotClassFor(state)}`} />
          {STATE_LABEL[state] || state}
        </div>
        <div className="badge">
          {transcript ? `Question ${transcript.progress}` : "Starting…"}
        </div>
        <button className="ghost" onClick={onLeave}>
          Leave
        </button>
      </div>

      <div style={{ gridColumn: "1 / -1" }}>
        <EnableSoundBanner />
      </div>

      {/* Left: what the AI is asking (text of the spoken question) */}
      <div className="panel">
        <h2>Interviewer</h2>
        <div className="ai-question">{aiQuestion}</div>
        {audioTrack && (
          <div className="viz">
            <BarVisualizer
              state={state}
              trackRef={audioTrack}
              barCount={7}
              options={{ minHeight: 8 }}
            />
          </div>
        )}
      </div>

      {/* Right: candidate speech. Sarvam STT is final-only (no word-by-word
          partials), so while the candidate is speaking we show a clear
          "listening" pulse, then drop in the transcript once they pause. */}
      <div className="panel">
        <h2>You {userIsForming ? "(listening…)" : ""}</h2>
        <div className="live-text">
          {accumulatedUserText ? (
            <span>
              {accumulatedUserText}
              {userIsForming && <span className="listening-pulse"> ▍</span>}
            </span>
          ) : userIsForming ? (
            <span className="listening-pulse">
              Listening<span className="dot">.</span>
              <span className="dot">.</span>
              <span className="dot">.</span>
            </span>
          ) : (
            <span className="interim">Your answer will appear here after you speak.</span>
          )}
        </div>
      </div>

      {/* Full width: running Q&A record → final result */}
      <div className="panel" style={{ gridColumn: "1 / -1" }}>
        <h2>{finished ? "Interview complete — transcript" : "Transcript so far"}</h2>
        {transcript ? (
          <>
            <div className="qa-list">
              {transcript.data.qa
                .filter((q) => q.answer || q.followups.length)
                .map((q) => (
                  <div className="qa-item" key={q.question_id}>
                    <div className="cat">{q.category}</div>
                    <div className="q">{q.question}</div>
                    <div className="a">{q.answer || "—"}</div>
                    {q.followups.map((f, i) => (
                      <div className="fu" key={i}>
                        <div className="q">↳ {f.question}</div>
                        <div className="a">{f.answer || "—"}</div>
                      </div>
                    ))}
                  </div>
                ))}
            </div>
            {finished && (
              <>
                <div className="result-actions">
                  <button className="ghost" onClick={downloadJson}>
                    Download JSON
                  </button>
                </div>
                <pre className="json">{JSON.stringify(transcript.data, null, 2)}</pre>
              </>
            )}
          </>
        ) : (
          <p style={{ color: "var(--muted)" }}>Waiting for the first answer…</p>
        )}
      </div>
    </div>
  );
}
