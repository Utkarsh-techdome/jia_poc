"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND || "http://localhost:8000";
const IDE_URL = process.env.NEXT_PUBLIC_IDE_URL || "http://localhost:8443";
// The candidate's running app (Vite frontend). The Preview panel iframes this;
// it only renders once the candidate has started `pnpm dev` in the IDE terminal.
const PREVIEW_URL = process.env.NEXT_PUBLIC_PREVIEW_URL || "http://localhost:5173";

type Op = { kind: "file" | "run"; label: string };
type Message = { role: "user" | "assistant"; text: string; ops?: Op[] };

export default function Interview({
  session,
  candidate,
  onEnd,
}: {
  session: string;
  candidate: string;
  onEnd: () => void;
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const [chatWidth, setChatWidth] = useState(420);
  const [dragging, setDragging] = useState(false);

  // In-tab app preview: an overlay iframe to the running dev server (5173).
  // `previewNonce` bumps the iframe src to force a hard refresh on demand.
  const [showPreview, setShowPreview] = useState(false);
  const [previewNonce, setPreviewNonce] = useState(0);
  const refreshPreview = () => setPreviewNonce((n) => n + 1);

  // The Preview button appears ONLY once the candidate has started their UI
  // (Vite dev server on 5173). We ask the BACKEND to probe it (curl inside the
  // container) — a browser-side cross-origin probe from :9090 is unreliable.
  const [uiUp, setUiUp] = useState(false);
  useEffect(() => {
    let alive = true;
    const probe = async () => {
      try {
        const r = await fetch(`${BACKEND}/preview-status`, { cache: "no-store" });
        const j = await r.json();
        if (alive) setUiUp(!!j.up);
      } catch {
        if (alive) setUiUp(false);
      }
    };
    probe();
    const id = setInterval(probe, 3000);
    return () => { alive = false; clearInterval(id); };
  }, []);

  // If the dev server goes down while the preview overlay is open, close it so
  // the candidate isn't staring at a stale/cached frame of a dead server.
  useEffect(() => {
    if (!uiUp && showPreview) setShowPreview(false);
  }, [uiUp, showPreview]);
  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: MouseEvent) => {
      const w = Math.min(Math.max(e.clientX, 260), window.innerWidth - 320);
      setChatWidth(w);
    };
    const onUp = () => setDragging(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    document.body.style.userSelect = "none";
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      document.body.style.userSelect = "";
    };
  }, [dragging]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function send() {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    setMessages((m) => [...m, { role: "user", text }]);
    setBusy(true);
    setStatus("");
    const ops: Op[] = [];
    let replyText = "";
    try {
      const res = await fetch(`${BACKEND}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session, message: text, name: candidate }),
      });
      if (!res.ok || !res.body) throw new Error(`Backend ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";
        for (const frame of frames) {
          const line = frame.replace(/^data: /, "").trim();
          if (!line) continue;
          let ev: any;
          try { ev = JSON.parse(line); } catch { continue; }
          if (ev.type === "status") setStatus(ev.text);
          else if (ev.type === "file") {
            ops.push({ kind: "file", label: ev.ok === false ? `${ev.path} (failed)` : ev.path });
            setStatus(`Wrote ${ev.path}`);
          } else if (ev.type === "run") {
            ops.push({ kind: "run", label: `${ev.command} → exit ${ev.exit_code}` });
          } else if (ev.type === "reply") replyText = ev.text;
          else if (ev.type === "done") replyText = ev.reply || replyText;
        }
      }
      setMessages((m) => [
        ...m,
        { role: "assistant", text: replyText || (ops.length ? "Done." : "(no response)"), ops: ops.length ? [...ops] : undefined },
      ]);
    } catch (e: any) {
      setMessages((m) => [...m, { role: "assistant", text: `⚠ ${e.message || "request failed"}` }]);
    } finally {
      setStatus("");
      setBusy(false);
    }
  }

  return (
    <div className="app-shell">
      {/* Top header bar with END button */}
      <div className="topbar">
        <div className="topbar-brand">
          <img src="/logo.png" alt="JIA" className="topbar-logo" />
          <span>JIA Interview</span>
        </div>
        <div className="topbar-right">
          <span className="topbar-name">{candidate}</span>
          {uiUp && (
            <button
              className="btn-preview"
              onClick={() => { setShowPreview(true); refreshPreview(); }}
              title="Preview your running app"
            >
              ▸ Preview
            </button>
          )}
          <button className="btn-end" onClick={onEnd}>
            End Interview
          </button>
        </div>
      </div>

      {showPreview && (
        <div className="preview-overlay">
          <div className="preview-bar">
            <span className="preview-title">▸ App Preview</span>
            <span className="preview-hint">
              Showing <code>localhost:5173</code> — start it with <code>pnpm dev</code> if blank
            </span>
            <div className="preview-actions">
              <button className="btn-ghost" onClick={refreshPreview}>⟳ Refresh</button>
              <button className="btn-ghost" onClick={() => setShowPreview(false)}>✕ Close</button>
            </div>
          </div>
          <iframe
            key={previewNonce}
            className="preview-frame"
            src={`${PREVIEW_URL}/?_jia=${previewNonce}`}
            title="App Preview"
          />
        </div>
      )}

      <div className="split">
        <div className="chat" style={{ width: chatWidth, flex: `0 0 ${chatWidth}px` }}>
          <div className="chat-head">
            <h1>JIA · Coding Assistant</h1>
          </div>
          <div className="messages">
            {messages.length === 0 && (
              <div className="hint">
                Best of luck {candidate} with your interview!
              </div>
            )}
            {messages.map((m, i) => (
              <div key={i} className={`msg ${m.role}`}>
                {m.role === "assistant" ? (
                  <div className="md">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.text}</ReactMarkdown>
                  </div>
                ) : (
                  m.text
                )}
                {m.ops && (
                  <div className="ops">
                    {m.ops.map((op, j) => (
                      <span key={j} className={`op ${op.kind}`}>{op.label}</span>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {busy && (
              <>
                <div className="thinking" aria-label="thinking">
                  <span></span><span></span><span></span>
                </div>
                {status && <div className="status-line">{status}</div>}
              </>
            )}
            <div ref={messagesEndRef} />
          </div>
          <div className="composer">
            <textarea
              value={input}
              placeholder="Describe what to build, or ask a question…"
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            <button onClick={send} disabled={busy || !input.trim()}>Send</button>
          </div>
        </div>

        <div className={`divider ${dragging ? "dragging" : ""}`} onMouseDown={() => setDragging(true)} title="Drag to resize" />

        <div className="ide">
          <iframe
            src={IDE_URL}
            title="IDE"
            allow="clipboard-read; clipboard-write"
            style={{ pointerEvents: dragging ? "none" : "auto" }}
          />
        </div>
      </div>
    </div>
  );
}
