"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function Results({
  result,
  candidate,
}: {
  result: any;
  candidate: string;
}) {
  const score = result?.score?.out_of_10 ?? 0;
  const summary = result?.score?.summary ?? "";
  const metrics = result?.metrics ?? {};
  const conversation: any[] = result?.conversation ?? [];
  const code: Record<string, string> = result?.code ?? {};
  const manualEdits: any[] = result?.manual_edits ?? [];

  return (
    <div className="screen results-screen">
      <div className="results-inner">
        {/* Thank you + score header */}
        <div className="thankyou">
          <img src="/logo.png" alt="JIA" className="logo" />
          <h1 className="card-title">Thank you, {candidate}!</h1>
          <p className="card-sub">Your interview is complete. Here's your result.</p>
        </div>

        {/* Score card */}
        <div className="score-card">
          <div className="score-ring">
            <span className="score-num">{score}</span>
            <span className="score-den">/10</span>
          </div>
          <div className="score-body">
            <h3>Assessment</h3>
            <p>{summary}</p>
            <div className="metrics-row">
              <span>🔁 {metrics.iterations ?? 0} iterations</span>
              <span>📄 {metrics.files ?? 0} files</span>
              <span>✍ {metrics.manual_edits ?? 0} manual edits</span>
              <span>⬇ {metrics.total_input_tokens ?? 0} in</span>
              <span>⬆ {metrics.total_output_tokens ?? 0} out</span>
            </div>
          </div>
        </div>

        {/* Manual edits — what the candidate changed by hand */}
        {manualEdits.length > 0 && (
          <div className="edits-card">
            <h3>✍ Your manual edits <span className="edits-badge">+ code understanding</span></h3>
            <ul className="edits-list">
              {manualEdits.map((e, i) => (
                <li key={i}>
                  <code>{e.file}</code> — {e.summary}
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="results-cols">
          {/* Conversation replay */}
          <div className="results-col">
            <h3>Conversation</h3>
            <div className="convo">
              {conversation.length === 0 && <p className="card-sub">No conversation recorded.</p>}
              {conversation.map((m, i) => (
                <div key={i} className={`msg ${m.role}`}>
                  {m.role === "assistant" ? (
                    <div className="md"><ReactMarkdown remarkPlugins={[remarkGfm]}>{m.text || ""}</ReactMarkdown></div>
                  ) : (
                    m.text
                  )}
                  {m.files?.length ? (
                    <div className="ops">{m.files.map((f: string, j: number) => (
                      <span key={j} className="op file">{f}</span>
                    ))}</div>
                  ) : null}
                </div>
              ))}
            </div>
          </div>

          {/* Generated code */}
          <div className="results-col">
            <h3>Generated code</h3>
            <div className="code-list">
              {Object.keys(code).length === 0 && <p className="card-sub">No files generated.</p>}
              {Object.entries(code).map(([path, content]) => (
                <details key={path} className="code-file">
                  <summary>{path}</summary>
                  <pre>{content}</pre>
                </details>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
