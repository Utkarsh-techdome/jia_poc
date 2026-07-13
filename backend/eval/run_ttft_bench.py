"""
TTFT / latency bench for the local llama.cpp interview LLM.

Reuses the same interview scripts and InterviewSession directive logic as
run_directive_eval.py — same growing conversation history, same real
[INTERVIEWER DIRECTIVE] prompts — but measures latency instead of scoring
compliance:

  - TTFT   (time to first streamed token, matches main.py's own metric)
  - total  (time to last token — full generation time)
  - tokens/sec

Streams exactly like production llm.py._stream_llamacpp (same temperature,
max_tokens, stream=True) so results reflect what a real interview turn sees.

Usage:
    python run_ttft_bench.py --model Qwen3-1.7B-Q4_K_M.gguf --label Q4_K_M
    python run_ttft_bench.py --model Qwen3-1.7B-Q4_K_M.gguf --label Q4_K_M --runs 3
"""
import sys
import json
import time
import asyncio
import argparse
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # backend/
sys.path.insert(0, str(Path(__file__).resolve().parent))         # backend/eval/

from openai import AsyncOpenAI
from interview_session import InterviewSession
from eval_scripts import SCRIPTS, candidate_answer

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Measured in docs/llm-avatar-scaling-plan.md Section 2.1 — OpenRouter,
# Llama-3.3-70B, real turn, warm pipeline. Used only as a reference line in
# the report, not as a pass/fail gate baked into the script.
CLOUD_BASELINE_TTFT_MS = 1600


def bucket_for(turn_idx: int, total: int) -> str:
    if turn_idx < total / 3:
        return "early"
    if turn_idx < 2 * total / 3:
        return "mid"
    return "late"


async def timed_completion(client: AsyncOpenAI, model: str, messages: list,
                            temperature: float, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    first_token_ms = None
    full_text = ""
    usage = None
    error = None

    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices:
                token = chunk.choices[0].delta.content
                if token:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - t0) * 1000
                    full_text += token
            if getattr(chunk, "usage", None):
                usage = chunk.usage
    except Exception as e:
        error = str(e)

    total_ms = (time.perf_counter() - t0) * 1000
    completion_tokens = usage.completion_tokens if usage else None
    tokens_approx = completion_tokens if completion_tokens is not None else len(full_text.split())
    tokens_per_sec = round(tokens_approx / (total_ms / 1000), 1) if total_ms > 0 else None

    return {
        "ttft_ms": round(first_token_ms, 1) if first_token_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "tokens": tokens_approx,
        "tokens_are_exact": completion_tokens is not None,
        "tokens_per_sec": tokens_per_sec,
        "response_chars": len(full_text),
        "error": error,
    }


async def run_script(client: AsyncOpenAI, model: str, script_name: str, questions: list,
                      temperature: float, max_tokens: int, run_num: int) -> list:
    session = InterviewSession()
    session.configure({
        "system_prompt": None,
        "greeting": "Hi! Thanks for joining today. To start, could you tell me a bit about yourself?",
        "questions": questions,
    })
    session.history.append({"role": "assistant", "content": session.greeting})

    records = []
    for i, expected_q in enumerate(questions):
        user_text = candidate_answer(i)
        session.history.append({"role": "user", "content": user_text})
        messages = session.build_llm_messages(user_text)

        timing = await timed_completion(client, model, messages, temperature, max_tokens)
        record = {
            "script": script_name,
            "run": run_num,
            "turn_idx": i,
            "bucket": bucket_for(i, len(questions)),
            "history_messages": len(messages),
            **timing,
        }
        records.append(record)

        status = "ERR" if timing["error"] else "ok"
        print(f"  [{script_name} run{run_num} #{i+1:>2}/{len(questions)}] {status}  "
              f"ttft={timing['ttft_ms']}ms  total={timing['total_ms']}ms  "
              f"tok/s={timing['tokens_per_sec']}")

        # Response text isn't retained here (timing-only), but history must
        # still grow with *something* so later turns see realistic context
        # length — reuse the expected question as a stand-in assistant turn.
        session.history.append({"role": "assistant", "content": expected_q})
        session.advance()

    return records


def pct(values: list, p: float) -> float:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(len(s) * p) - 1))
    return round(s[idx], 1)


def stats_for(records: list, key: str) -> dict:
    values = [r[key] for r in records if r[key] is not None]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": round(min(values), 1),
        "median": round(statistics.median(values), 1),
        "p95": pct(values, 0.95),
        "max": round(max(values), 1),
        "mean": round(statistics.mean(values), 1),
    }


def summarize(all_records: list) -> dict:
    ok_records = [r for r in all_records if not r["error"]]
    summary = {
        "total_turns": len(all_records),
        "errors": sum(1 for r in all_records if r["error"]),
        "ttft": stats_for(ok_records, "ttft_ms"),
        "total_latency": stats_for(ok_records, "total_ms"),
        "tokens_per_sec": stats_for(ok_records, "tokens_per_sec"),
        "by_bucket": {},
        "by_script": {},
    }
    for bucket in ("early", "mid", "late"):
        bucket_records = [r for r in ok_records if r["bucket"] == bucket]
        summary["by_bucket"][bucket] = {
            "ttft": stats_for(bucket_records, "ttft_ms"),
            "total_latency": stats_for(bucket_records, "total_ms"),
        }
    for script_name in {r["script"] for r in ok_records}:
        script_records = [r for r in ok_records if r["script"] == script_name]
        summary["by_script"][script_name] = {
            "ttft": stats_for(script_records, "ttft_ms"),
            "total_latency": stats_for(script_records, "total_ms"),
        }
    return summary


def write_report(label: str, model: str, base_url: str, summary: dict, out_path: Path):
    def row(name, s):
        if s.get("n", 0) == 0:
            return f"| {name} | 0 | — | — | — | — |"
        return f"| {name} | {s['n']} | {s['min']} | {s['median']} | {s['p95']} | {s['max']} |"

    ttft_median = summary["ttft"].get("median")
    vs_baseline = None
    if ttft_median is not None:
        vs_baseline = round(CLOUD_BASELINE_TTFT_MS / ttft_median, 1)

    lines = []
    lines.append(f"# TTFT / Latency Bench — {label}\n")
    lines.append(f"**Model:** `{model}`  ")
    lines.append(f"**Endpoint:** `{base_url}`  ")
    lines.append(f"**Scripts:** {', '.join(SCRIPTS.keys())}  ")
    lines.append(f"**Total turns:** {summary['total_turns']}  (errors: {summary['errors']})\n")
    lines.append("---\n")
    lines.append("## Overall (ms unless noted)\n")
    lines.append("| Metric | n | min | median | p95 | max |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(row("TTFT", summary["ttft"]))
    lines.append(row("Total generation time", summary["total_latency"]))
    lines.append(row("Tokens/sec", summary["tokens_per_sec"]))
    lines.append("")
    if vs_baseline is not None:
        lines.append(
            f"Reference: OpenRouter Llama-3.3-70B cloud baseline TTFT was "
            f"~{CLOUD_BASELINE_TTFT_MS}ms (docs/llm-avatar-scaling-plan.md §2.1). "
            f"Median local TTFT here is **{vs_baseline}x faster**.\n"
        )
    lines.append("## TTFT by conversation-history depth (does context growth slow first-token?)\n")
    lines.append("| Bucket | n | min | median | p95 | max |")
    lines.append("|---|---|---|---|---|---|")
    for bucket in ("early", "mid", "late"):
        lines.append(row(bucket, summary["by_bucket"][bucket]["ttft"]))
    lines.append("")
    lines.append("## TTFT by script\n")
    lines.append("| Script | n | min | median | p95 | max |")
    lines.append("|---|---|---|---|---|---|")
    for script_name, s in summary["by_script"].items():
        lines.append(row(script_name, s["ttft"]))
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {out_path}")


async def main():
    parser = argparse.ArgumentParser(description="TTFT/latency bench for the local interview LLM")
    parser.add_argument("--base-url", default="http://localhost:8080/v1")
    parser.add_argument("--model", required=True, help="Model name as reported by llama-server")
    parser.add_argument("--label", required=True, help="Short label for this run, e.g. Q4_K_M or Q8_0")
    parser.add_argument("--temperature", type=float, default=0.7, help="Matches production llm.py default")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Matches production llm.py default")
    parser.add_argument("--runs", type=int, default=1, help="Repeat the full script set N times for stabler percentiles")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key="none")

    print(f"\nTTFT / Latency Bench — {args.label}")
    print(f"Model: {args.model}  Endpoint: {args.base_url}")
    print("-" * 75)

    all_records = []
    for run_num in range(1, args.runs + 1):
        for script_name, questions in SCRIPTS.items():
            print(f"\n== {script_name} (run {run_num}/{args.runs}, {len(questions)} turns) ==")
            records = await run_script(
                client, args.model, script_name, questions,
                args.temperature, args.max_tokens, run_num,
            )
            all_records.extend(records)

    summary = summarize(all_records)

    raw_path = RESULTS_DIR / f"raw_ttft_{args.label}.json"
    raw_path.write_text(json.dumps({"summary": summary, "records": all_records}, indent=2), encoding="utf-8")
    print(f"\nRaw results written to {raw_path}")

    report_path = RESULTS_DIR / f"TTFT_REPORT_{args.label}.md"
    write_report(args.label, args.model, args.base_url, summary, report_path)

    print("\n" + "=" * 75)
    print(f" {args.label}: TTFT median={summary['ttft'].get('median')}ms  "
          f"p95={summary['ttft'].get('p95')}ms  total_median={summary['total_latency'].get('median')}ms")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(main())
