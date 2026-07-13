# TTFT / Latency Bench — Q4_K_M

**Model:** `Qwen3-1.7B-Q4_K_M.gguf`  
**Endpoint:** `http://localhost:8080/v1`  
**Scripts:** backend_engineer, fullstack_engineer, data_analyst  
**Total turns:** 117  (errors: 0)

---

## Overall (ms unless noted)

| Metric | n | min | median | p95 | max |
|---|---|---|---|---|---|
| TTFT | 117 | 281.2 | 363.9 | 382.4 | 827.2 |
| Total generation time | 117 | 424.1 | 518.5 | 600.7 | 1093.6 |
| Tokens/sec | 117 | 12.8 | 27.0 | 32.8 | 37.9 |

Reference: OpenRouter Llama-3.3-70B cloud baseline TTFT was ~1600ms (docs/llm-avatar-scaling-plan.md §2.1). Median local TTFT here is **4.4x faster**.

## TTFT by conversation-history depth (does context growth slow first-token?)

| Bucket | n | min | median | p95 | max |
|---|---|---|---|---|---|
| early | 42 | 281.2 | 357.9 | 378.8 | 827.2 |
| mid | 39 | 346.0 | 363.2 | 383.4 | 385.9 |
| late | 36 | 345.6 | 369.2 | 381.1 | 388.4 |

## TTFT by script

| Script | n | min | median | p95 | max |
|---|---|---|---|---|---|
| fullstack_engineer | 39 | 288.0 | 360.2 | 375.3 | 380.9 |
| backend_engineer | 42 | 283.1 | 364.4 | 383.4 | 827.2 |
| data_analyst | 36 | 281.2 | 363.1 | 381.1 | 388.4 |
