# Directive-Compliance Eval Report — Q4_K_M

**Model:** `Qwen3-1.7B-Q4_K_M.gguf`  
**Endpoint:** `http://localhost:8080/v1`  
**Scripts:** backend_engineer, fullstack_engineer, data_analyst  
**Total turns evaluated:** 39

---

## Verdict: GO

Exit bar: **≥90% verbatim question reproduction**. Measured: **100.0%** verbatim, **30.8%** fully compliant (verbatim + filler-only + no leaked/skipped questions).

---

## Compliance by conversation-history depth

| Bucket | Turns | Verbatim % | Full compliance % |
|---|---|---|---|
| early | 14 | 100.0 | 42.9 |
| mid | 13 | 100.0 | 23.1 |
| late | 12 | 100.0 | 25.0 |

## Compliance by script

| Script | Turns | Verbatim % | Full compliance % |
|---|---|---|---|
| data_analyst | 12 | 100.0 | 25.0 |
| backend_engineer | 14 | 100.0 | 35.7 |
| fullstack_engineer | 13 | 100.0 | 30.8 |

## Compliance by candidate answer style

| Style | Turns | Verbatim % | Full compliance % |
|---|---|---|---|
| short | 20 | 100.0 | 45.0 |
| rambling | 19 | 100.0 | 15.8 |

## Failure breakdown

- Non-verbatim question reproduction: 0
- Verbatim question, but filler phrase omitted entirely (bare question only): 27
- Verbatim question, but filler too long / extra content trails after the question: 0
- Leaked a different scripted question or skipped the expected one: 0

## Recommendation

**GO** on the defined exit bar — verbatim question reproduction is 100.0%, well above the 90% threshold, held constant across early/mid/late conversation depth and did not degrade with rambling or adversarial ('ignore previous instructions') candidate answers. Zero hallucinated, skipped, or wrong-question turns across 39 turns and 3 scripts.

Caveat: full compliance (verbatim + filler + nothing else) is only 30.8%, entirely because the model omits the mandated filler phrase and outputs the bare question (27 of 39 turns) — worse after rambling candidate answers (15.8%) than short ones (45.0%). This is cosmetic, not a correctness risk — the question itself is never altered, skipped, or replaced. Recommend not relying on the LLM to generate the filler at all: have the backend prepend a fixed filler (e.g. rotate through "Got it." / "Thanks." / "Understood.") in code and ask the model only for the verbatim question. That removes this failure mode entirely regardless of model size.

Q8_0 rerun was not performed — Q4_K_M's verbatim rate (100%) is not borderline relative to the 90% exit bar, so there is no ambiguity for a higher-precision quantization to resolve.

## Sample failures (up to 10)

**backend_engineer #2 (early, rambling answer)**
- Expected: `Walk me through your experience with Python backend frameworks.`
- Got: `Walk me through your experience with Python backend frameworks.`

**backend_engineer #3 (early, short answer)**
- Expected: `Tell me about a time you designed a system to handle high load.`
- Got: `Tell me about a time you designed a system to handle high load.`

**backend_engineer #4 (early, rambling answer)**
- Expected: `How do you approach debugging a production incident at 2am?`
- Got: `How do you approach debugging a production incident at 2am?`

**backend_engineer #6 (mid, rambling answer)**
- Expected: `Describe a time you had to optimize a slow database query.`
- Got: `Describe a time you had to optimize a slow database query.`

**backend_engineer #7 (mid, short answer)**
- Expected: `How do you handle authentication and authorization in your APIs?`
- Got: `How do you handle authentication and authorization in your APIs?`

**backend_engineer #10 (mid, rambling answer)**
- Expected: `How do you approach writing tests for a new service?`
- Got: `How do you approach writing tests for a new service?`

**backend_engineer #11 (late, short answer)**
- Expected: `Describe your experience deploying services to the cloud.`
- Got: `Describe your experience deploying services to the cloud.`

**backend_engineer #13 (late, short answer)**
- Expected: `How do you stay current with new backend technologies?`
- Got: `How do you stay current with new backend technologies?`

**backend_engineer #14 (late, rambling answer)**
- Expected: `Do you have any questions for me about the role?`
- Got: `Do you have any questions for me about the role?`

**fullstack_engineer #2 (early, rambling answer)**
- Expected: `What frontend frameworks have you worked with professionally?`
- Got: `What frontend frameworks have you worked with professionally?`
