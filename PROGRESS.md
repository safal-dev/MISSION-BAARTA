# Progress tracker — 1-second Nepali voice agent go/no-go test

Scope: answer one question — can this run on CPU at ~1s response time? Three gates
(G1 ASR speed, G2 LLM selector speed+accuracy, G3 real voice). Not building the product.
Full detail in `TEST_RUN.md`. This file is just the tracker — I'll keep it updated.

## Milestones

| # | Step | Status | Notes |
|---|---|---|---|
| 0 | Setup (venv, models, machine.txt, llama.cpp binary) | ✅ done | |
| 0b | *(unplanned)* found + fixed 2 real bugs in the VAD code | ✅ done | see "Bugs found" below — would have silently broken every result |
| 1 | **G1** — ASR speed, threads 2/4/6/8 + clean run | 🔄 running in background | ~20-25 min compute, started 16:40ish |
| 2a | **G2** prep — verify + download 3 GGUF models | 🔄 in progress | verifying real HF repos myself (one earlier "verified" repo turned out fake — see below) |
| 2b | **G2** — run selector test against all 3 models | ⬜ not started | depends on 2a |
| 3a | **G3** — write `record_clips.py` + `g3_real_voice.py` | ⬜ not started | my work, ~15 min |
| 3b | **G3** — you record 36 short clips | ⬜ not started | **your time** — I'll ping you when scripts are ready |
| 3c | **G3** — run real-voice test + selector on it | ⬜ not started | depends on 3a+3b |
| 4 | Fill `TEST_RUN.md` table + write `results/SUMMARY.md` | ⬜ not started | final deliverable |

## Rough time budget from here
- G1 finishing: ~15-20 min
- G2 downloads (~8GB total) + testing 3 models: ~30-40 min
- G3 scripts: ~15 min of my time, then it's on you to record (however long that takes)
- G3 run + final summary: ~20-25 min
- **Total hands-off time: ~1.5-2 hrs**, plus however long your recording takes

## Bugs found so far (not part of the original scope, but had to fix to get real numbers)
1. `sim/live_asr.py` — VAD segment was read *after* being popped, which silently zeroed every
   detected speech segment. Every one of the first 9 test turns came back "no speech detected"
   before this was caught. Fixed.
2. Same bug pattern in `two_pass.py` (affects live mic/file mode too). Fixed.
3. A race: `LiveASR.reset()` didn't invalidate an in-flight decode job from the *previous*
   utterance, so a slow worker-thread result could overwrite the next utterance's answer with
   stale text. Fixed with a generation counter.
4. The G2 "Nepali fine-tune" repo from earlier research (`voidash/gemma-helpdesk-v2-e2b`) turned
   out **not to exist** (404) when I checked it myself. Good news: the *actual* named model
   (`himalaya-ai/himalaya-gemma-4-e2b-it-gguf`) does have a ready GGUF after all — using that.

## Last update
2026-11-27, ~16:45 — G1 benchmark running, about to kick off G2 model downloads.
