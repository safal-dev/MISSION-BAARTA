# Go/no-go summary: 1-second Nepali voice agent, CPU only

Machine: Apple M4, 10 cores (4P+6E), 16 GB RAM, macOS 15.7.9. Full spec in `machine.txt`.

## Result table

| gate | target | measured | pass? |
|---|---|---|---|
| G1 text_ready p50 (phone) | <= 400 ms | 400-435 ms fresh (best: t=6 + min-silence 0.2); drifts to ~500-540 ms after ~2 min of sustained continuous use, same audio | borderline — pass when fresh, fails under sustained load (needs follow-up) |
| retrieval top-3 | >= 90 % | 92.9 % (26/28), real voice, phone-band (G3). ~93-96 % on synthetic voice (G1) | pass |
| G2 accuracy (ASR text) | >= 90 % | 30.6-33.3 % best model (Gemma-4-E2B, consistent on synthetic and real voice). Nepali fine-tune: 16.7 % (worse). Smallest model: degenerate (always answered "1", never recognized off-topic) | fail |
| G2 latency p50 | <= 300 ms | 126-130 ms (Gemma-4-E2B, reasoning off) | pass (but moot — accuracy fails) |
| projected tier-A response | <= 600 ms | ~400-450 ms when fresh | pass when fresh, same sustained-load caveat |
| projected tier-B response | <= 1000 ms | ~680 ms arithmetically; moot — G2 picks the wrong answer most of the time | fail (accuracy, not timing) |

## G1 — ASR speed: borderline pass, with a real caveat

Thread count made almost no difference (423-435 ms p50 across 2/4/6/8 threads — essentially
flat). The one tuning knob that helped: lowering `min_silence` from 0.25 to 0.2 s, which got
threads=6 to **400-406 ms p50** — right at the target, fresh.

**But repeated measurement of the identical audio showed real drift**: 400.6 ms → 404.5 ms →
507.5 ms across 3 back-to-back repeats with byte-identical input. This is not noisy test data
(I controlled for that — see "Bugs found" below) and not thermal throttling (macOS reported no
thermal warning). The cause wasn't root-caused in this run; it needs investigation before trusting
sustained throughput (a real deployment answers calls continuously, not once).

Clean (non-degraded) audio comfortably passes (274-331 ms p50), confirming the ASR+VAD pipeline
itself is fast enough — telephone-band noise plus the sustained-use drift are what push it over.

## G2 — selector LLM: fails, clearly, on all 3 candidates

Tested `Gemma-4-E2B-it` (base), `himalaya-ai/himalaya-gemma-4-e2b-it-gguf` (real Nepali fine-tune
of the same base — the other one named in the brief, `himalaya-ai/himalaya-gemma-4-e2b-it`, has
no GGUF, only safetensors), and `Qwen2.5-1.5B-Instruct` — all Q4_K_M, llama.cpp, CPU only.

| model | accuracy (ASR text) | accuracy (perfect text) | latency p50 |
|---|---|---|---|
| Gemma-4-E2B (reasoning off) | 30.6% | 52.8% | 126 ms |
| Gemma-4-E2B (reasoning on, budget 150) | still wrong on tested cases | — | 3,000+ ms (10x over budget) |
| Nepali fine-tune (himalaya-ai) | 16.7% | — | 126 ms |
| Qwen2.5-1.5B | 66.7% *(degenerate — see below)* | — | 351 ms (over budget) |

Baseline to beat, per TEST_RUN.md: always answering "1" scores 24/36 (67%). **Only Qwen's raw
number beat that, and only because it always answered "1" too** — it never once said "N" (in
scope, no match) or "X" (unrelated), even for "what's the cricket score" or "will it rain today."
It wasn't selecting; it was defaulting. Its real behavior is worse than the headline number, and
it's also too slow (351 ms vs the 300 ms target).

The Nepali fine-tune made things *worse*, not better — plausibly because fine-tuning shifted it
away from reliably following the "answer with exactly one character" instruction format.

Tried, per TEST_RUN.md's optimization order:
- **Reasoning on/off**: Gemma-4-E2B is a "thinking" model. With reasoning off it's fast but
  inaccurate; with reasoning on (even budget-capped at 150 tokens) it's still wrong on tested
  cases AND 10x over the latency budget. Neither mode works.
- **Few-shot examples** (one worked example per answer type: match, no-match, unrelated): made
  Qwen's accuracy worse (47.2%, down from the fake 66.7%) and slower, and it still never
  correctly caught an unrelated question.

Not tried (out of scope for this run, would need real engineering time): a dedicated small
classifier fine-tuned specifically on (ASR text, candidates) → label pairs, or replacing the
lexical router with an embedding-based one. Both are listed in TEST_RUN.md as next steps if this
gate failed, and this gate failed.

## G3 — real voice: passes

92.9% (26/28) on both clean and telephone-band audio, after fixing two bad recordings (one was
recorded far too quietly — a real mic-distance issue, not a pipeline problem; the other had an
unclear cause but recorded fine the second time). Confirms the ASR+VAD+retrieval pipeline
generalizes from synthetic TTS test audio to a real human voice — the part of the stack most
likely to break on real audio, didn't.

Re-ran the best G2 model (Gemma-4-E2B) against the real-voice report too: 33.3% accuracy,
consistent with the synthetic-audio result (30.6%) — confirms G2's failure is a real, robust
finding, not an artifact of synthetic test audio.

## Projected end-to-end response time

- **Tier A** (known-answer, cached audio, no LLM needed): text_ready (~420 ms fresh) + trivial
  routing + already-synthesized audio ≈ **~450 ms**. Comfortably under the 600 ms target, when
  fresh. Carries G1's sustained-load caveat.
- **Tier B** (needs the LLM to compose or select): text_ready (~420 ms) + G2 (~130 ms) + TTS
  first clause (~130 ms, measured in an earlier session) ≈ **~680 ms**. Fits the 1000 ms time
  budget on paper — but this number is not meaningful on its own, because the LLM step it depends
  on picks the right answer less than a third of the time. A fast wrong answer is not a win.

## Bugs found and fixed (not in original scope, but needed for any of this to be trustworthy)

1. `sim/live_asr.py`: VAD segment data was read *after* `vad.pop()`, which invalidates it —
   every detected speech segment silently came back zero-length. The first 9 test turns all
   returned "no speech detected" before this was caught. Fixed (read before pop).
2. Same bug pattern in `two_pass.py` (`TwoPass.feed()` and `.flush()`) — affects live
   mic/file mode too, not just this test. Fixed.
3. A race: `LiveASR.reset()` didn't invalidate an in-flight decode job from the *previous*
   utterance, so a slow worker-thread result could overwrite the next utterance's answer with
   stale text from the one before it. Fixed with a generation counter.
4. Confirmed Piper TTS is non-deterministic (same text → different audio length and waveform
   every call, no fixed seed) — this is why early repeated G1 runs looked inconsistent. Isolated
   by caching synthesized audio and replaying the *same* bytes across repeats (see G1 section).

## Recommendation: **optimise further, don't build yet**

Two of three gates have real, unresolved problems:

1. **G2 is the hard blocker.** No small CPU model tested can reliably tell "this answers the
   caller" from "this doesn't" from "this is unrelated" — not even close, and tuning (reasoning
   mode, few-shot) made it worse, not better. This needs real work, not a config tweak:
   - Fine-tune a small model specifically on (ASR text, 3 candidates) → label, using the business
     pack to generate a few thousand synthetic training examples — this is the one approach from
     TEST_RUN.md's own optimization list not yet tried, and the most likely to actually work,
     since the problem looks like "doesn't understand the task format," which base instruction-
     following doesn't fix.
   - Or: replace the LLM selector entirely with a more capable text classifier / embedding
     threshold approach for tier-A matching (already works well via the lexical router — 92.9% on
     real voice), and reserve the LLM only for tier B (composing a reply), where it may do better
     since generating fluent text plays to an LLM's actual strength, unlike forced-choice
     classification with a tiny token budget.
2. **G1's sustained-load drift needs root-causing before trusting it**, even though the fresh
   number is right at target. A phone agent answers calls continuously; if this Mac (or the
   eventual server) slows by 25%+ after 2 minutes of real use, that's a production outage risk,
   not a rounding error. Worth an hour of focused investigation (memory profiling, longer-running
   repeated trials, checking for thermal throttling with the lid open vs closed, testing on
   different hardware) before assuming it will be fine on a dedicated server.
3. **G3 is good news and validates the foundation**: speech recognition + simple retrieval
   generalizes from synthetic test audio to real voice, on phone-call-quality audio. The ASR
   layer is not the risk here — the decision-making layer (G2) is.

Net: the hard part (understanding + deciding) is not solved yet; the easier part (hearing +
matching) is solved and holds up on real audio. Don't build the full product on top of today's
selector approach — it would ship an agent that gives the wrong answer roughly 2 times out of 3.
