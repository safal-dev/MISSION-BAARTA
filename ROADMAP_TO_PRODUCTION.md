# Roadmap: 52.8% → 90%+ accuracy, and actually production-ready

Written 2026-11-28. Starting point: a fine-tuned Qwen2.5-1.5B selector at **52.8% real-voice
accuracy** (production GGUF) — real, measured, roughly double the best untrained baseline
(33.3%), but not yet good enough to answer real callers. This is the concrete plan to close that
gap, with honest pass/fail criteria at each step — not just "try more stuff."

**Rule for this whole roadmap, carried over from `TEST_RUN.md`:** report measured numbers only;
mark anything estimated as an estimate; don't change `sim/tests.json` (the 36 held-out eval
sentences) or the targets to make a milestone look passed.

## Milestone 1 — finish the training run that's already half-done
**Goal:** get a clean read on whether more data (876 examples vs round 1's 573) helps at all.
- Rerun round 2 training (crashed from an out-of-memory error at iteration 260/500 last time —
  see `DEVELOPER_HANDOFF.md` for why and the exact rerun command). Run it **alone**, nothing else
  memory-heavy going at the same time.
- Eval via `sim/eval_mlx_model.py` (fast, no GGUF needed) against both
  `results/sim_phone_t6_minsil02.json` and `results/g3_report_phone.json`.
- **Pass/fail**: does real-voice accuracy beat round 1's 69.4% (MLX-direct, pre-quantization)?
  If yes, continue to Milestone 2 with this adapter. If no (or marginal), skip straight to
  Milestone 3 — more of the same data clearly isn't the lever, something else is.

## Milestone 2 — get the real production number (not just the MLX-direct one)
**Goal:** confirm round 2 holds up after conversion, same as round 1 did (69.4% → 52.8%).
- Fuse against the 4-bit base (**not bf16** — see `DEVELOPER_HANDOFF.md` gotcha 2), dequantize
  properly (`sim/dequantize_model.py`), verify the dequantized version matches the MLX-direct
  number exactly before converting further, then convert → quantize → test for real via
  `llama-server` + `sim/g2_selector.py`.
- **Pass/fail target for this milestone alone**: ≥70% real-voice accuracy in the actual
  production GGUF. (Not 90% yet — that's the end goal, this just confirms the pipeline holds.)

## Milestone 3 — close the quantization gap
**Goal:** round 1 lost ~17 points of accuracy (69.4%→52.8%) purely from Q4_K_M quantization.
That's a bigger loss than it should be for a model this size.
- Re-quantize the same (working) fused model at Q5_K_M and Q8_0 instead of Q4_K_M, test both via
  `g2_selector.py`. The production target is ≤300ms and small, not "smallest possible" — Q8_0 at
  ~1.5GB is still a fine size for a dedicated server.
- **Pass/fail**: does a higher-quality quant recover most of that 17-point gap, while staying
  under the 300ms latency target? If yes, that quant level becomes the new default. If the
  latency budget doesn't allow it, note the tradeoff explicitly rather than quietly eating the
  accuracy loss.

## Milestone 4 — scale up training data meaningfully
**Goal:** if milestones 1-3 together still land short of 90%, the data itself is the bottleneck.
- Go well beyond 876 examples — aim for 2,000-3,000. Write more `tier_b`/`tier_c` seed phrases in
  `sim/train_seed.json` (still the weakest category even in round 2's set) and more paraphrases
  of the existing 15 answers for `tier_a` coverage.
- Consider generating noisy variants with `REPEATS_PER_SEED` raised from 5 to 8-10 in
  `sim/gen_training_data.py`, since Piper's non-determinism is what gives each repeat real
  variety (confirmed earlier in this project).
- **Pass/fail**: track accuracy vs. dataset size as you scale (573 → 876 → ~2,500). If accuracy
  keeps climbing with data, keep scaling. If it plateaus well under 90%, the bottleneck has
  moved from "not enough examples" to the model's capacity (next milestone) or the task framing
  itself (see Milestone 7).

## Milestone 5 — give the adapter more capacity
**Goal:** current LoRA only touches 8 of the model's layers at rank 8 — a narrow slice.
- Try `--num-layers -1` (all layers) and/or a higher rank. More trainable parameters, still a
  small fraction of the 1.5B total, so training time grows modestly, not dramatically.
- **Pass/fail**: does this meaningfully move accuracy versus Milestone 4's result at the same
  data size? If not, the bottleneck isn't capacity either — worth stepping back and reconsidering
  the base model choice (the brief named Gemma-4-E2B, Nepali-tuned Gemma-4-E2B, and Qwen 1.5B;
  all three could be retried with this same fine-tuning recipe, not just Qwen).

## Milestone 6 — fix the latency inconsistency (separate from accuracy, equally important)
**Goal:** both G1 (speech recognition) and now the selector LLM show the same unexplained
pattern — fast when the Mac is freshly started, meaningfully slower (up to ~2x) after sustained
use, with no root cause found yet (ruled out thermal throttling and noisy test data
specifically — see `results/SUMMARY.md`).
- Worth real, dedicated investigation before trusting this in production: longer repeated
  trials with memory/CPU profiling running alongside, testing with the laptop lid open vs
  closed, and testing on different hardware (this might be specific to this one Mac, or it
  might not be).
- **Pass/fail**: can you reproduce the slowdown reliably enough to isolate a cause? If it turns
  out to be laptop-specific (thermal, power management), a dedicated always-on server may simply
  not have this problem — worth testing on real server-class hardware before assuming it's a
  software bug that needs fixing.

## Milestone 7 — once accuracy and latency both clear their bars, re-run the full gate suite
**Goal:** confirm the overall go/no-go verdict actually flips to "pass."
- Re-run G1 (`sim/agent_sim.py`), G2 (`sim/g2_selector.py` against the winning model), and G3
  (`sim/g3_real_voice.py`) exactly as originally specified in `TEST_RUN.md`.
- **Pass/fail**: all three gates at their original targets (G1 ≤400ms p50, G2 ≥90% accuracy at
  ≤300ms, G3 ≥90% top-3 on real voice). This is the actual finish line for "ready to build."

## Beyond the gates — real product gaps, not yet started
These aren't optional polish; they're things the current prototype genuinely can't do yet, found
while building `sim/voice_demo.py`:
- **Tier B (composed answers) doesn't exist.** Everything tested so far only *selects* among 15
  fixed answers or falls back. A real agent needs to handle in-scope questions that don't match
  any fixed answer by actually generating a reply (using the business pack as context) — this is
  a different, harder capability than selection and hasn't been tested at all yet.
- **No barge-in, no multi-turn memory, no slot-filling** (name, phone number, appointment time)
  — `sim/voice_demo.py` is single-turn only, built just to hear the pipeline work end to end.
- **Concurrency is untested** — how many simultaneous calls one CPU server can actually sustain.
  Mentioned as a next step in the original `PLAN.md` and never measured.
- **Telephony realism** — real 8kHz phone-line audio (not just the `phone()` degradation
  simulation), real background noise, real callers who talk over each other or restart
  sentences mid-way.

## Suggested order
Milestones 1→3 first (cheap, fast, directly testable, likely to move the number quickly).
Milestone 6 can run in parallel any time (it's independent of model work). Milestones 4→5 are the
real time investment if 1-3 aren't enough on their own. Milestone 7 is the checkpoint that tells
you if it's actually done. The "beyond the gates" items are the real build — start those only
after Milestone 7 passes, not before; building a full product on a selector that's still wrong a
third of the time just means shipping that same error rate with extra steps.
