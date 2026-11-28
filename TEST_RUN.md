# START HERE - one test run on the Mac (for Claude Code)

Goal of this run: decide go / no-go for the 1-second CPU voice agent. Read CLAUDE.md and PLAN.md
for background. Do the steps in order, save all outputs under `results/`, and finish by filling
the table at the bottom. Do not start building the product in this run.

## Step 0 - setup (once)
```bash
chmod +x setup.sh && ./setup.sh          # venv, sherpa-onnx 2.0.1, onnxruntime, piper-tts, models
mkdir -p results
V=models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx
```
Record the machine: chip, core count, RAM, macOS version.

## Step 1 - G1: ASR speed (the simulation, real time, ~5 min per run)
```bash
for t in 2 4 6 8; do
  .venv/bin/python sim/agent_sim.py --voice $V --threads $t --out results/sim_phone_t$t.json
done
.venv/bin/python sim/agent_sim.py --voice $V --threads <best> --clean --out results/sim_clean.json
```
Read `summary.text_ready_ms.p50` (ASR text ready after the caller stops).
**PASS: p50 <= 400 ms** on telephone-band audio. Reference (2 slow vCPU): 1102 ms.
Also note `retrieval_on_asr_text` (reference: top-1 24/28, top-3 26/28) and `false_cutoffs` (0).

## Step 2 - G2: selector LLM
```bash
brew install llama.cpp
# models (GGUF, Q4_K_M) - test in this order, smallest that passes wins:
#   A) Gemma 4 E2B instruct   B) a Nepali fine-tune of Gemma 4 E2B (e.g. himalaya-ai)   C) a ~1B model
llama-server -hf <repo>:Q4_K_M -c 2048 -t <threads> --port 8080 &
.venv/bin/python sim/g2_selector.py --report results/sim_phone_t<best>.json
.venv/bin/python sim/g2_selector.py --report results/sim_phone_t<best>.json --perfect-text
```
**PASS: accuracy >= 90 % and latency p50 <= 300 ms.** Baseline to beat: always answering "1"
scores 24/36 (67 %). `--perfect-text` shows how much of the error is ASR noise vs the LLM.
Check the exact GGUF repo names on Hugging Face before downloading; do not guess them.

## Step 3 - G3 (only if G1 and G2 pass): real voice
Ask Samreshan to record 20+ short caller sentences (his own voice, phone mic, Nepali/Nepanglish)
matching intents in sim/business_pack.json. Run them through LiveASR + router; target: the right
answer in top-3 for >= 90 %.

## If a gate fails - what to optimise, in this order
### G1 fails (ASR too slow)
1. Thread count (done above); pin to performance cores.
2. onnxruntime CoreML execution provider for the 300M model (measure; fall back if unstable).
3. Non-quantised or fp16 model instead of int8: on Apple Silicon int8 can be SLOWER than float.
   Download `...300M-ctc-2025-11-12` (non-int8) and compare.
4. Decode less audio: cap the utterance window, decode only the tail after the last pause and
   keep earlier words (LocalAgreement code is in two_pass.py).
5. Lower `--min-silence` from 0.25 to 0.2 (watch false_cutoffs).
6. Smaller/faster ASR: a Nepali Conformer/Zipformer transducer (Ampixa, Shravya - check licences)
   via sherpa-onnx; these are 5-10x smaller than Omnilingual 300M.
### G2 fails on speed
1. Shorter prompt: candidate labels instead of full answers; keep system prompt cached.
2. Smaller quant (Q4 -> Q3) or the ~1B model; Metal is not allowed (CPU-only goal), so no -ngl.
3. Constrain output with a grammar (`1|2|3|N|X`) so exactly one token is generated.
### G2 fails on accuracy
1. Give 5 candidates instead of 3; add 2-3 example questions per candidate to the prompt.
2. Few-shot examples with deliberately misspelled ASR text in the system prompt.
3. Nepali fine-tuned model; then fine-tune a 1B model on (ASR text, candidates) -> label pairs
   generated from the business pack (a few thousand synthetic examples).
4. Replace the lexical router with a small multilingual embedding model for candidates.
### Retrieval / ASR accuracy is the problem (top-3 < 90 %)
1. Add more example questions per answer, including real ASR outputs of them (cheap, big win).
2. Use Omnilingual 1B only for the endpoint decode if G1 has headroom.
3. CTC beam search + Nepali n-gram LM (KenLM).
4. Test on real 8 kHz calls before trusting any of this: TTS test audio is not representative.

## Result table (filled in — see results/SUMMARY.md for full detail)
| gate | target | measured | pass? |
|---|---|---|---|
| G1 text_ready p50 (phone) | <= 400 ms | 400-435 ms fresh (best: t=6 + min-silence 0.2); drifts to ~500-540 ms after ~2 min of sustained continuous use, same audio | borderline — pass when fresh, fails under sustained load (needs follow-up) |
| retrieval top-3 | >= 90 % | 92.9 % (26/28), real voice, phone-band (G3). ~93-96 % on synthetic voice (G1) | pass |
| G2 accuracy (ASR text) | >= 90 % | 30.6-33.3 % best model (Gemma-4-E2B, consistent on synthetic and real voice). Nepali fine-tune: 16.7 % (worse). Smallest model: degenerate (always answered "1", never recognized off-topic) | fail |
| G2 latency p50 | <= 300 ms | 126-130 ms (Gemma-4-E2B, reasoning off) | pass (but moot — accuracy fails) |
| projected tier-A response | <= 600 ms | ~400-450 ms (text_ready + trivial routing + already-cached audio) when fresh | pass when fresh, same sustained-load caveat as G1 |
| projected tier-B response (text_ready + G2 + 130 ms TTS) | <= 1000 ms | ~420 + 130 + 130 ≈ 680 ms — fits the time budget arithmetically, but moot: G2 picks the wrong answer ~2 out of 3 times | fail (on accuracy, not timing) |
