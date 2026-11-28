# Developer handoff: Baarta CPU voice agent — go/no-go + fine-tuning experiment

**Last updated:** 2026-11-27, ~21:10. Written for a developer picking this up fresh.

## What this project is

A feasibility test (not a product yet): can a **CPU-only** Nepali voice agent answer a phone
call within **~1 second**, replacing an expensive cloud voice runtime? Everything here runs on
a Mac (Apple M4, 10 core, 16GB RAM) with no GPU/cloud inference.

Full original brief, plan, and design rationale: `CLAUDE.md`, `PLAN.md`, `TEST_RUN.md`.
Go/no-go test results: `results/SUMMARY.md` (this file covers what happened *after* that,
during the fine-tuning follow-up work).

## Repo layout (key files)

```
stt/
├── transcribe.py          # core ASR engine (OmniCTC class), CLI for file transcription
├── two_pass.py             # live two-pass ASR (300M fast pass + 1B accurate pass), VAD
├── app.py / index.html     # local web UI for file transcription (localhost:7860)
├── sim/
│   ├── agent_sim.py        # end-to-end voice-agent simulation (G1 test harness)
│   ├── live_asr.py         # agent-oriented ASR front end (VAD + speculative decode)
│   ├── router.py           # lexical (char n-gram) retrieval over the answer bank
│   ├── g2_selector.py      # gate G2 test: LLM selector accuracy+latency against a report
│   ├── business_pack.json  # DRAFT Baarta sales pack — answers + example questions
│   ├── tests.json          # 36 held-out eval sentences (28 known-answer + 8 unknown) — NEVER
│   │                         put these into training data, they're the only honest eval set
│   ├── train_seed.json     # hand-written seed phrases for GENERATING training data
│   │                         (tier_b = in-scope-no-match, tier_c = unrelated) — different
│   │                         phrasing from tests.json on purpose
│   ├── gen_training_data.py # generates (noisy ASR text, candidates, label) training examples
│   │                         by running seed phrases through real TTS -> real ASR
│   ├── eval_mlx_model.py   # quick accuracy eval of an MLX model, bypassing GGUF/llama-server
│   ├── record_clips.py     # interactive mic recorder for G3 (real-voice) test clips
│   ├── g3_real_voice.py    # G3 test harness: replays recorded clips through the real pipeline
│   └── train_dir/          # train.jsonl + valid.jsonl, what mlx_lm.lora actually reads
├── models/                 # ASR models (omni 300M/1B, silero VAD, piper TTS voice) + LLM bases
├── llm_models/             # the 3 original GGUF models tested for G2 (all failed)
├── llama.cpp/llama-b12810/ # prebuilt llama.cpp release (llama-server, llama-quantize)
└── results/                # all test outputs, logs, and this project's data
```

## Setup (if starting from scratch on a new machine)

```bash
cd stt
python3.11 -m venv .venv
.venv/bin/pip install sherpa-onnx==2.0.1 numpy onnxruntime sounddevice piper-tts
.venv/bin/pip install mlx mlx-lm huggingface_hub
# ffmpeg: this Mac has no Homebrew; ffmpeg comes from the `imageio-ffmpeg` pip package instead,
# symlinked onto PATH. If ffmpeg is missing: pip install imageio-ffmpeg, then symlink its bundled
# binary (find it via `python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`)
# into somewhere on PATH, e.g. ~/.local/bin/ffmpeg.
```
Models (ASR, VAD, TTS voice, llama.cpp binary, the 3 original LLMs) are already downloaded in
this environment — see `setup.sh` for the exact download list if setting up elsewhere.

## Go/no-go test result (the original ask) — see `results/SUMMARY.md` for full detail

| Gate | What it tests | Result |
|---|---|---|
| **G1** | Speech-to-text fast enough? (<=400ms after caller stops, phone-quality audio) | Borderline — ~400-435ms fresh, drifts to ~500-540ms after ~2 min of sustained use. **Root cause of the drift was not found** (ruled out thermal throttling and noisy test data specifically — see `results/SUMMARY.md`'s "Bugs found" section for how that was isolated). Worth investigating before trusting production throughput. |
| **G2** | Can a small CPU LLM pick the right reply from 3 candidates, fast + accurately? | **Fails.** Original 3 candidates (Gemma-4-E2B, a Nepali fine-tune of it, Qwen2.5-1.5B) all scored 17-33% real accuracy against a 90% target. One looked like it scored 67% but was degenerate (always answered "1", never recognized an unrelated question). |
| **G3** | Does it work on real human voice, not just synthetic TTS test audio? | **Passes** — 92.9% top-3 retrieval on both clean and phone-band real voice (after re-recording 2 bad clips — see below). |

**Overall original recommendation:** don't build yet; G2 (the decision-making layer) is the
real blocker, not the ASR layer.

## Fine-tuning follow-up (in progress as of this handoff)

The user asked to act on the top recommendation from `results/SUMMARY.md`: fine-tune a small
model specifically on this task instead of using an off-the-shelf one.

### Approach
1. **Generate training data** by reusing the real TTS→ASR pipeline (not hand-typed fake typos):
   speak seed phrases via Piper TTS (confirmed non-deterministic — same text gives different
   audio every call, which is *useful* here since it gives natural variety for free), degrade to
   telephone band, decode with the real 300M ASR model, route through the real lexical router to
   get top-3 candidates, label with the known-correct answer. Script: `sim/gen_training_data.py`.
   - Round 1: 573 examples (120 seed phrases × 5 repeats).
   - Round 2 (current): 876 examples (179 seed phrases × 5 repeats) — added more tier_b/tier_c
     seeds to `sim/train_seed.json` since that's where round 1 struggled most.
2. **Fine-tune with MLX** (Apple's on-device ML framework; runs LoRA training on the M4's GPU,
   no cloud needed): `mlx_lm.lora`, LoRA rank 8, 8 layers, on `Qwen2.5-1.5B-Instruct-4bit`
   (the *4-bit* MLX build — training on an already-quantized base with LoRA works fine, this is
   standard QLoRA-style training).
3. **Fuse + convert to GGUF** for production serving via the same `llama-server` used for G2:
   `mlx_lm.fuse` → `llama.cpp`'s `convert_hf_to_gguf.py` → `llama-quantize`.

### Real gotchas hit during this — read before repeating this pipeline

**Gotcha 1 — `convert_hf_to_gguf.py` cannot read MLX's 4-bit quantized safetensors format**
(it expects standard HF float tensors; MLX 4-bit storage packs 8 values into a `uint32`, which
blows up with `KeyError: 'U32'` in the converter). `mlx_lm.convert` without `-q` does **not**
dequantize an already-quantized model either — it just re-saves it still quantized (checked by
inspecting `config.json`'s `quantization` field afterward).

**Gotcha 2 — the obvious-looking fix for gotcha 1 is WRONG, and fails silently.** The obvious fix
is: fuse the trained adapter against a full-precision (`bf16`) build of the same base model
instead, since that converts to GGUF cleanly with no error. **Don't do this** — it produces a
model that *looks* fine (converts, loads, runs) but has **silently lost the fine-tuning**: it
reverts to the original untrained model's degenerate behavior (always answering "1"). Confirmed
by testing the bf16-fused model directly via MLX before even touching GGUF — same degenerate
66.7% as the untrained base, not the trained model's real ~58%. A LoRA adapter trained against a
quantized base does not transfer cleanly onto a different-precision copy of that base; it's
calibrated against that specific quantization's rounding, not the "true" underlying weights.

**The actual fix: dequantize the *correctly* fused 4-bit model manually**, then convert that.
`mlx_lm`'s own tools don't expose this (see gotcha 1), so this needs a small script that reads
the quantized tensors directly and calls `mx.dequantize(weight, scales, biases, group_size, bits)`
per tensor, then re-saves as plain float16 safetensors with the `quantization` config field
removed. See `sim/dequantize_model.py` for a working implementation. **Always verify with
`sim/eval_mlx_model.py` against the dequantized output *before* spending time on GGUF
conversion** — it should reproduce the exact same accuracy as the original 4-bit fused model
(we got a bit-for-bit matching 58.3%/21 correct when this worked right).

**You only need the 4-bit base model download** (`mlx-community/Qwen2.5-1.5B-Instruct-4bit`) for
this whole pipeline — train against it, fuse against it, dequantize the fused result, convert
that. We wasted real time downloading the bf16 build (`...-bf16`) chasing gotcha 2's wrong fix
before finding the dequantize approach; it turned out to be unnecessary. Don't repeat that.

**Also, unrelated but costly**: Hugging Face's default downloader (and even `huggingface_hub`'s
own downloader) stalled repeatedly and unpredictably on a large file across multiple attempts —
plain `curl` with `--http1.1 -C -` (resume) eventually got through but slowly and inconsistently,
and a resumed/retried download can leave sibling files (tokenizer, vocab, etc.) missing if an
earlier attempt was interrupted mid-loop — always verify **all** expected files are present
(`ls` the directory, compare against the HF repo's file list) before using a downloaded model
directory, not just the one big file.

**Also, GPU memory**: running a model-training process (`mlx_lm.lora`) at the same time as
other memory-heavy work (loading a 3GB model for fuse/convert, running `llama-server`) can
exhaust this Mac's unified memory and crash the training run with a Metal `OutOfMemoryError`,
losing all progress since the last checkpoint. Either don't run heavy MLX/GPU work concurrently,
or set `--save-every` low enough that a crash doesn't lose much.

### Results — round 1 adapter (573 examples), both MLX-direct and real production GGUF

Tested two ways: directly via `sim/eval_mlx_model.py <model_path> <report.json>` (same
prompts/labels as `g2_selector.py`, no GGUF/server needed — a fast way to check accuracy), and
for real via `llama-server` + `sim/g2_selector.py` once the GGUF conversion was actually working.

| | Before (best of 3 original models) | Fine-tune, MLX direct | Fine-tune, production GGUF |
|---|---|---|---|
| Synthetic noisy ASR text | 30.6% | 58.3% | 50.0% |
| Perfect/clean text | 52.8% | 75.0% | *(not re-tested in GGUF)* |
| Real voice (phone-band) | 33.3% | 69.4% | 52.8% |
| Latency (p50) | 126ms (Gemma-4, but inaccurate) | ~950-1300ms (unoptimized raw Python) | 351-645ms (variable — same sustained-load drift as G1, see below) |

**Production accuracy is lower than the MLX-direct number** (50.0%/52.8% vs 58.3%/69.4%) — this
is a real, measured cost of the float16→GGUF-Q4_K_M quantization step, not a bug. Still clearly
better than every original model (33.3% / 16.7% / a fake 66.7% that never recognized an unrelated
question). **Latency is inconsistent run to run** (351ms one run, 645ms another, identical
settings) — this matches the exact same unexplained sustained-load slowdown pattern found in G1;
it isn't specific to this model.

A mild overfitting signal showed up partway through round-1 training (validation loss ticked up
from 0.167 to 0.20 around iteration 200 before the run continued to 300) — not severe, but worth
watching; it's part of why round 2 uses more data rather than just more iterations on the same
data.

### Round 2 (876 examples, more tier_b/tier_c variety) — crashed, needs rerun
Training hit a Metal **out-of-memory crash at iteration 260/500** (loss was at 0.152, still
improving) — caused by running it at the same time as other memory-heavy work (loading the bf16
model, `llama-server`, etc.) on this 16GB Mac. No checkpoint exists (`--save-every` was 500), so
this run's progress is lost. **To redo**: regenerate isn't needed (`sim/train_dir/train.jsonl` /
`valid.jsonl` already have the 876-example data), just rerun training with nothing else
memory-heavy running at the same time, and consider `--save-every 100` or so this time so a crash
doesn't lose everything:
```
.venv/bin/python -m mlx_lm lora --model models/Qwen2.5-1.5B-Instruct-4bit --train \
  --data sim/train_dir --iters 500 --batch-size 4 --num-layers 8 --learning-rate 1e-5 \
  --steps-per-report 20 --steps-per-eval 50 --save-every 100 \
  --adapter-path sim/qwen_adapter_v2 --mask-prompt
```

### Next steps
1. Rerun round-2 training (above) to completion, by itself (no concurrent GPU/memory-heavy work).
2. Eval it via `sim/eval_mlx_model.py` first (quick, no GGUF needed) against both
   `results/sim_phone_t6_minsil02.json` and `results/g3_report_phone.json`. If it beats round 1's
   58.3%/69.4%, take it through fuse (against the 4-bit base, **not** bf16 — see gotcha 2 above)
   → `sim/dequantize_model.py` → `convert_hf_to_gguf.py` → `llama-quantize` → real `g2_selector.py`
   test, same as round 1.
3. If accuracy is still short of 90%: the two cheapest remaining levers are (a) even more training
   data (particularly more tier_b/tier_c variety — still the weakest category even in round 2's
   seed set), and (b) more LoRA layers / higher rank (currently only 8 layers, rank 8 — a narrow
   slice of the model).
4. The GGUF quantization accuracy loss (58.3%→50.0%, 69.4%→52.8%) is itself worth investigating —
   try a higher-quality quant than Q4_K_M (e.g. Q5_K_M or Q8_0) and see if that closes some of the
   gap; the production model only needs to be ≤300ms and small, not necessarily the smallest
   possible quant.
5. Re-run the full G1/G2/G3 gate suite with whichever fine-tuned model wins, to see if the overall
   go/no-go verdict changes.
6. **G1's sustained-load latency drift is still unexplained** and independent of all the above —
   worth its own investigation (longer repeated trials, memory profiling, testing with the laptop
   lid open vs closed, trying on different hardware) before trusting it in any real deployment.

## Known bugs already fixed (don't reintroduce these)

1. `sim/live_asr.py` (`LiveASR.feed()`) and `two_pass.py` (`TwoPass.feed()` / `.flush()`): VAD
   segment data was read **after** calling `.pop()` on the sherpa-onnx VAD, which invalidates the
   segment — every detected speech segment silently came back zero-length. Always read
   `seg.samples` **before** `.pop()`.
2. `sim/live_asr.py`: `reset()` didn't invalidate an in-flight speculative decode job from the
   previous utterance — a slow worker-thread result could overwrite the next utterance's result
   with stale text. Fixed with a generation counter (`self.gen`).
3. Piper TTS is **not deterministic** — identical input text produces different audio (length and
   waveform) on every call, no fixed seed available. This caused real measurement confusion early
   on (same config, wildly different latency numbers) until isolated by replaying *cached* fixed
   audio across repeated trials instead of re-synthesizing each time.

## Conventions
- Never put `tests.json`'s 36 sentences into training data — they're the only honest, held-out
  eval set for this entire project. If you need more training data, write new seed phrases
  (`train_seed.json`) with different wording covering similar categories.
- Don't commit `models/`, `llm_models/`, `.venv/`, `uploads/`, `transcripts/`, or the large model
  directories under `sim/` (`qwen_adapter*`, `qwen_fused*`, `*.gguf`).
