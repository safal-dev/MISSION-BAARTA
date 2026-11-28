# Local STT: Nepali + English (Nepanglish), on-device

Owner: Samreshan. Goal: fast, offline speech-to-text, CPU only, for Nepali, English and
code-switched Nepali-English.

**Main use: the ASR layer of a low-cost voice agent (Baarta) on small CPU infrastructure.**
It is also used for video captions with word timestamps.

Run everything natively in macOS Terminal. The Cowork VM has too little RAM (3 GB).

**Current task: follow `TEST_RUN.md` (go/no-go test run). Plan and simulation results: `PLAN.md`.**

## Files
- `setup.sh`: one-time setup. Installs ffmpeg (Homebrew), creates `.venv` with
  `sherpa-onnx==2.0.1`, numpy and onnxruntime, and downloads both models into `models/`.
- `transcribe.py`: the CLI and the engine. Input: a video/audio file plus an optional range.
  Output: JSON and TXT with word timestamps and timing metrics.
- `app.py` + `index.html`: a local web UI at http://127.0.0.1:7860, stdlib only.
  `start.command` launches it.
- `two_pass.py`: live/near-real-time two-pass engine.
  - Silero VAD detects speech start and end.
  - Pass 1 (Omnilingual 300M) gives partial text every 160 ms, with LocalAgreement-2.
  - Pass 2 (Omnilingual 1B, in its own thread) gives the final text when the speaker pauses.
  - `--mic` runs on the live microphone; `--file x.wav --report r.json` replays a file in real
    time and reports latency.
- `sim/`: voice-agent simulation. `agent_sim.py` (end-to-end, real time), `live_asr.py` (VAD +
  speculative 300M decode in a worker thread), `router.py` (char n-gram retrieval),
  `g2_selector.py` (LLM selector gate), `business_pack.json` (DRAFT Baarta sales pack),
  `tests.json`, and two reference reports from a 2-vCPU cloud box.
- `README.md`: user-facing usage.

## Models (in `models/`)
| key | model | role |
|---|---|---|
| `omni` | `sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12` (~985 MB, ~2 GB RAM) | main model: Nepali + English + Nepanglish |
| `parakeet` | `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` (~631 MB) | English-only check, with case and punctuation |
| `omni300` | `sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12` (~290 MB download) | Pass-1 fast model, same 9,812-token vocab |
| `mixed` | both, merged | Devanagari from omni, plus Parakeet's text wherever omni wrote Latin |

Download base: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/<name>.tar.bz2`

## Key design decisions (and why)
1. **Omnilingual runs through onnxruntime directly (`OmniCTC` class), not sherpa's
   `from_omnilingual_asr_ctc`.**
   - Input: raw 16 kHz waveform, zero-mean/unit-variance normalized.
   - Output: `logits [N, frames, 9812]`, 20 ms per frame, blank id = 0, space token id = 4.
   - Greedy CTC decoding.
   - The sherpa path sometimes produced Gujarati vowel signs (e.g. `ુ`) inside Nepali words.
     The direct path did not.
2. **Language focus mask (default `ne-en`).** Before argmax, every logit is set to -inf except:
   blank, space, apostrophe, Devanagari (U+0900–097F), a–z and 0–9. So omni can only write
   Nepali or English. Use `--omni-langs all` or `STT_OMNI_LANGS=all` to turn it off.
3. **Sentence-level chunking (`split_on_silence`).**
   - Cut at pauses ≥ 0.45 s once a chunk is ≥ 2.5 s.
   - Cut at any breath pause ≥ 0.18 s once a chunk is ≥ 8 s.
   - Hard cap of 30 s, because omni only accepts < 40 s.
   - "Quiet" means RMS < 8 % of the 95th-percentile RMS.
   - Why: when Nepali and English shared one long chunk, the Nepali came out badly garbled.
     Short chunks fixed that and also lowered first-text latency.
4. **Metrics in every result** (`metrics`):
   - `load_sec`: one-time model load.
   - `first_text_sec`: time until the first chunk's text, after load.
   - `decode_sec`: total time to decode everything.
   - `speed_x`: audio seconds ÷ decode seconds.
   - `chunks[]`: per chunk, `decode_sec` and `done_at`.
5. **The user does not care about punctuation for now.** So `omni` alone ("Omnilingual
   (NE+EN)") is the preferred mode. `mixed` and `parakeet` are optional.

## Results so far (Claude cloud, 2 vCPU x86, 2 threads, TTS test audio)
| clip | model | CER | first text | speed |
|---|---|---|---|---|
| Nepali 38 s (Piper TTS) | omni NE+EN | ~6 % | 7.0 s (first chunk 12.6 s) | 1.7× |
| NE↔EN switch 23 s | omni NE+EN | 4.4 % | 1.55 s (first chunk 3 s) | 1.8× |
| English 13 s | omni | 0.5 % | 2.4 s | 1.9× |
| English 13 s | parakeet | ~0 % | 0.7 s | ~7× |

- Rule of thumb on that CPU: omni decode takes about half the chunk's audio length.
- Live latency ≈ pause detection (0.2–0.45 s) + the decode of that sentence.
- The Mac will be faster. **Benchmark on the Mac first.**

Known weaknesses:
- Phonetic spelling. Examples: "यहीं" → "एहिन", missing chandrabindu ("नयाँ" → "नया"), and
  joined words when the speaker doesn't pause.
- Test audio so far is TTS. The user's real voice has not been tested yet.

## Two-pass findings (Claude cloud, 2 vCPU, both passes sharing the CPU)
- 300M vs 1B decode time (2 threads):

  | audio | 300M | 1B |
  |---|---|---|
  | 0.5 s | 121 ms | 309 ms |
  | 1 s | 250 ms | 538 ms |
  | 2 s | 459 ms | 1055 ms |
  | 3 s | 618 ms | 1571 ms |
  | 5 s | 989 ms | 2448 ms |

- CER, 300M vs 1B: Nepali 11.5 % vs 6.3 %, NE↔EN 7.1 % vs 4.4 %, English 0.5 % vs 0.5 %.
- Real-time replay on that 2-vCPU box: a word appears ~1.3 s after it is spoken (p50), and the
  final arrives ~4.8 s after the utterance ends. **The CPU is the bottleneck.** To reach
  ~150 ms, pass-1 decode of a ~1.5 s window must take ≲100 ms. Measure on the Mac/server.
- Gotcha (fixed): Omnilingual garbles tightly cut segments. It needs ≥0.3 s of context or zero
  padding around speech. `words_from()` zero-pads 0.25 s, and pass 2 adds 0.3 s of real audio
  context.

## Voice-agent direction (decided)
- No separate LLM correction step. The agent LLM reads the raw ASR text directly. Add to its
  prompt: "input is speech-to-text, spelling may be wrong, infer meaning".
- The key latency is user stops → agent starts speaking (target ~1 s). The VAD endpoint takes
  300–500 ms of that.
- Pass-1 partials in an agent are for barge-in, turn detection and speculative LLM start.
  They are optional at first.
- **Biggest cost experiment:** measure *agent understanding*, not CER. Run 50–100 real Nepali
  call utterances through 300M and 1B, feed both texts to the agent LLM, and compare
  intent/answer accuracy. If 300M is close, use it: about 2.5× cheaper and ~0.6 GB RAM.
- Test on 8 kHz telephone audio. Clean-audio numbers do not transfer.
- Cheap accuracy boost if needed: CTC beam search plus a Nepali n-gram LM (KenLM). It is
  millisecond-cost, does not hallucinate, and keeps timestamps.

## Next steps (in order)
1. Run `./setup.sh` and confirm the `.venv` and `models/` folders exist.
2. Run on the user's own Nepanglish recording:
   `.venv/bin/python transcribe.py clip.m4a -t 8` (try `-t 4/6/8`, and note `first text` and
   `speed`).
3. Pick a thread count for this Mac. Consider the CoreML execution provider in onnxruntime
   for omni, if it is stable for this model; measure it and don't assume.
4. Run `two_pass.py --mic` and `--file … --report`. Tune `--hop` and the thread counts, and
   record word-appear latency and final latency.
5. Run the 300M-vs-1B agent-understanding experiment on real 8 kHz call audio.
6. Measure concurrency: how many simultaneous calls one CPU server sustains (utterance-only
   compute).
7. Later: a real streaming Nepali model for pass 1 (Ampixa or Shravya on Hugging Face; check
   licenses), or distil our own streaming Zipformer from Omnilingual labels.

## Conventions
- Keep `app.py` stdlib-only, except for the engine imports.
- All output times are on the source file's timeline, even when a `--start` range is used.
- Don't commit `models/`, `.venv/`, `uploads/` or `transcripts/`.
