# Mission Baarta: 1-second Nepali CPU voice agent — feasibility + fine-tuning

**New to this repo? Start here, in this order:**
1. **`DEVELOPER_HANDOFF.md`** — the real starting point. Repo layout, setup, exact commands,
   current status, every gotcha already hit and fixed (read this before repeating any of the
   fine-tuning/conversion work — it documents mistakes that looked fine until tested).
2. **`results/SUMMARY.md`** — the original go/no-go test result (3 pass/fail gates: speech
   recognition speed, AI decision-making accuracy, real-voice generalization) and the
   recommendation that led to the fine-tuning work.
3. **`CLAUDE.md`** / **`PLAN.md`** / **`TEST_RUN.md`** — original project brief, design plan, and
   test-run instructions (background/history; `DEVELOPER_HANDOFF.md` supersedes these for current
   status).

**Quick orientation:** this started as a feasibility test — can a Nepali voice AI answer phone
calls within ~1 second, on cheap CPU servers instead of expensive cloud infrastructure? Speech
recognition passed; a small AI model picking the right reply did not (tested 3 off-the-shelf
models, all failed). Fine-tuning a model specifically on this task is in progress and shows real,
measured improvement, but isn't finished — see `DEVELOPER_HANDOFF.md` for exact next steps.

**Try the live demo**: `sim/voice_demo.py` — speak into your mic, hear the agent answer back,
using everything built so far. Needs `llama-server` running first (see `DEVELOPER_HANDOFF.md`).

---

The rest of this file documents the underlying speech-to-text engine (`transcribe.py`,
`two_pass.py`, the web UI) that the voice-agent work above is built on top of.

# Local STT: Nepali + English, word timestamps, on-device

| Key | Model | Use | Size / RAM |
|---|---|---|---|
| `omni` | Meta Omnilingual ASR 1B CTC int8 (`…-1B-ctc-int8-2025-11-12`) | Nepali + English + Nepanglish: Devanagari for Nepali, a–z for English | 985 MB / ~2 GB |
| `parakeet` | NVIDIA Parakeet TDT 0.6B v2 int8 | English check, with punctuation | 631 MB / ~1 GB |
| `mixed` | both, merged | One Nepali + English transcript: Devanagari for Nepali, Parakeet text where English was spoken | ~3 GB RAM |

Runtime: sherpa-onnx 2.0.1 (Python). Everything runs locally on the Mac, so you don't need the Cowork VM.

## Setup (once)
```bash
cd ~/stt            # this folder
chmod +x setup.sh && ./setup.sh
```
This installs ffmpeg (via Homebrew if missing), creates a `.venv` with `sherpa-onnx==2.0.1`, numpy and onnxruntime, and downloads both models into `models/`.

## Web UI
```bash
./start.command      # → http://127.0.0.1:7860 opens automatically
```
1. Drop in a video or audio file.
2. Optionally set a range. Type the times, or use the **playhead** buttons.
3. Pick Nepali, English, Mixed (NE + EN in one transcript) or Both, then press **Transcribe**.
4. View the result as segments, words or text. Click any word to seek to it. The current word highlights while it plays. Download JSON or TXT.

## CLI
```bash
.venv/bin/python transcribe.py clip.mp4                    # Nepali, whole file
.venv/bin/python transcribe.py clip.mp4 -s 1:05 -e 2:30    # range only
.venv/bin/python transcribe.py clip.mov -m both            # Nepali and English, separate files
.venv/bin/python transcribe.py clip.mov -m mixed           # one code-switched NE+EN transcript
.venv/bin/python transcribe.py clip.wav -m parakeet -o out/ -t 6
```
Times can be given as `90`, `1:30` or `0:01:30.5`.

## Live two-pass (mic)
```bash
.venv/bin/python two_pass.py --mic                       # speak; Ctrl+C saves transcripts/live_*.json
.venv/bin/python two_pass.py --file clip.wav --report r.json   # replay a file in real time + latency report
```
- Pass 1 uses Omnilingual 300M. Every 160 ms it shows partial text (stable words + a grey unstable tail).
- Pass 2 uses Omnilingual 1B. When Silero VAD detects a pause, it replaces the line with the accurate final (✓).
- Tune with `--hop`, `--fast-threads` and `--final-threads`.

## Output (`transcripts/`)
- `<name>[_0105-0230].omni.json` has the fields `text`, `segments[{start,end,text}]` and `words[{word,start,end}]`. All times are seconds on the **source file's timeline**, so ranges keep their real positions.
- `<name>….omni.txt` is the readable version: timed segments, then a word list, then the full text.

## Notes
- Omnilingual is limited to Nepali + English. It runs through onnxruntime with a mask, so it can only write Devanagari, a–z, digits and apostrophes, never another script such as Gujarati or Bangla. `--omni-langs all` turns the limit off.
- Audio is cut into sentence-sized chunks at pauses (max 30 s, since Omnilingual only accepts audio under 40 s). Short chunks keep Nepali and English apart and bring the first text sooner.
- Load time: Omnilingual takes about 10–30 s to load the first time. After that it stays in memory while the UI is running.
- Omnilingual returns lowercase text with no punctuation. Parakeet adds punctuation, but it is English-only and skips other languages.
- Word end times from the CTC model (omni) are estimates. Start times are the reliable ones for cuts and captions.
- Uploads from the UI are copied into `uploads/`. Clear that folder whenever you like.
- `STT_MODELS_DIR=/path` lets you keep the models somewhere else.
