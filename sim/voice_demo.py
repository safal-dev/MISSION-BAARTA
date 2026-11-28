#!/usr/bin/env python3
"""
Live voice-agent demo: speak into the mic, hear the agent answer back.

Pipeline, wired together from everything tested in this project:
  mic -> VAD + 300M ASR (sim/live_asr.py, same as the G1/G3 tests)
  -> router top-3 (sim/router.py)
  -> selector LLM (the fine-tuned model, via llama-server)
  -> tier A/pick -> play cached Piper TTS audio of that answer
     tier N/X    -> play the fallback line

This is NOT a finished product: tier B (compose a new answer) just falls back,
there's no barge-in, and it's single-turn (press Ctrl+C to stop). It exists to
let you actually hear the thing work end to end, not to replace G1/G2/G3.

Usage:
  .venv/bin/python sim/voice_demo.py
Needs llama-server already running on :8080 with the fine-tuned model.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from live_asr import LiveASR  # noqa: E402
from router import Router  # noqa: E402
from g2_selector import SYSTEM, ask  # noqa: E402

SR = 16000
LLAMA_URL = "http://127.0.0.1:8080"


def tts_wav(voice, text):
    pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    a = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    sr = voice.config.sample_rate
    idx = np.linspace(0, len(a) - 1, int(len(a) * SR / sr))
    return np.interp(idx, np.arange(len(a)), a).astype(np.float32)


def main():
    from piper import PiperVoice
    voice = PiperVoice.load(
        str(HERE.parent / "models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx"),
        str(HERE.parent / "models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx.json"))

    pack = json.loads((HERE / "business_pack.json").read_text(encoding="utf-8"))
    router = Router(pack)
    ans = {x["id"]: x["answer"] for x in pack["answers"]}
    system = SYSTEM.format(company="Baarta AI: AI phone agents in Nepali for businesses (calls, reminders, support).")

    print("checking the AI brain is reachable...", file=sys.stderr)
    try:
        urllib.request.urlopen(LLAMA_URL + "/health", timeout=3)
    except Exception as e:
        sys.exit(f"llama-server not reachable at {LLAMA_URL} ({e}). Start it first.")

    print("pre-recording cached replies (one-time, ~10s)...", file=sys.stderr)
    cache = {k: tts_wav(voice, v) for k, v in ans.items()}
    fallback_audio = tts_wav(voice, pack["fallback"]["answer"])

    print("loading the speech recognizer (first time ~10-30s)...", file=sys.stderr)
    eng = LiveASR(threads=6, min_silence=0.2)

    print("\n=== ready. Speak a question (Nepali/Nepanglish), then pause. Ctrl+C to stop. ===\n")
    stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32")
    stream.start()
    try:
        while True:
            x, _ = stream.read(512)
            eps = eng.feed(x[:, 0])
            for (es, ee) in eps:
                res = eng.text_for(ee)
                text = res["text"] if res else ""
                if not text.strip():
                    continue
                t0 = time.time()
                r = router.route(text)
                top = [k for k, _ in r["top"]]
                user = f"Caller: {text}\n" + "\n".join(f"{i+1}. {ans[k]}" for i, k in enumerate(top))
                got, ms = ask(LLAMA_URL, "local", system, user)
                got = (got[:1] or "?").upper()
                total_ms = round((time.time() - t0) * 1000)
                print(f"you said : {text}")
                print(f"decision : {got}  (router top: {top}, score {r['score']:.2f}, {total_ms}ms end-to-end)")
                if got in ("1", "2", "3") and len(top) >= int(got):
                    pick = top[int(got) - 1]
                    print(f"replying : [{pick}] {ans[pick]}\n")
                    reply_audio = cache[pick]
                else:
                    print(f"replying : [fallback] {pack['fallback']['answer']}\n")
                    reply_audio = fallback_audio
                sd.play(reply_audio, SR)
                sd.wait()
                # the mic kept buffering everything while we were talking (including our
                # own voice out of the speakers) -- throw that away instead of "hearing" it
                stream.stop()
                stream.start()
                eng.reset()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        stream.stop()
        stream.close()


if __name__ == "__main__":
    main()
