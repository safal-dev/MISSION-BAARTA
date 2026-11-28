#!/usr/bin/env python3
"""Isolate pipeline-latency variance from piper TTS's own non-determinism:
synthesize each test sentence ONCE, cache the post-phone-band audio, then
replay that fixed audio through the real pipeline N times."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "sim"))
sys.path.insert(0, str(HERE))
from agent_sim import tts, phone, speech_bounds  # noqa: E402
from live_asr import LiveASR  # noqa: E402

SR = 16000
V = str(HERE / "models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx")

from piper import PiperVoice
voice = PiperVoice.load(V, V + ".json")
tests = json.loads((HERE / "sim/tests.json").read_text(encoding="utf-8"))

print("synthesizing + caching audio ONCE per sentence...", file=sys.stderr)
cached = []
for tc in tests:
    sp, _ = tts(voice, tc["say"])
    s0, s1 = speech_bounds(sp)
    sp = sp[s0:s1]
    audio = np.concatenate([np.zeros(int(0.4 * SR), np.float32), sp, np.zeros(int(2.5 * SR), np.float32)])
    true_end = (int(0.4 * SR) + len(sp)) / SR
    audio = phone(audio)[: len(audio)]
    cached.append((audio, true_end))

eng = LiveASR(threads=6, min_silence=0.2)
all_p50 = []
for rep in range(3):
    text_ready = []
    for audio, true_end in cached:
        eng.reset()
        t0 = time.time()
        chunk, pos = int(0.032 * SR), 0
        got = None
        while pos < len(audio) and got is None:
            wait = (pos + chunk) / SR - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            upto = min(len(audio), max(pos + chunk, int((time.time() - t0) * SR)))
            eps = eng.feed(audio[pos:upto])
            pos = upto
            for (es, ee) in eps:
                if ee / SR < true_end - 0.35:
                    eng.speaking = True
                    continue
                eng.text_for(ee)
                t_asr = time.time() - t0
                text_ready.append((t_asr - true_end) * 1000)
                got = True
                break
    p50 = float(np.percentile(text_ready, 50))
    p90 = float(np.percentile(text_ready, 90))
    all_p50.append(p50)
    print(f"repeat {rep}: p50={p50:.1f}ms p90={p90:.1f}ms n={len(text_ready)}")

print(f"\np50 across repeats (SAME fixed audio each time): {all_p50}")
print(f"spread: {max(all_p50)-min(all_p50):.1f}ms")
