#!/usr/bin/env python3
"""
G3 prep: record your own voice saying each test sentence, for the real-voice check.

Usage:
  .venv/bin/python sim/record_clips.py

For each of the 36 sentences in tests.json:
  1. It shows you the sentence to say.
  2. Press Enter to start recording.
  3. Say the sentence (in Nepali/Nepanglish, naturally, your own words are fine too
     as long as the MEANING matches).
  4. Press Enter again to stop.
  5. You're asked: keep it (Enter), redo it (r + Enter), or skip for now (s + Enter).

Already-recorded clips are skipped automatically if you stop and re-run this later.
Saves to results/clips/01.wav .. 36.wav (16 kHz mono).
"""
import json
import sys
import threading
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "clips"
OUT.mkdir(parents=True, exist_ok=True)
SR = 16000


def record_until_enter():
    frames = []
    stop = threading.Event()

    def callback(indata, frames_count, time_info, status):
        frames.append(indata.copy())

    stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=callback)
    with stream:
        input()  # second Enter press stops it
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(frames)[:, 0]


def save_wav(path, audio):
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main():
    tests = json.loads((HERE / "tests.json").read_text(encoding="utf-8"))
    print(f"{len(tests)} sentences. Already-recorded ones are skipped.\n")
    for i, tc in enumerate(tests):
        n = i + 1
        path = OUT / f"{n:02d}.wav"
        if path.exists():
            print(f"[{n:02d}/{len(tests)}] already recorded, skipping: {tc['say']}")
            continue
        while True:
            print(f"\n[{n:02d}/{len(tests)}] say this:\n    {tc['say']}")
            input("  press Enter to start recording... ")
            print("  recording... press Enter again to stop")
            audio = record_until_enter()
            dur = len(audio) / SR
            print(f"  got {dur:.1f}s of audio.")
            choice = input("  keep it? [Enter=keep, r=redo, s=skip for now] ").strip().lower()
            if choice == "r":
                continue
            if choice == "s":
                break
            save_wav(path, audio)
            print(f"  saved {path}")
            break
    remaining = [i + 1 for i, tc in enumerate(tests) if not (OUT / f"{i+1:02d}.wav").exists()]
    if remaining:
        print(f"\nDone for now. Still missing: {remaining}. Re-run this script to continue.")
    else:
        print(f"\nAll {len(tests)} clips recorded! They're in {OUT}")


if __name__ == "__main__":
    main()
