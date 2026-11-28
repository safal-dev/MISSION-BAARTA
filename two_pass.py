#!/usr/bin/env python3
"""
Two-pass near-real-time STT for Nepali + English (CPU only).

  Pass 1 (fast):     Omnilingual 300M CTC, re-decoded every --hop seconds on the
                     current utterance buffer. LocalAgreement-2 commits words that two
                     successive decodes agree on, then trims the buffer, so each decode
                     stays short. Output: partial text that grows while you speak.
  Pass 2 (accurate): Omnilingual 1B CTC on the whole utterance once Silero VAD sees
                     the pause. Runs in its own thread and replaces the partial line.

Usage:
  python two_pass.py --mic                     # live microphone (macOS: needs sounddevice)
  python two_pass.py --file clip.wav           # simulate a mic: plays the file in real time
  python two_pass.py --file clip.wav --report out.json

Both passes are limited to Nepali (Devanagari) + English (a-z), as in transcribe.py.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

import transcribe as T

SR = T.SR
HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("STT_MODELS_DIR", HERE / "models"))
FAST_DIR = MODELS / "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12"
FINAL_DIR = MODELS / "sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12"
VAD_PATH = MODELS / "silero_vad.onnx"


ZPAD = int(0.25 * SR)   # Omnilingual needs some context around speech; tight cuts garble words


def words_from(model, x, offset):
    z = np.zeros(ZPAD, np.float32)
    toks, ts = model.decode(np.concatenate([z, x, z]))
    ws = T.tokens_to_words(toks, ts, None, offset - ZPAD / SR, offset + (len(x) + ZPAD) / SR, "omni")
    return ws


class TwoPass:
    def __init__(self, fast_threads=2, final_threads=2, hop=0.16, min_silence=0.4,
                 max_buffer=4.0, on_event=None, use_final=True):
        import sherpa_onnx
        t = time.time()
        self.fast = T.OmniCTC(FAST_DIR, fast_threads)
        self.final = T.OmniCTC(FINAL_DIR, final_threads) if use_final else None
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(VAD_PATH)
        cfg.silero_vad.min_silence_duration = min_silence
        cfg.silero_vad.min_speech_duration = 0.2
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.max_speech_duration = 25
        cfg.sample_rate = SR
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
        self.load_sec = round(time.time() - t, 2)
        # warm-up so the first real decode isn't slow
        self.fast.decode(np.zeros(SR // 2, np.float32))
        if self.final:
            self.final.decode(np.zeros(SR // 2, np.float32))

        self.hop, self.max_buffer = hop, max_buffer
        self.on_event = on_event or (lambda e: None)
        self.audio = np.zeros(0, np.float32)     # everything heard so far
        self.vad_pos = 0                          # samples fed to VAD
        self.speaking = False
        self.utt_start = 0
        self.buf_start = 0                        # pass-1 buffer start (samples)
        self.committed, self.tentative = [], []
        self.prev_hyp = []
        self.utt_id = 0
        self.last_decode_at = 0
        self.q2 = queue.Queue()
        self.finals = []
        self.stats = {"pass1_ms": [], "pass2_ms": [], "final_latency_ms": [], "word_latency_ms": []}
        self._seen = set()
        self.clock = None                         # returns "audio time now" for latency stats
        threading.Thread(target=self._pass2_worker, daemon=True).start()

    # ---------------------------------------------------------------- input
    def feed(self, x):
        self.audio = np.concatenate([self.audio, x.astype(np.float32)])
        win = 512
        while self.vad_pos + win <= len(self.audio):
            self.vad.accept_waveform(self.audio[self.vad_pos:self.vad_pos + win])
            self.vad_pos += win
            sp = self.vad.is_speech_detected()
            if sp and not self.speaking:
                self.speaking = True
                self.utt_start = max(0, self.vad_pos - int(0.45 * SR))   # pre-roll
                self.buf_start = self.utt_start
                self.committed, self.tentative, self.prev_hyp = [], [], []
            while not self.vad.empty():               # utterance finished
                # read seg.samples BEFORE pop() — sherpa_onnx invalidates the
                # segment's data on pop, so reading after it always gave n=0.
                seg = self.vad.front
                n = len(seg.samples)
                self.vad.pop()
                self._end_utterance(seg.start, n)
            if not sp and self.speaking and self.vad.empty():
                pass
        if self.speaking and len(self.audio) - self.last_decode_at >= self.hop * SR:
            self._pass1()

    # ---------------------------------------------------------------- pass 1
    def _pass1(self):
        self.last_decode_at = len(self.audio)
        if len(self.audio) - self.buf_start < 0.3 * SR:
            return
        ctx = max(self.utt_start, self.buf_start - int(0.4 * SR))   # left context, words in it are ignored
        x = self.audio[ctx:]
        t = time.time()
        hyp = [w for w in words_from(self.fast, x, ctx / SR)
               if w["start"] >= self.buf_start / SR - 0.05]
        self.stats["pass1_ms"].append((time.time() - t) * 1000)
        # LocalAgreement-2: commit the common prefix of this and the previous hypothesis
        n = 0
        while n < min(len(hyp), len(self.prev_hyp)) - 0 and hyp[n]["word"] == self.prev_hyp[n]["word"]:
            n += 1
        n = min(n, max(len(hyp) - 1, 0))          # never commit the word still being spoken
        buf_len = (len(self.audio) - self.buf_start) / SR
        if n == 0 and buf_len > self.max_buffer and len(hyp) > 2:
            n = len(hyp) - 2                       # forced commit if nothing stabilises
        if n:
            self.committed += hyp[:n]
            cut = hyp[n - 1]["end"]
            nxt = hyp[n]["start"] if n < len(hyp) else cut
            self.buf_start = int(((cut + nxt) / 2) * SR)
            hyp = hyp[n:]
        self.prev_hyp = hyp
        self.tentative = hyp
        self._emit_partial()

    def _emit_partial(self):
        now = self.clock() if self.clock else None
        for w in self.committed + self.tentative:
            key = (round(w["start"], 1), w["word"])
            if now is not None and key not in self._seen:
                self._seen.add(key)
                self.stats["word_latency_ms"].append(max(0.0, (now - w["end"]) * 1000))
        self.on_event({"type": "partial", "utt": self.utt_id,
                       "stable": " ".join(w["word"] for w in self.committed),
                       "unstable": " ".join(w["word"] for w in self.tentative)})

    # ---------------------------------------------------------------- pass 2
    def reset(self):
        """Start a fresh session (new call / new test file)."""
        self.vad.reset()
        self.audio = np.zeros(0, np.float32)
        self.vad_pos = self.utt_start = self.buf_start = self.last_decode_at = 0
        self.speaking = False
        self.committed, self.tentative, self.prev_hyp = [], [], []
        self._seen = set()

    def _end_utterance(self, start, n):
        end = start + n
        # fast endpoint text for the agent: pass-1 words, plus one last decode only if the
        # latest pass-1 decode did not already cover the end of speech
        if self.last_decode_at < end and len(self.audio) - self.buf_start > 0.2 * SR:
            ctx = max(self.utt_start, self.buf_start - int(0.4 * SR))
            self.tentative = [w for w in words_from(self.fast, self.audio[ctx:], ctx / SR)
                              if w["start"] >= self.buf_start / SR - 0.05]
        fast_words = self.committed + self.tentative
        self.on_event({"type": "endpoint", "utt": self.utt_id, "start_s": start / SR, "end_s": end / SR,
                       "text": " ".join(w["word"] for w in fast_words), "words": fast_words})
        pad = int(0.3 * SR)
        a, b = max(0, start - pad), min(len(self.audio), end + pad)
        if self.final:
            self.q2.put((self.utt_id, self.audio[a:b].copy(), a / SR, end / SR,
                         self.clock() if self.clock else None))
        self.utt_id += 1
        self.speaking = False
        self.committed, self.tentative, self.prev_hyp = [], [], []
        self.buf_start = len(self.audio)
        self._seen = set()

    def _pass2_worker(self):
        while True:
            uid, x, off, end_s, queued_at = self.q2.get()
            t = time.time()
            words = words_from(self.final, x, off)
            ms = (time.time() - t) * 1000
            self.stats["pass2_ms"].append(ms)
            if self.clock:
                self.stats["final_latency_ms"].append((self.clock() - end_s) * 1000)
            self.finals.append({"utt": uid, "words": words,
                                "text": " ".join(w["word"] for w in words)})
            self.on_event({"type": "final", "utt": uid, "text": self.finals[-1]["text"],
                           "words": words, "decode_ms": round(ms)})
            self.q2.task_done()

    def flush(self):
        self.vad.flush()
        while not self.vad.empty():
            seg = self.vad.front
            n = len(seg.samples)
            self.vad.pop()
            self._end_utterance(seg.start, n)
        self.q2.join()


# -------------------------------------------------------------------- UI
class Console:
    def __init__(self, quiet=False):
        self.quiet = quiet
        self.lock = threading.Lock()

    def __call__(self, e):
        if self.quiet:
            return
        with self.lock:
            if e["type"] == "endpoint":
                return
            if e["type"] == "partial":
                line = f"\r\033[K… {e['stable']} \033[2m{e['unstable']}\033[0m"
                sys.stdout.write(line[-400:])
            else:
                sys.stdout.write(f"\r\033[K✓ {e['text']}   \033[2m({e['decode_ms']} ms)\033[0m\n")
            sys.stdout.flush()


def pct(v, p):
    return round(float(np.percentile(v, p)), 1) if len(v) else None


def run_file(path, args):
    audio = T.load_audio(path)
    ui = Console(args.quiet)
    tp = TwoPass(args.fast_threads, args.final_threads, args.hop, on_event=ui)
    chunk = int(args.hop * SR)
    t0 = time.time()
    tp.clock = lambda: time.time() - t0          # audio time == wall time in real-time playback
    pos = 0
    while pos < len(audio):
        target = (pos + chunk) / SR
        wait = target - (time.time() - t0)
        if wait > 0:
            time.sleep(wait)
        # take everything that has "arrived" by now (catches up if pass 1 fell behind)
        upto = min(len(audio), max(pos + chunk, int((time.time() - t0) * SR)))
        tp.feed(audio[pos:upto])
        pos = upto
    tp.feed(np.zeros(int(0.8 * SR), np.float32))  # trailing silence so the VAD closes
    tp.flush()
    s = tp.stats
    rep = {
        "file": str(path), "audio_sec": round(len(audio) / SR, 2), "load_sec": tp.load_sec,
        "hop_ms": args.hop * 1000, "threads": {"fast": args.fast_threads, "final": args.final_threads},
        "pass1_decode_ms": {"p50": pct(s["pass1_ms"], 50), "p90": pct(s["pass1_ms"], 90), "n": len(s["pass1_ms"])},
        "word_appear_after_spoken_ms": {"p50": pct(s["word_latency_ms"], 50), "p90": pct(s["word_latency_ms"], 90)},
        "pass2_decode_ms": {"p50": pct(s["pass2_ms"], 50), "max": pct(s["pass2_ms"], 100)},
        "final_after_utterance_end_ms": {"p50": pct(s["final_latency_ms"], 50), "max": pct(s["final_latency_ms"], 100)},
        "final_text": " ".join(f["text"] for f in sorted(tp.finals, key=lambda f: f["utt"])),
        "finals": sorted(tp.finals, key=lambda f: f["utt"]),
    }
    print("\n" + json.dumps({k: v for k, v in rep.items() if k != "finals"}, ensure_ascii=False, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep


def run_mic(args):
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("pip install sounddevice   (in the .venv)")
    ui = Console()
    tp = TwoPass(args.fast_threads, args.final_threads, args.hop, on_event=ui)
    q = queue.Queue()
    print(f"models loaded in {tp.load_sec}s — speak (Ctrl+C to stop)\n")
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        blocksize=int(args.hop * SR), callback=lambda d, f, t, s: q.put(d[:, 0].copy())):
        try:
            while True:
                x = q.get()
                while not q.empty():                 # catch up if we fell behind
                    x = np.concatenate([x, q.get()])
                tp.feed(x)
        except KeyboardInterrupt:
            tp.flush()
            out = HERE / "transcripts" / f"live_{time.strftime('%Y%m%d_%H%M%S')}.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(sorted(tp.finals, key=lambda f: f["utt"]), ensure_ascii=False, indent=2))
            print(f"\nsaved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mic", action="store_true")
    g.add_argument("--file")
    ap.add_argument("--hop", type=float, default=0.16, help="pass-1 update interval, seconds")
    ap.add_argument("--fast-threads", type=int, default=2)
    ap.add_argument("--final-threads", type=int, default=2)
    ap.add_argument("--report")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    run_mic(a) if a.mic else run_file(a.file, a)


if __name__ == "__main__":
    main()
