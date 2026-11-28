"""Agent-oriented ASR front end: VAD stays real-time on the caller thread; the 300M model runs
in a worker thread and decodes the utterance only when speech *probably* ended (energy dip
>= 80 ms). By the time the VAD confirms the turn (min_silence), the text is usually ready."""
import threading
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

import transcribe as T
import two_pass as TP

SR = 16000


class LiveASR:
    def __init__(self, threads=2, min_silence=0.25, model_dir=None):
        self.model = T.OmniCTC(Path(model_dir) if model_dir else TP.FAST_DIR, threads)
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(TP.VAD_PATH)
        cfg.silero_vad.min_silence_duration = min_silence
        cfg.silero_vad.min_speech_duration = 0.2
        cfg.sample_rate = SR
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
        self.model.decode(np.zeros(SR, np.float32))
        self.cv = threading.Condition()
        self.job = None            # (utt_start, end, gen) newest wins
        self.result = None         # {"end":, "text":, "words":, "ms":}
        self.gen = 0               # bumped on reset() so a stale in-flight
                                    # decode from the PREVIOUS utterance can't
                                    # overwrite this one's result after reset
        self.decode_ms = []
        threading.Thread(target=self._worker, daemon=True).start()
        self.reset()

    def reset(self):
        self.vad.reset()
        self.audio = np.zeros(0, np.float32)
        self.vad_pos = self.utt_start = 0
        self.speaking = self.dipped = False
        self.peak = 0.0
        with self.cv:
            self.gen += 1
            self.job = self.result = None

    def _submit(self, end):
        with self.cv:
            self.job = (self.utt_start, end, self.gen)
            self.cv.notify_all()

    def _worker(self):
        while True:
            with self.cv:
                while self.job is None:
                    self.cv.wait()
                s, e, gen = self.job
                self.job = None
            t = time.time()
            words = TP.words_from(self.model, self.audio[s:e], s / SR)
            ms = (time.time() - t) * 1000
            self.decode_ms.append(ms)
            with self.cv:
                if gen == self.gen:          # else: a reset() happened mid-decode; discard
                    self.result = {"end": e, "words": words, "text": " ".join(w["word"] for w in words), "ms": ms}
                self.cv.notify_all()

    def feed(self, x):
        """-> list of confirmed endpoints [(start_sample, end_sample)]"""
        self.audio = np.concatenate([self.audio, x.astype(np.float32)])
        out = []
        while self.vad_pos + 512 <= len(self.audio):
            self.vad.accept_waveform(self.audio[self.vad_pos:self.vad_pos + 512])
            self.vad_pos += 512
            if self.vad.is_speech_detected() and not self.speaking:
                self.speaking, self.dipped, self.peak = True, False, 0.0
                self.utt_start = max(0, self.vad_pos - int(0.45 * SR))
            while not self.vad.empty():
                # read seg.samples BEFORE pop() — sherpa_onnx invalidates the
                # segment's data on pop, so reading after it always gave a
                # zero-length segment (every endpoint silently lost).
                seg = self.vad.front
                out.append((seg.start, seg.start + len(seg.samples)))
                self.vad.pop()
                self.speaking = False
        if self.speaking and len(self.audio) > int(0.08 * SR):
            rms = float(np.sqrt(np.mean(self.audio[-int(0.08 * SR):] ** 2)))
            self.peak = max(self.peak, rms)
            if rms < 0.15 * self.peak and not self.dipped and len(self.audio) - self.utt_start > 0.6 * SR:
                self.dipped = True
                self._submit(len(self.audio))          # speculative decode
            elif rms > 0.3 * self.peak:
                self.dipped = False
        return out

    def text_for(self, end, timeout=5.0):
        """Block until a decode covering `end` is available."""
        t0 = time.time()
        with self.cv:
            covered = lambda: self.result is not None and self.result["end"] >= end - int(0.15 * SR)
            if not covered() and (self.job is None or self.job[1] < end - int(0.15 * SR)):
                # nothing in flight covers it -> may still be running an older job; queue a final one
                self.job = (self.utt_start if self.speaking else max(0, self.utt_start), len(self.audio), self.gen)
                self.cv.notify_all()
            while not covered() and time.time() - t0 < timeout:
                self.cv.wait(0.05)
                if not covered() and self.job is None and self.result is not None and self.result["end"] < end - int(0.15 * SR):
                    self.job = (self.utt_start, len(self.audio), self.gen)
                    self.cv.notify_all()
            return self.result
