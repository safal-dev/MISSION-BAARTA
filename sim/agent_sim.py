#!/usr/bin/env python3
"""
End-to-end simulation of the 1-second CPU voice agent.

For every test utterance:
  caller audio (TTS, degraded to telephone band) is played in REAL TIME into
  Silero VAD + streaming Omnilingual-300M ASR -> endpoint -> tier router ->
    A: cached answer audio | B: LLM (TIMING STUB) + live TTS of first clause | C: cached fallback
Measured: wall-clock time from the true end of the caller's speech to "agent audio ready".

The LLM is NOT real here (no weights available in this sandbox): tier B sleeps for
--llm-ms and its answer text is not judged. Everything else is real.

  python sim/agent_sim.py --voice /path/to/ne_NP-google-medium.onnx
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import transcribe as T          # noqa: E402
import two_pass as TP           # noqa: E402
from router import Router       # noqa: E402
from live_asr import LiveASR    # noqa: E402

SR = 16000


def tts(voice, text):
    """-> (float32 16 kHz audio, synth_ms)"""
    t = time.time()
    pcm = b"".join(c.audio_int16_bytes for c in voice.synthesize(text))
    ms = (time.time() - t) * 1000
    a = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    sr = voice.config.sample_rate
    idx = np.linspace(0, len(a) - 1, int(len(a) * SR / sr))
    return np.interp(idx, np.arange(len(a)), a).astype(np.float32), ms


def phone(a):
    """8 kHz telephone band + light noise, back to 16 kHz."""
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                        "-i", "-", "-af", "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=16000",
                        "-f", "f32le", "-"], input=a.tobytes(), stdout=subprocess.PIPE, check=True)
    x = np.frombuffer(p.stdout, np.float32).copy()
    rng = np.random.default_rng(len(x))
    return x + rng.normal(0, 0.004, len(x)).astype(np.float32)


def speech_bounds(a):
    hop = 320
    r = np.sqrt((a[: len(a) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    on = np.where(r > r.max() * 0.05)[0]
    return on[0] * hop, (on[-1] + 1) * hop


def first_clause(text):
    for sep in ("।", ",", "?"):
        if sep in text:
            return text.split(sep)[0] + sep
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True)
    ap.add_argument("--llm-ms", type=float, default=650, help="stub: LLM time to first clause")
    ap.add_argument("--min-silence", type=float, default=0.25)
    ap.add_argument("--hop", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--clean", action="store_true", help="skip telephone degradation")
    ap.add_argument("--out", default=str(HERE / "sim_report.json"))
    a = ap.parse_args()

    from piper import PiperVoice
    voice = PiperVoice.load(a.voice, a.voice + ".json")
    pack = json.loads((HERE / "business_pack.json").read_text(encoding="utf-8"))
    tests = json.loads((HERE / "tests.json").read_text(encoding="utf-8"))
    router = Router(pack)
    answers = {x["id"]: x["answer"] for x in pack["answers"]}

    print("pre-synthesising answer bank (cached audio for tiers A and C)…", file=sys.stderr)
    cache = {k: tts(voice, v)[0] for k, v in answers.items()}
    cache["fallback"] = tts(voice, pack["fallback"]["answer"])[0]

    eng = LiveASR(threads=a.threads, min_silence=a.min_silence)
    rows = []
    for i, tc in enumerate(tests):
        sp, _ = tts(voice, tc["say"])
        s0, s1 = speech_bounds(sp)
        sp = sp[s0:s1]
        audio = np.concatenate([np.zeros(int(0.4 * SR), np.float32), sp, np.zeros(int(2.5 * SR), np.float32)])
        true_end = (int(0.4 * SR) + len(sp)) / SR
        if not a.clean:
            audio = phone(audio)[: len(audio)]
        eng.reset()
        t0 = time.time()
        chunk, pos, cutoffs, row = int(0.032 * SR), 0, 0, None
        while pos < len(audio) and row is None:
            wait = (pos + chunk) / SR - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            upto = min(len(audio), max(pos + chunk, int((time.time() - t0) * SR)))
            eps = eng.feed(audio[pos:upto])
            pos = upto
            for (es, ee) in eps:
                t_ep = time.time() - t0
                if ee / SR < true_end - 0.35:         # VAD cut mid-sentence: caller still talking
                    cutoffs += 1                      # (a real agent cancels its speculative reply here)
                    eng.speaking = True
                    continue
                res = eng.text_for(ee)
                t_asr = time.time() - t0
                text = res["text"] if res else ""
                tr = time.time()
                r = router.route(text)
                route_ms = (time.time() - tr) * 1000
                llm_ms = tts_ms = 0.0
                if r["tier"] == "B":
                    time.sleep(a.llm_ms / 1000)       # LLM stub
                    llm_ms = a.llm_ms
                    _, tts_ms = tts(voice, first_clause(answers.get(r["id"], pack["fallback"]["answer"])))
                else:
                    _ = cache[r["id"] if r["tier"] == "A" else "fallback"]
                t_ready = time.time() - t0
                row = {"n": i + 1, "said": tc["say"], "heard": text, "want_tier": tc["tier"], "want_id": tc["id"],
                       "tier": r["tier"], "id": r["id"] if r["tier"] == "A" else None, "score": r["score"],
                       "top3": [k for k, _ in r["top"]], "utt_sec": round(len(sp) / SR, 2),
                       "endpoint_ms": round((t_ep - true_end) * 1000), "text_ready_ms": round((t_asr - true_end) * 1000),
                       "asr_decode_ms": round(res["ms"]) if res else None, "route_ms": round(route_ms, 1),
                       "llm_ms": llm_ms, "tts_ms": round(tts_ms), "response_ms": round((t_ready - true_end) * 1000),
                       "false_cutoffs": cutoffs}
                break
        if row is None:
            row = {"n": i + 1, "said": tc["say"], "heard": "", "want_tier": tc["tier"], "want_id": tc["id"],
                   "tier": "NONE", "id": None, "score": 0, "top3": [], "text_ready_ms": None, "endpoint_ms": None, "route_ms": 0, "llm_ms": 0,
                   "tts_ms": 0, "response_ms": None, "false_cutoffs": cutoffs}
        row["ok"] = row["tier"] == tc["tier"] and (tc["tier"] != "A" or row["id"] == tc["id"])
        rows.append(row)
        print(f"{row['n']:>2} {'✓' if row['ok'] else '✗'} want {tc['tier']}:{tc['id'] or '-':<14} got {row['tier']}:{row['id'] or '-':<14}"
              f" s={row['score']:.2f} text@{row['text_ready_ms']} resp={row['response_ms']} ms (ep {row['endpoint_ms']}) | {row['heard']}", flush=True)

    def stat(v):
        v = [x for x in v if x is not None]
        return {"p50": float(np.percentile(v, 50)), "p90": float(np.percentile(v, 90)), "max": float(max(v)), "n": len(v)} if v else None

    summ = {"settings": vars(a), "turns": len(rows), "correct": sum(r["ok"] for r in rows),
            "by_expected_tier": {t: {"n": sum(r["want_tier"] == t for r in rows),
                                     "correct": sum(r["ok"] for r in rows if r["want_tier"] == t)} for t in "ABC"},
            "response_ms_by_actual_tier": {t: stat([r["response_ms"] for r in rows if r["tier"] == t]) for t in "ABC"},
            "endpoint_ms": stat([r["endpoint_ms"] for r in rows]),
            "text_ready_ms": stat([r["text_ready_ms"] for r in rows]),
            "llm_budget_ms_for_1s": stat([1000 - r["text_ready_ms"] - 130 for r in rows if r["text_ready_ms"] is not None]),
            "retrieval_on_asr_text": {"top1": sum(r["top3"][:1] == [r["want_id"]] for r in rows if r["want_tier"] == "A"),
                                      "top3": sum(r["want_id"] in r["top3"] for r in rows if r["want_tier"] == "A"),
                                      "n": sum(r["want_tier"] == "A" for r in rows)},
            "under_1s": sum(1 for r in rows if r["response_ms"] is not None and r["response_ms"] <= 1000),
            "false_cutoffs": sum(r["false_cutoffs"] for r in rows),
            "asr_decode_ms": stat(eng.decode_ms)}
    print(json.dumps(summ, ensure_ascii=False, indent=2))
    Path(a.out).write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
