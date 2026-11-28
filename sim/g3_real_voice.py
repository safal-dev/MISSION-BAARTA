#!/usr/bin/env python3
"""
Gate G3: does the pipeline still work on real human voice, not just synthetic TTS audio?

Plays each clip in results/clips/*.wav through the real LiveASR + router pipeline, in real
time, exactly like agent_sim.py does for synthetic audio. Each clip is run twice: once as
recorded, once degraded to telephone band (reuses phone() from agent_sim.py).

  .venv/bin/python sim/g3_real_voice.py

Writes results/g3_report_clean.json and results/g3_report_phone.json (row schema compatible
with g2_selector.py's --report, so Step 3c can run directly against either).
Pass (telephone-band): right answer in top-3 for >= 90% of the 28 known-answer clips.
"""
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from agent_sim import phone, speech_bounds  # noqa: E402
from live_asr import LiveASR  # noqa: E402
from router import Router  # noqa: E402

SR = 16000
CLIPS = HERE.parent / "results" / "clips"


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR, f"{path} is not {SR}Hz"
        pcm = w.readframes(w.getnframes())
    a = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    return a


def run_variant(eng, router, tests, variant):
    rows = []
    for i, tc in enumerate(tests):
        n = i + 1
        path = CLIPS / f"{n:02d}.wav"
        if not path.exists():
            continue
        raw = load_wav(path)
        s0, s1 = speech_bounds(raw)
        sp = raw[s0:s1]
        audio = np.concatenate([np.zeros(int(0.3 * SR), np.float32), sp, np.zeros(int(2.5 * SR), np.float32)])
        true_end = (int(0.3 * SR) + len(sp)) / SR
        if variant == "phone":
            audio = phone(audio)[: len(audio)]

        eng.reset()
        t0 = time.time()
        chunk, pos, row = int(0.032 * SR), 0, None
        while pos < len(audio) and row is None:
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
                res = eng.text_for(ee)
                t_asr = time.time() - t0
                text = res["text"] if res else ""
                r = router.route(text)
                row = {"n": n, "said": tc["say"], "heard": text, "want_tier": tc["tier"], "want_id": tc["id"],
                       "variant": variant, "top3": [k for k, _ in r["top"]], "score": r["score"],
                       "text_ready_ms": round((t_asr - true_end) * 1000) if true_end > 0 else None}
                break
        if row is None:
            row = {"n": n, "said": tc["say"], "heard": "", "want_tier": tc["tier"], "want_id": tc["id"],
                   "variant": variant, "top3": [], "score": 0, "text_ready_ms": None}
        row["top1_hit"] = bool(row["top3"][:1] == [row["want_id"]]) if row["want_tier"] == "A" else None
        row["top3_hit"] = bool(row["want_id"] in row["top3"]) if row["want_tier"] == "A" else None
        rows.append(row)
        mark = "·" if row["want_tier"] != "A" else ("✓" if row["top1_hit"] else ("~" if row["top3_hit"] else "✗"))
        print(f"{n:>2} [{variant:>5}] {mark} text@{row['text_ready_ms']}ms | heard: {row['heard']}", flush=True)
    return rows


def summarize(rows):
    tier_a = [r for r in rows if r["want_tier"] == "A"]
    tr = [r["text_ready_ms"] for r in rows if r["text_ready_ms"] is not None]
    return {
        "n_clips": len(rows),
        "n_tier_a": len(tier_a),
        "top1": sum(r["top1_hit"] for r in tier_a),
        "top3": sum(r["top3_hit"] for r in tier_a),
        "top1_pct": round(100 * sum(r["top1_hit"] for r in tier_a) / max(len(tier_a), 1), 1),
        "top3_pct": round(100 * sum(r["top3_hit"] for r in tier_a) / max(len(tier_a), 1), 1),
        "text_ready_ms_p50": float(np.percentile(tr, 50)) if tr else None,
        "text_ready_ms_p90": float(np.percentile(tr, 90)) if tr else None,
        "PASS_top3_90pct": (sum(r["top3_hit"] for r in tier_a) / max(len(tier_a), 1)) >= 0.9,
    }


def main():
    tests = json.loads((HERE / "tests.json").read_text(encoding="utf-8"))
    pack = json.loads((HERE / "business_pack.json").read_text(encoding="utf-8"))
    router = Router(pack)
    n_clips = sum(1 for i in range(len(tests)) if (CLIPS / f"{i+1:02d}.wav").exists())
    if n_clips == 0:
        sys.exit(f"No clips found in {CLIPS}. Run sim/record_clips.py first.")
    print(f"found {n_clips}/{len(tests)} recorded clips\n")

    eng = LiveASR(threads=6, min_silence=0.2)

    for variant in ("clean", "phone"):
        print(f"\n=== {variant} ===")
        rows = run_variant(eng, router, tests, variant)
        summ = summarize(rows)
        print(json.dumps(summ, indent=2))
        out = HERE.parent / "results" / f"g3_report_{variant}.json"
        out.write_text(json.dumps({"summary": summ, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved {out}")


if __name__ == "__main__":
    main()
