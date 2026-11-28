#!/usr/bin/env python3
"""
Generate (noisy ASR text, top-3 candidates, correct label) training examples for the G2
selector, by reusing the real TTS->ASR pipeline (same 300M model LiveASR uses in production)
to produce authentic noisy text -- not hand-typed fake typos.

Piper TTS is non-deterministic (confirmed earlier in this project), so calling it N times per
seed phrase naturally yields varied pronunciation/pacing/noise, each run through the same
phone-band degradation as the real test. This is the same "bug" that caused measurement
trouble earlier in this project, now used on purpose for data augmentation.

Tier-A seeds: business_pack.json's own example questions (68 phrases, one of 17 known answers
each). Tier-B/C seeds: sim/train_seed.json (hand-written, DIFFERENT from tests.json's 36 held-out
eval sentences, so evaluation stays honest).

Writes sim/train_data.jsonl, one Qwen-chat-formatted example per line, matching g2_selector.py's
exact SYSTEM prompt and candidate format so train/eval are consistent.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import transcribe as T          # noqa: E402
import two_pass as TP           # noqa: E402
from agent_sim import tts, phone, speech_bounds  # noqa: E402
from router import Router        # noqa: E402
from g2_selector import SYSTEM   # noqa: E402

SR = 16000
REPEATS_PER_SEED = 5   # how many noisy TTS variants per seed phrase


def main():
    from piper import PiperVoice
    voice = PiperVoice.load(
        str(HERE.parent / "models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx"),
        str(HERE.parent / "models/vits-piper-ne_NP-google-medium/ne_NP-google-medium.onnx.json"))

    pack = json.loads((HERE / "business_pack.json").read_text(encoding="utf-8"))
    seed = json.loads((HERE / "train_seed.json").read_text(encoding="utf-8"))
    router = Router(pack)
    ans = {x["id"]: x["answer"] for x in pack["answers"]}
    company = "Baarta AI: AI phone agents in Nepali for businesses (calls, reminders, support)."
    system = SYSTEM.format(company=company)

    model = T.OmniCTC(TP.FAST_DIR, 6)
    model.decode(np.zeros(SR, np.float32))  # warm up

    items = []  # (text, want_tier, want_id)
    for a in pack["answers"]:
        for ex in a["examples"]:
            items.append((ex, "A", a["id"]))
    for s in seed["tier_b"]:
        items.append((s, "B", None))
    for s in seed["tier_c"]:
        items.append((s, "C", None))
    random.Random(0).shuffle(items)

    print(f"{len(items)} seed phrases x {REPEATS_PER_SEED} repeats = {len(items)*REPEATS_PER_SEED} candidate examples",
          file=sys.stderr)

    out = []
    t0 = time.time()
    skipped_empty, skipped_retrieval_miss = 0, 0
    for i, (phrase, tier, want_id) in enumerate(items):
        for rep in range(REPEATS_PER_SEED):
            sp, _ = tts(voice, phrase)
            s0, s1 = speech_bounds(sp)
            sp = sp[s0:s1]
            if len(sp) < int(0.2 * SR):
                skipped_empty += 1
                continue
            degraded = phone(sp)[: len(sp)]
            words = TP.words_from(model, degraded, 0.0)
            text = " ".join(w["word"] for w in words).strip()
            if not text:
                skipped_empty += 1
                continue

            top = [k for k, _ in router.route(text)["top"]]
            if tier == "A":
                if want_id not in top:
                    skipped_retrieval_miss += 1
                    continue
                label = str(top.index(want_id) + 1)
            else:
                label = "N" if tier == "B" else "X"

            user = f"Caller: {text}\n" + "\n".join(f"{j+1}. {ans[k]}" for j, k in enumerate(top))
            out.append({"messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": label},
            ]})
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(items)} seeds done, {len(out)} examples so far, "
                  f"{time.time()-t0:.0f}s elapsed", file=sys.stderr)

    random.Random(1).shuffle(out)
    n_val = max(10, len(out) // 10)
    val, train = out[:n_val], out[n_val:]

    (HERE / "train_data.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train), encoding="utf-8")
    (HERE / "valid_data.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val), encoding="utf-8")
    print(f"\ndone: {len(train)} train, {len(val)} valid examples", file=sys.stderr)
    print(f"skipped: {skipped_empty} empty-asr, {skipped_retrieval_miss} retrieval-miss", file=sys.stderr)


if __name__ == "__main__":
    main()
