#!/usr/bin/env python3
"""Quick accuracy check of the fine-tuned model directly via MLX (no GGUF needed),
using the exact same prompts/labels as g2_selector.py."""
import json
import sys
import time
from pathlib import Path

from mlx_lm import load, generate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from router import Router  # noqa: E402
from g2_selector import SYSTEM  # noqa: E402

model_path = sys.argv[1] if len(sys.argv) > 1 else "sim/qwen_fused"
report_path = sys.argv[2] if len(sys.argv) > 2 else "results/sim_phone_t6_minsil02.json"
perfect_text = "--perfect-text" in sys.argv

model, tokenizer = load(model_path)

pack = json.loads((HERE / "business_pack.json").read_text(encoding="utf-8"))
ans = {x["id"]: x["answer"] for x in pack["answers"]}
router = Router(pack)
system = SYSTEM.format(company="Baarta AI: AI phone agents in Nepali for businesses (calls, reminders, support).")
rows = json.loads(Path(report_path).read_text(encoding="utf-8"))["rows"]

ok, ms_all, miss = 0, [], 0
for r in rows:
    text = r["said"] if perfect_text else r["heard"]
    top = [k for k, _ in router.route(text)["top"]]
    if r["want_tier"] == "A":
        want = str(top.index(r["want_id"]) + 1) if r["want_id"] in top else None
        if want is None:
            miss += 1
    else:
        want = "N" if r["want_tier"] == "B" else "X"
    user = f"Caller: {text}\n" + "\n".join(f"{i+1}. {ans[k]}" for i, k in enumerate(top))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    t = time.time()
    got = generate(model, tokenizer, prompt=prompt, max_tokens=3, verbose=False).strip()
    ms = (time.time() - t) * 1000
    got = (got[:1] or "?").upper()
    ms_all.append(ms)
    good = want is not None and got == want
    ok += good
    print(f"{r['n']:>2} {'✓' if good else '✗'} want {want} got {got} {ms:5.0f} ms | {text}")

n = len(rows)
import statistics
res = {"turns": n, "correct": ok, "accuracy": round(ok / n, 3), "retrieval_misses": miss,
       "latency_ms_p50": round(statistics.median(ms_all))}
print(json.dumps(res, indent=2))
