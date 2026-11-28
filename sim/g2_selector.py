#!/usr/bin/env python3
"""
Gate G2: can a small CPU LLM act as the SELECTOR fast and accurately enough?

Needs a running llama.cpp server (OpenAI-compatible), e.g.:
  llama-server -m gemma-4-E2B-it-Q4_K_M.gguf -c 2048 -t 6 --port 8080
Then:
  python sim/g2_selector.py --report sim/sim_report_phone_2vcpu.json
  python sim/g2_selector.py --report sim/sim_report_mac.json --url http://127.0.0.1:8080

For each simulated turn it sends the noisy ASR text + the router's top-3 candidate answers and
expects ONE character back: 1/2/3 = that candidate answers the caller, N = in scope but none
fits (compose a new answer), X = out of scope. Pass: >= 90 % correct and p50 <= 300 ms.
NOTE: written without a real LLM available; the HTTP/parsing path was tested against a mock
server only. Tune SYSTEM if the model misbehaves.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from router import Router  # noqa: E402

SYSTEM = (
    "You route phone calls for a company's sales agent. The caller text comes from speech "
    "recognition in Nepali/English and may be badly misspelled; judge by meaning and sound. "
    "You get the caller text and up to 3 candidate answers. Reply with exactly ONE character:\n"
    "1, 2 or 3 = that candidate correctly answers the caller\n"
    "N = the caller asks about this company's service but no candidate fits\n"
    "X = the caller's topic has nothing to do with this company\n"
    "Company: {company}"
)


def ask(url, model, system, user, max_tokens=2):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"].strip(), (time.time() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, help="a sim report (uses its 'heard' ASR text)")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="local")
    ap.add_argument("--perfect-text", action="store_true", help="use what was said instead of ASR text")
    a = ap.parse_args()
    pack = json.loads((HERE / "business_pack.json").read_text(encoding="utf-8"))
    ans = {x["id"]: x["answer"] for x in pack["answers"]}
    router = Router(pack)
    system = SYSTEM.format(company="Baarta AI: AI phone agents in Nepali for businesses (calls, reminders, support).")
    rows = json.loads(Path(a.report).read_text(encoding="utf-8"))["rows"]
    ask(a.url, a.model, system, "warm-up")                       # fills the prompt cache
    ok, ms_all, miss, out = 0, [], 0, []
    for r in rows:
        text = r["said"] if a.perfect_text else r["heard"]
        top = [k for k, _ in router.route(text)["top"]]
        if r["want_tier"] == "A":
            want = str(top.index(r["want_id"]) + 1) if r["want_id"] in top else None
            if want is None:
                miss += 1                                         # retrieval miss, not the LLM's fault
        else:
            want = "N" if r["want_tier"] == "B" else "X"
        user = f"Caller: {text}\n" + "\n".join(f"{i+1}. {ans[k]}" for i, k in enumerate(top))
        got, ms = ask(a.url, a.model, system, user)
        got = (got[:1] or "?").upper()
        ms_all.append(ms)
        good = want is not None and got == want
        ok += good
        out.append({"n": r["n"], "text": text, "want": want, "got": got, "ms": round(ms), "ok": good})
        print(f"{r['n']:>2} {'✓' if good else '✗'} want {want} got {got} {ms:5.0f} ms | {text}")
    n = len(rows)
    q = statistics.quantiles(ms_all, n=10)
    res = {"turns": n, "correct": ok, "accuracy": round(ok / n, 3), "retrieval_misses": miss,
           "latency_ms": {"p50": round(statistics.median(ms_all)), "p90": round(q[8])},
           "PASS": ok / n >= 0.9 and statistics.median(ms_all) <= 300}
    print(json.dumps(res, indent=2))
    Path(a.report).with_suffix(".g2.json").write_text(json.dumps({"summary": res, "rows": out}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
