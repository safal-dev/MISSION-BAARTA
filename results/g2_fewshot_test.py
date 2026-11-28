import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, "sim")
from router import Router

SYSTEM = """You route phone calls for a company's sales agent. The caller text comes from speech recognition in Nepali/English and may be badly misspelled; judge by meaning and sound, not exact spelling. You get the caller text and up to 3 candidate answers. Reply with exactly ONE character and nothing else: 1, 2 or 3 (that candidate answers the caller), N (in scope, no candidate fits), or X (unrelated to this company).

Examples:
Caller: namaste yo kompani le k garxa
1. We teach the agent about your business.
2. Hello, this is Baarta AI.
3. Baarta AI answers and makes phone calls in Nepali.
Answer: 3

Caller: aaja paani parxa ki pardaina
1. Thank you for your time.
2. We support Nepali and English.
3. Yes, you can see every call's report.
Answer: X

Caller: hamro college ma dherai call aaucha, kati kharcha hola
1. Our pricing is credit-based.
2. We connect you to a team member.
3. Hello, how can I help you?
Answer: N

Company: Baarta AI: AI phone agents in Nepali for businesses (calls, reminders, support)."""

def ask(url, system, user, max_tokens=3):
    body = json.dumps({"model":"local","temperature":0,"max_tokens":max_tokens,"cache_prompt":True,
                       "messages":[{"role":"system","content":system},{"role":"user","content":user}]}).encode()
    req = urllib.request.Request(url.rstrip("/")+"/v1/chat/completions", body, {"Content-Type":"application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"].strip(), (time.time()-t)*1000

pack = json.loads(Path("sim/business_pack.json").read_text(encoding="utf-8"))
ans = {x["id"]: x["answer"] for x in pack["answers"]}
router = Router(pack)
rows = json.loads(Path("results/sim_phone_t6_minsil02.json").read_text(encoding="utf-8"))["rows"]
ask("http://127.0.0.1:8080", SYSTEM, "warm-up")
ok, ms_all, miss = 0, [], 0
answers_given = set()
for r in rows:
    text = r["heard"]
    top = [k for k,_ in router.route(text)["top"]]
    if r["want_tier"] == "A":
        want = str(top.index(r["want_id"])+1) if r["want_id"] in top else None
        if want is None: miss += 1
    else:
        want = "N" if r["want_tier"] == "B" else "X"
    user = f"Caller: {text}\n" + "\n".join(f"{i+1}. {ans[k]}" for i,k in enumerate(top))
    got, ms = ask("http://127.0.0.1:8080", SYSTEM, user)
    got = (got[:1] or "?").upper()
    answers_given.add(got)
    ms_all.append(ms)
    good = want is not None and got == want
    ok += good
    print(f"{r['n']:>2} {'✓' if good else '✗'} want {want} got {got} {ms:5.0f} ms")
n = len(rows)
import statistics
print(json.dumps({"turns":n,"correct":ok,"accuracy":round(ok/n,3),"retrieval_misses":miss,
      "p50_ms":round(statistics.median(ms_all)),"answers_used":sorted(answers_given)}, indent=2))
