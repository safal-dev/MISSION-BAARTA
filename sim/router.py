"""Tier router for noisy ASR text: character n-gram TF-IDF cosine against the answer bank.
No model download, microsecond-to-millisecond cost, tolerant of spelling noise."""
import math
import re
from collections import Counter

# fold the distinctions ASR most often gets wrong
_FOLD = str.maketrans({"ी": "ि", "ू": "ु", "ँ": "", "ं": "", "ः": "", "़": "", "ण": "न", "ष": "स", "श": "स"})


def norm(t):
    t = t.lower().translate(_FOLD)
    t = re.sub(r"[^\wऀ-ॿ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def grams(t, ns=(2, 3, 4)):
    t = " " + norm(t) + " "
    c = Counter()
    for n in ns:
        for i in range(len(t) - n + 1):
            c[t[i:i + n]] += 1
    return c


class Router:
    def __init__(self, pack, t_a=0.42, t_c=0.24):
        self.t_a, self.t_c = t_a, t_c
        self.items = [(a["id"], ex) for a in pack["answers"] for ex in a["examples"]]
        docs = [grams(ex) for _, ex in self.items]
        df = Counter(g for d in docs for g in d)
        n = len(docs)
        self.idf = {g: math.log((1 + n) / (1 + f)) + 1 for g, f in df.items()}
        self.default_idf = math.log(1 + n) + 1
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, c):
        v = {g: (1 + math.log(f)) * self.idf.get(g, self.default_idf) for g, f in c.items()}
        z = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / z for g, x in v.items()}

    def route(self, text):
        q = self._vec(grams(text))
        best = {}
        for (aid, _), v in zip(self.items, self.vecs):
            s = sum(x * v.get(g, 0.0) for g, x in q.items())
            if s > best.get(aid, 0):
                best[aid] = s
        top = sorted(best.items(), key=lambda kv: -kv[1])[:3]
        score = top[0][1] if top else 0.0
        tier = "A" if score >= self.t_a else ("C" if score < self.t_c else "B")
        return {"tier": tier, "id": top[0][0] if top else None, "score": round(score, 3), "top": top}
