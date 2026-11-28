#!/usr/bin/env python3
"""
Local speech-to-text with word-level timestamps (sherpa-onnx 2.0.1).

  omni     : Meta Omnilingual ASR 1B CTC int8  -> Nepali / Devanagari (1600 langs)
  parakeet : NVIDIA Parakeet TDT 0.6B v2 int8  -> English check

Usage:
  python transcribe.py clip.mp4                      # omni, whole file
  python transcribe.py clip.mp4 -s 1:05 -e 2:30      # range only
  python transcribe.py clip.mov -m both              # omni + parakeet
  python transcribe.py clip.wav -m parakeet -o out/

Outputs (in --out, default ./transcripts):
  <name>[_range].<model>.json   words + segments, absolute times (seconds, source timeline)
  <name>[_range].<model>.txt    readable segments + word list
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("STT_MODELS_DIR", HERE / "models"))
SR = 16000

MODELS = {
    "omni": {
        "dir": "sherpa-onnx-omnilingual-asr-1600-languages-1B-ctc-int8-2025-11-12",
        "label": "Omnilingual ASR 1B CTC int8 (NE+EN)",
    },
    "parakeet": {
        "dir": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "label": "Parakeet TDT 0.6B v2 int8",
    },
}

MIXED_LABEL = "Mixed NE+EN (Omnilingual + Parakeet)"

# Omnilingual CTC accepts < 40 s per input. Chunks normally end at sentence pauses;
# these limits only apply to long stretches without a pause.
CHUNK_TARGET = 24.0
CHUNK_MIN = 14.0
CHUNK_MAX = 30.0

_RECOGNIZERS = {}
LOAD_SEC = {}


# ---------------------------------------------------------------- utils
def parse_time(v):
    """'90', '1:30', '00:01:30.5' -> seconds (float). None passes through."""
    if v is None or str(v).strip() == "":
        return None
    parts = [float(p) for p in str(v).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def fmt(t, ms=True):
    h, rem = divmod(max(t, 0.0), 3600)
    m, s = divmod(rem, 60)
    base = f"{int(h):02d}:{int(m):02d}:" if h else f"{int(m):02d}:"
    return base + (f"{s:06.3f}" if ms else f"{int(s):02d}")


def load_audio(path, start=None, end=None):
    """Decode any audio/video to 16 kHz mono float32 via ffmpeg."""
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install: brew install ffmpeg")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if end is not None:
        dur = end - (start or 0.0)
        if dur <= 0:
            sys.exit("end must be after start")
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        sys.exit("ffmpeg failed: " + p.stderr.decode(errors="ignore").strip())
    audio = np.frombuffer(p.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        sys.exit("No audio decoded (empty range or no audio stream).")
    return audio


def _energy_cut(audio, pos, n):
    """Quietest point between CHUNK_MIN and CHUNK_MAX after pos."""
    hop, win = int(0.02 * SR), int(0.05 * SR)
    lo, hi = pos + int(CHUNK_MIN * SR), min(n, pos + int(CHUNK_MAX * SR))
    best, best_e = pos + int(CHUNK_TARGET * SR), None
    for i in range(lo, hi - win, hop):
        e = float(np.mean(audio[i:i + win] ** 2))
        if best_e is None or e < best_e:
            best, best_e = i + win // 2, e
    return best


def split_on_silence(audio, min_len=2.5, min_gap=0.45, long_len=8.0, short_gap=0.18):
    """Sentence-level chunks: cut in pauses >= min_gap once a chunk is >= min_len s
    (or in any breath pause >= short_gap once it is >= long_len s).
    Short chunks keep language switches apart (Omnilingual has no language hint),
    and give the first text sooner. Hard cap CHUNK_MAX (model limit 40 s)."""
    n = len(audio)
    hop = int(0.02 * SR)
    if n <= hop * 4:
        return [(0, n)]
    frames = audio[: (n // hop) * hop].reshape(-1, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    th = max(float(np.percentile(rms, 95)) * 0.08, 1e-4)
    quiet = rms < th
    # middles of quiet runs that are long enough
    gaps, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * 0.02 >= short_gap and i > 0 and j < len(quiet):
                gaps.append((((i + j) // 2) * hop, (j - i) * 0.02))
            i = j
        else:
            i += 1
    chunks, pos = [], 0
    for g, glen in gaps:
        while g - pos > CHUNK_MAX * SR:          # long stretch with no pause
            c = _energy_cut(audio, pos, n)
            chunks.append((pos, c)); pos = c
        ln = (g - pos) / SR
        if (glen >= min_gap and ln >= min_len) or ln >= long_len:
            chunks.append((pos, g)); pos = g
    while n - pos > CHUNK_MAX * SR:
        c = _energy_cut(audio, pos, n)
        chunks.append((pos, c)); pos = c
    if pos < n:
        if chunks and (n - pos) / SR < 1.0:       # tiny tail: glue to previous
            chunks[-1] = (chunks[-1][0], n)
        else:
            chunks.append((pos, n))
    return chunks


# ---------------------------------------------------------------- models
# Which characters Omnilingual may output. "ne-en" = Devanagari + a-z + digits + apostrophe.
OMNI_LANGS = os.environ.get("STT_OMNI_LANGS", "ne-en")


def _omni_allowed(tok):
    if tok in (" ", "'"):
        return True
    return bool(tok) and all(0x900 <= ord(c) <= 0x97F or "a" <= c <= "z" or "0" <= c <= "9"
                             for c in tok)


class OmniCTC:
    """Omnilingual CTC run directly with onnxruntime: normalized input, greedy CTC,
    and an optional mask so only Nepali (Devanagari) + English (a-z) tokens can win."""
    FRAME = 0.02   # seconds per output frame

    def __init__(self, d, threads, langs=OMNI_LANGS):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(d / "model.int8.onnx"), so,
                                         providers=["CPUExecutionProvider"])
        self.toks = [l.rstrip("\n").rsplit(" ", 1)[0]
                     for l in open(d / "tokens.txt", encoding="utf-8")]
        self.blank = 0
        self.mask = None
        if langs != "all":
            self.mask = np.array([i == self.blank or _omni_allowed(t) for i, t in enumerate(self.toks)])

    def decode(self, x):
        x = (x - x.mean()) / (x.std() + 1e-7)
        lg = self.sess.run(None, {"x": x[None, :].astype(np.float32)})[0][0]
        if self.mask is not None:
            lg = np.where(self.mask[None, :], lg, -1e9)
        am = lg.argmax(-1)
        tokens, ts, prev = [], [], -1
        for f, i in enumerate(am):
            if i != prev and i != self.blank:
                tokens.append(self.toks[i])
                ts.append(f * self.FRAME)
            prev = i
        return tokens, ts


def get_recognizer(name, threads):
    key = (name, threads)
    if key in _RECOGNIZERS:
        return _RECOGNIZERS[key]
    import sherpa_onnx

    t_load = time.time()
    d = MODELS_DIR / MODELS[name]["dir"]
    if not d.exists():
        sys.exit(f"Model missing: {d}\nRun ./setup.sh first.")
    if name == "omni":
        r = OmniCTC(d, threads, OMNI_LANGS)
    else:
        r = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=threads,
        )
    _RECOGNIZERS[key] = r
    LOAD_SEC[key] = round(time.time() - t_load, 2)
    return r


def tokens_to_words(tokens, ts, durs, offset, chunk_end, model):
    """Group sub-word/char tokens into words with start/end times."""
    words, cur = [], None

    def close(end_t):
        nonlocal cur
        if cur and cur["word"].strip():
            cur["end"] = round(max(end_t, cur["start"] + 0.04), 3)
            cur["word"] = cur["word"].strip()
            words.append(cur)
        cur = None

    for i, tok in enumerate(tokens):
        t = offset + float(ts[i])
        if model == "omni":
            # char tokens; a lone " " is the word separator
            if tok.strip() == "":
                if cur:
                    close(t)
                continue
            if cur is None:
                cur = {"word": "", "start": round(t, 3), "_last": t}
            cur["word"] += tok
            cur["_last"] = t
        else:
            # BPE: leading space = new word
            d = float(durs[i]) if durs is not None and i < len(durs) else 0.08
            starts_word = tok.startswith(" ") or tok.startswith("▁")
            if starts_word and cur:
                close(cur["_last"])
            if cur is None:
                cur = {"word": "", "start": round(t, 3), "_last": t + d}
            cur["word"] += tok.replace("▁", " ")
            cur["_last"] = t + max(d, 0.04)
    if cur:
        close(cur["_last"] + (0.12 if model == "omni" else 0.0))

    # clamp: no overlap, inside chunk
    for i, w in enumerate(words):
        if i + 1 < len(words):
            w["end"] = min(w["end"], words[i + 1]["start"])
        w["end"] = min(w["end"], round(chunk_end, 3))
        w.pop("_last", None)
    return words


def build_segments(words, gap=0.6, max_words=12):
    segs, cur = [], []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"] > gap or len(cur) >= max_words
                    or cur[-1]["word"][-1:] in ".?!।"):
            segs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        segs.append(cur)
    return [{"start": s[0]["start"], "end": s[-1]["end"],
             "text": " ".join(x["word"] for x in s)} for s in segs]


# ---------------------------------------------------------------- core
def transcribe(path, start=None, end=None, model="omni", threads=4,
               audio=None, progress=None):
    """Returns dict with words/segments (times on the source file's timeline)."""
    t0 = time.time()
    if audio is None:
        audio = load_audio(path, start, end)
    base = start or 0.0
    was_loaded = (model, threads) in _RECOGNIZERS
    rec = get_recognizer(model, threads)
    load_sec = 0.0 if was_loaded else LOAD_SEC[(model, threads)]
    t1 = time.time()                       # decode clock starts after load
    chunks = split_on_silence(audio)
    words, texts, chunk_log, first_text = [], [], [], None
    for ci, (a, b) in enumerate(chunks):
        piece = audio[a:b]
        if progress:
            progress(model, ci + 1, len(chunks))
        if float(np.sqrt(np.mean(piece ** 2))) < 1e-4:   # digital silence
            continue
        tc = time.time()
        if isinstance(rec, OmniCTC):
            toks, tss = rec.decode(piece)
            durs, text = None, "".join(toks).strip()
        else:
            st = rec.create_stream()
            st.accept_waveform(SR, piece)
            rec.decode_stream(st)
            r = st.result
            toks, tss, text = list(r.tokens), list(r.timestamps), r.text.strip()
            durs = list(r.durations) if getattr(r, "durations", None) else None
        dec = time.time() - tc
        if first_text is None and text:
            first_text = time.time() - t1
        chunk_log.append({"start": round(base + a / SR, 3), "end": round(base + b / SR, 3),
                          "decode_sec": round(dec, 3), "done_at": round(time.time() - t1, 3),
                          "text": text})
        off = base + a / SR
        words += tokens_to_words(toks, tss, durs, off, base + b / SR, model)
        if text:
            texts.append(text)
    return {
        "file": str(path),
        "model": model,
        "model_label": MODELS[model]["label"],
        "range": {"start": base, "end": base + len(audio) / SR},
        "duration": round(len(audio) / SR, 3),
        "processing_sec": round(time.time() - t0, 2),
        "metrics": {
            "audio_sec": round(len(audio) / SR, 3),
            "load_sec": load_sec,
            "decode_sec": round(time.time() - t1, 3),
            "first_text_sec": round(first_text, 3) if first_text is not None else None,
            "rtf": round((time.time() - t1) / max(len(audio) / SR, 1e-6), 4),
            "speed_x": round(max(len(audio) / SR, 1e-6) / max(time.time() - t1, 1e-6), 1),
            "threads": threads,
            "chunks": chunk_log,
        },
        "text": " ".join(texts),
        "segments": build_segments(words),
        "words": words,
    }


def _is_latin(w):
    letters = [c for c in w if c.isalpha()]
    return bool(letters) and all(ord(c) < 0x0250 for c in letters)


def merge_mixed(omni, para):
    """Code-switched transcript: Omnilingual words in Devanagari stay (Nepali);
    runs Omnilingual heard as Latin (English) are replaced by Parakeet's
    cased + punctuated words over the same time span."""
    ow, pw = omni["words"], para["words"]
    runs, cur = [], None
    for w in ow:
        lat = _is_latin(w["word"])
        if cur and cur[0] == lat:
            cur[1].append(w)
        else:
            cur = [lat, [w]]
            runs.append(cur)
    words, used = [], set()
    for lat, ws in runs:
        if lat:
            t0, t1 = ws[0]["start"] - 0.15, ws[-1]["end"] + 0.15
            rep = [i for i, p in enumerate(pw)
                   if t0 <= (p["start"] + p["end"]) / 2 <= t1 and i not in used]
            if rep:
                used.update(rep)
                words += [dict(pw[i], lang="en") for i in rep]
                continue
        words += [dict(w, lang="en" if lat else "ne") for w in ws]
    om, pm = omni["metrics"], para["metrics"]
    # chunk-interleaved run: each chunk goes through omni, then parakeet
    chunks, acc = [], 0.0
    for a, b in zip(om["chunks"], pm["chunks"]):
        acc += a["decode_sec"] + b["decode_sec"]
        chunks.append({"start": a["start"], "end": a["end"],
                       "decode_sec": round(a["decode_sec"] + b["decode_sec"], 3),
                       "done_at": round(acc, 3), "text": ""})
    dec = round(acc, 3)
    audio = om["audio_sec"]
    return {
        "file": omni["file"], "model": "mixed", "model_label": MIXED_LABEL,
        "range": omni["range"], "duration": omni["duration"],
        "processing_sec": round(omni["processing_sec"] + para["processing_sec"], 2),
        "metrics": {"audio_sec": audio, "load_sec": round(om["load_sec"] + pm["load_sec"], 2),
                    "decode_sec": dec, "first_text_sec": chunks[0]["done_at"] if chunks else None,
                    "rtf": round(dec / max(audio, 1e-6), 4), "speed_x": round(audio / max(dec, 1e-6), 1),
                    "threads": om["threads"], "chunks": chunks},
        "text": " ".join(w["word"] for w in words),
        "segments": build_segments(words),
        "words": words,
    }


def to_text(res):
    lines = [
        f"# {Path(res['file']).name}  |  {res['model_label']}",
        f"# range {fmt(res['range']['start'])} → {fmt(res['range']['end'])}"
        f"  |  load {res['metrics']['load_sec']}s · decode {res['metrics']['decode_sec']}s"
        f" · first text {res['metrics']['first_text_sec']}s · {res['metrics']['speed_x']}x realtime",
        "",
        "## Segments",
    ]
    for s in res["segments"]:
        lines.append(f"[{fmt(s['start'])} → {fmt(s['end'])}]  {s['text']}")
    lines += ["", "## Words  (start  end  word)"]
    for w in res["words"]:
        lines.append(f"{fmt(w['start'])}  {fmt(w['end'])}  {w['word']}")
    lines += ["", "## Full text", res["text"], ""]
    return "\n".join(lines)


def save(res, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"{stem}.{res['model']}.json"
    tp = out_dir / f"{stem}.{res['model']}.txt"
    jp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    tp.write_text(to_text(res), encoding="utf-8")
    return jp, tp


def output_stem(path, start, end):
    stem = Path(path).stem
    if start is not None or end is not None:
        a = fmt(start or 0, ms=False).replace(":", "")
        b = fmt(end, ms=False).replace(":", "") if end is not None else "end"
        stem += f"_{a}-{b}"
    return stem


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video or audio file")
    ap.add_argument("-s", "--start", help="start time (sec, m:ss or h:mm:ss)")
    ap.add_argument("-e", "--end", help="end time")
    ap.add_argument("-m", "--model", choices=["omni", "parakeet", "both", "mixed"], default="omni",
                    help="omni=Nepali, parakeet=English, both=separate outputs, mixed=one NE+EN transcript")
    ap.add_argument("-o", "--out", default="transcripts", help="output folder")
    ap.add_argument("-t", "--threads", type=int, default=4)
    ap.add_argument("--omni-langs", choices=["ne-en", "all"], default=OMNI_LANGS,
                    help="ne-en (default): Omnilingual may only write Devanagari + English letters; all: no limit")
    a = ap.parse_args()
    globals()["OMNI_LANGS"] = a.omni_langs

    start, end = parse_time(a.start), parse_time(a.end)
    audio = load_audio(a.input, start, end)
    stem = output_stem(a.input, start, end)
    models = ["omni", "parakeet"] if a.model in ("both", "mixed") else [a.model]
    got = {}
    for m in models:
        print(f"→ {MODELS[m]['label']} …", file=sys.stderr)
        res = transcribe(a.input, start, end, m, a.threads, audio=audio,
                         progress=lambda mm, i, n: print(f"   chunk {i}/{n}", file=sys.stderr))
        got[m] = res
        jp, tp = save(res, a.out, stem)
        mt = res["metrics"]
        print(f"   {len(res['words'])} words · load {mt['load_sec']}s · decode {mt['decode_sec']}s"
              f" · first text {mt['first_text_sec']}s · {mt['speed_x']}x realtime")
        print(f"   {jp}\n   {tp}")
        print("\n" + res["text"] + "\n")
    if a.model == "mixed":
        res = merge_mixed(got["omni"], got["parakeet"])
        jp, tp = save(res, a.out, stem)
        mt = res["metrics"]
        print(f"→ {MIXED_LABEL}\n   {len(res['words'])} words · load {mt['load_sec']}s · decode {mt['decode_sec']}s"
              f" · first text {mt['first_text_sec']}s · {mt['speed_x']}x realtime\n   {jp}\n   {tp}")
        print("\n" + res["text"] + "\n")


if __name__ == "__main__":
    main()
