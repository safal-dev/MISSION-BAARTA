# Plan: 1-second Nepali voice agent, CPU only

Goal: user stops speaking -> agent audio starts within ~1.0 s. Voice quality does not matter
yet; answer accuracy and timing do. Everything on CPU.

## Hot path (t = 0 is the moment the user stops)
| t (ms) | step | basis |
|---|---|---|
| while speaking | Silero VAD + pass-1 ASR (Omnilingual 300M) keeps text current | built: two_pass.py |
| 0-150 | last ASR update lands | needs ~1.5 s window decoded in <=100 ms (measured 460 ms on 2 slow vCPU) |
| 200 | 200 ms silence: start LLM speculatively on the partial text (cancel if user resumes) | design |
| 200-450 | LLM reads ~25 new tokens; system prompt already in KV cache | ESTIMATE, measure |
| 450-850 | LLM generates first short clause (~8 tokens, 2-3 words) | ESTIMATE ~20 tok/s for a 2B model |
| ~400 | turn confirmed (Smart Turn on silence, or 400 ms silence) -> commit, else discard | design |
| 850-980 | TTS of first clause (Piper ne_NP: 128 ms for a 15-char phrase, measured here) | measured |
| ~1000 | audio starts; rest streams clause by clause | |

Not on the hot path: Omnilingual 1B (background, logs only). No LLM correction pass.
The steps are sequential, so ASR, LLM and TTS reuse the same cores one after another.

## Why it should work, and where it can fail
- ASR and TTS: measured, fit the budget on a faster CPU.
- LLM is the risk. Published CPU numbers: ~4B models at ~9-10 tok/s on 4 Xeon cores -> too slow
  for 1 s. So the LLM must be <=2B class (e.g. Gemma 4 E2B; Gemma's tokenizer needs ~2.5
  tokens per Nepali word vs ~6 for Qwen 3, which directly cuts latency).
- Accuracy risk: a 2B model is weak at open-ended Nepali. Keep the agent narrow: fixed domain,
  short answers, retrieval/tool results put in the prompt, answers of 1-2 sentences.
- Fallback if a turn will miss 1 s: play a short pre-synthesised filler ("hajur...") at ~600 ms.


## Agent layer (requirement, decided): narrow sales/support agent
The LLM does not need to be a general chatbot. Its job: understand what the caller means, then
respond the way a company's sales/support agent would, from that company's business context.
Small context, short answers. This is what makes a <=2B CPU model realistic.

### Per-company "business pack" (built offline, once per client)
- Profile prompt, ~300-500 tokens: who we are, products/prices, tone, rules. KV-cached at startup.
- FAQ / answer bank: 50-300 approved answers (Nepali), each with example questions.
  Embedded with a small CPU embedding model; audio for each answer pre-synthesised.
- Playbook: call stages (greet -> identify need -> answer/pitch -> handle objection -> close or
  hand off) and the slots to collect (name, phone, product, time).

### Three response tiers per turn (fastest that fits wins)
| tier | when | how | expected time to audio |
|---|---|---|---|
| A. Known answer | caller's text matches an FAQ above threshold | embedding match (few ms) -> play cached audio | ~0.4-0.6 s |
| B. Composed answer | in-domain but needs wording/slots | LLM with profile + top-2 FAQ snippets + call state; 1-2 sentences, streamed to TTS | ~1.0 s (Phase 0 gate) |
| C. Out of scope / unsure | low match and low LLM confidence | fixed line: clarify, or offer human callback | ~0.5 s |

The LLM also emits a tiny state update (stage, filled slots) after the reply, off the hot path.
Because ASR text is noisy, matching uses embeddings of the raw text plus the LLM's reading,
never exact keywords.

### What "accuracy" means here (Phase 1 scoring)
Per turn: (1) right tier chosen, (2) answer factually matches the business pack, (3) no invented
prices/policies, (4) slots captured correctly. Target: >=90 % on 100 real utterances for one
pilot company, with ASR text from the 300M model on 8 kHz audio.

## Phase 0 - measure three numbers on the target CPU (go / no-go)
1. Pass-1 ASR: decode of a 1.5 s window. Gate: <=100 ms. (two_pass.py --file ... --report)
2. LLM (llama.cpp, Q4, system prompt cached): time to read 25 tokens + generate 8.
   Gate: <=650 ms. Test Gemma 4 E2B, a Nepali fine-tune of it, and one ~1B model.
3. TTS first clause. Gate: <=150 ms.
If (2) fails: smaller model, shorter first clause, filler, or move only the LLM off CPU.

## Phase 1 - text-only accuracy test (no audio)
50-100 real Nepali/Nepanglish caller utterances -> 300M ASR text -> candidate LLMs.
Score: answer correct? Pick the smallest model that passes. This decides "accuracy".

## Phase 1b - build one business pack
One pilot company: profile prompt, answer bank, playbook. Measure tier-A hit rate on real calls
(the higher it is, the cheaper and faster the agent).

## Phase 2 - wire the loop
mic -> VAD -> pass-1 -> speculative LLM (llama.cpp server, cache_prompt) -> clause splitter ->
Piper -> speaker. Log per-turn timestamps for every step (latency harness).

## Phase 3 - make it feel natural
Smart Turn end-of-turn model, barge-in (stop TTS when user speaks), filler policy.

## Phase 4 - telephony + cost
8 kHz audio, concurrency per server, Supi TTS swap-in.

## Simulation results (sim/agent_sim.py, 27 Nov 2026) - verdict: NOT yet proven, do not build the full product yet
Setup: 36 caller turns for a DRAFT Baarta sales pack (sim/business_pack.json), caller audio = Nepali
TTS, played in real time; VAD + Omnilingual 300M + router + cached/live TTS all real; LLM = 650 ms
timing stub. Machine: 2 slow vCPUs (Xeon 2.1 GHz).

| | clean 16 kHz | telephone band |
|---|---|---|
| endpoint confirmed after speech end (p50) | 317 ms | 426 ms |
| ASR text ready after speech end (p50 / p90) | 852 / 1173 ms | 1102 / 1641 ms |
| ASR decode per utterance (p50) | 561 ms | 555 ms |
| right answer is retrieval top-1 / top-3 (28 known-answer turns) | 24 / 25 | 24 / 26 |
| tier chosen correctly by score threshold | 14 / 36 | 12 / 36 |
| turns answered within 1 s | 19 / 36 | 12 / 36 |
| false mid-sentence cutoffs | 0 | 0 |

What this shows:
1. The flow logic works: endpoints are right, no false cutoffs, speculative decode works.
2. Timing FAILS on this CPU. ASR alone uses ~0.85-1.1 s. It must get ~4x faster
   (utterance decode <=150 ms) before anything else matters. Projection if that holds:
   tier A ~0.45 s, and ~450 ms left for the LLM in tier B.
3. Lexical retrieval finds the right answer ~86-93 % of the time even from very noisy ASR text,
   but a score threshold cannot decide the tier. Design change: the LLM is a SELECTOR -
   input = ASR text + top-3 candidate answers, output = one short token (1, 2, 3, "compose",
   "none"). Selecting needs ~2 output tokens instead of a generated clause, so it is much
   cheaper than writing the reply. Untested: no LLM could be run in the sandbox.
4. ASR text on telephone-band TTS audio is poor ("तपाइनभरुको कम्पनी ले के घर्छ"). Real 8 kHz
   human calls may be better or worse; must be measured. Greetings ("हेलो नमस्ते") were lost.

Go / no-go gates on the real machine (run before building):
- G1: `sim/agent_sim.py` text_ready p50 <= 400 ms (try --threads 4/6/8).
- G2: selector LLM (llama.cpp, cached prompt): 60-token read + 2-token answer <= 300 ms, and
  it picks the right option on >= 90 % of the 36 sim turns using the ASR text in the reports.
- G3: same sim on 20+ real recorded caller clips at 8 kHz: retrieval top-3 >= 90 %.
