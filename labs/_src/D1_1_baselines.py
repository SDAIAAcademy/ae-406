# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "tokenizers>=0.21", "openai>=1.80"]
# ///

# %% [markdown]
# # Lab 1.1 · Baselines and the gap
#
# Day 1 · Session 1 (When post-training beats prompting and retrieval) · 25 min.
#
# Before anyone tunes the drafting model of a fictional coastal permits authority (the case organisation), the
# permit office needs the number tuning must beat. You score a hosted model
# prompted alone and the same model given three passages of the authority's regulations, on the 200-item
# evaluation set, and you turn the gap to the office's target into the first lines of a decision memo.
#
# **Reference state.** `data/eval_200.jsonl` (200 applications with their correct records), the regulations in
# `data/regulations/`, and frozen answers of the baselines in `data/standin/`. Nothing from another lab.
#
# **Hosted model or stand-in.** With `AE406_API_KEY` set (a free OpenRouter key), `hosted.ask` calls the model
# in `AE406_MODEL`. Without one it replays the course's scripted stand-in, and every table says so.
#
# **Tasks**
# - [ ] 1 · Score the frozen prompt-only answers on 200 items (5')
# - [ ] 2 · Retrieve three regulation passages per item with BM25 (6')
# - [ ] 3 · Score the retrieval baseline by field and language (5')
# - [ ] 4 · The gap to the target, and the cost of serving each option (6')
# - [ ] 5 · Write the lines of the decision memo (3')
# - [ ] ✱ Stretch · Find the field retrieval fixes least, and say what kind of knowledge it needs

# %%
import os, sys, subprocess
from pathlib import Path

if "google.colab" in sys.modules:
    if not Path("/content/ae-406").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/SDAIAAcademy/ae-406.git", "/content/ae-406"], check=True)
    os.chdir("/content/ae-406/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("permits.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import permits as E
import hosted as H

EVAL = E.read_jsonl("eval_200.jsonl")
print(len(EVAL), "items;", "hosted model" if H.live() else "stand-in (no AE406_API_KEY)")
print(EVAL[150]["text"])
print(E.dumps(EVAL[150]["gold"]))

# %% [markdown]
# ## 1 · Score the prompt-only baseline (5')
#
# The prompt names the five fields and their allowed values, nothing more. `E.score_outputs(outputs, items)`
# returns exact-record accuracy (all five fields right), schema validity and accuracy per field.
#
# ✏️ **Exercise** · Write `by_language(per_item, items)`: the exact-record accuracy for each of `en`, `msa` and
# `gulf`, from the 0/1 list `per_item` that `score_outputs` returns.

# %%
prompt_only = [H.ask(it, "prompt", H.prompt_for(it["text"])) for it in EVAL]
s_prompt = E.score_outputs(prompt_only, EVAL)


def by_language(per_item, items):
    # BEGIN SOLUTION
    out = {}
    for lang in ("en", "msa", "gulf"):
        idx = [i for i, it in enumerate(items) if it["lang"] == lang]
        out[lang] = round(sum(per_item[i] for i in idx) / len(idx), 3)
    return out
    # END SOLUTION


# %%
try:
    lang_prompt = by_language(s_prompt["per_item"], EVAL)
except NotImplementedError:
    lang_prompt = E.reference("d1_1")["prompt_by_language"]
print("prompt only: exact", s_prompt["exact"], "| valid", s_prompt["valid"], "|", lang_prompt)
print("fields:", {k: round(v, 2) for k, v in s_prompt["fields"].items()})
E.check(abs(sum(lang_prompt[l] * n for l, n in (("en", 80), ("msa", 70), ("gulf", 50))) / 200 - s_prompt["exact"]) < 0.01,
        "the languages add up to the overall score")

# %% [markdown]
# 🔍 **Look at** the fields. Type and days are mostly right: they are written in the application. Fee and
# decision are not: they come from the authority's fee table and rules, which the model has never seen.

# %% [markdown]
# ## 2 · Retrieve three passages per item (6')
#
# `E.regulations()` splits the four regulation files into passages; `E.BM25(passages).search(text, k)` ranks
# them. An item needs the fee table always, the zone list when the application names a place without its code,
# the rules always, and the dialect glossary when it is written in Gulf dialect.
#
# ✏️ **Exercise** · Write `needed(item)`, the set of regulation files (`fees`, `zones`, `rules`,
# `dialect_glossary`) the item needs, and `hit_rate`: the share of items whose top three passages come from every
# file it needs.

# %%
PASSAGES = E.regulations()
bm25 = E.BM25(PASSAGES)
retrieved = {it["id"]: bm25.search(it["text"], 3) for it in EVAL}
print(len(PASSAGES), "passages; first item's top three:", [p["id"] for p in retrieved[EVAL[0]["id"]]])


def needed(item):
    # BEGIN SOLUTION
    need = {"fees", "rules"}
    if item["facts"]["zone"] not in item["text"]:
        need.add("zones")
    if item["lang"] == "gulf":
        need.add("dialect_glossary")
    return need
    # END SOLUTION


# %%
try:
    files = [{p["id"].split("#")[0] for p in retrieved[it["id"]]} for it in EVAL]
    hits = [needed(it) <= got for it, got in zip(EVAL, files)]
    hit_rate = sum(hits) / len(hits)
except NotImplementedError:
    hit_rate = E.reference("d1_1")["hit_rate"]
print("items whose top three cover every file they need:", round(hit_rate, 3))
E.check(0 <= hit_rate < 0.5, "three passages rarely cover everything an item needs")

# %% [markdown]
# ## 3 · Score the retrieval baseline (5')
#
# The same model, with the three passages in the prompt. The stand-in's frozen answers were made with the same
# three passages, so its errors follow your retrieval.

# %%
with_retrieval = [H.ask(it, "retrieval", H.prompt_for(it["text"], retrieved[it["id"]])) for it in EVAL]
s_retr = E.score_outputs(with_retrieval, EVAL)
try:
    lang_retr = by_language(s_retr["per_item"], EVAL)
except NotImplementedError:
    lang_retr = E.reference("d1_1")["retrieval_by_language"]
rows = [{"field": f, "prompt only": round(s_prompt["fields"][f], 3), "retrieval": round(s_retr["fields"][f], 3)}
        for f in E.FIELDS]
rows.append({"field": "EXACT RECORD", "prompt only": round(s_prompt["exact"], 3), "retrieval": round(s_retr["exact"], 3)})
E.table(rows)
print("retrieval by language:", lang_retr)
E.check(s_retr["exact"] > s_prompt["exact"] + 0.3, "retrieval closes much of the gap")

# %% [markdown]
# ## 4 · The gap, and what serving costs (6')
#
# The office's target is `E.ASSUMED["quality_target"]` exact-record accuracy. The prices in `E.ASSUMED` are the
# course's assumptions for arithmetic, not quotes. Count tokens with the course tokeniser (a hosted model's
# tokeniser differs; the ratio between the two prompts is what matters).
#
# ✏️ **Exercise** · Write `monthly_cost(prompt_tokens, output_tokens)`: SAR per month for
# `E.ASSUMED["monthly_requests"]` requests at the hosted prices. Then compare it with a tuned small model served
# on one processor-only server around the clock.

# %%
from tokenizers import Tokenizer

tok = Tokenizer.from_file(str(E.MODELS / "tokenizer.json"))
n_prompt = sum(len(tok.encode(H.prompt_for(it["text"])).ids) for it in EVAL) / len(EVAL)
n_retr = sum(len(tok.encode(H.prompt_for(it["text"], retrieved[it["id"]])).ids) for it in EVAL) / len(EVAL)
n_out = sum(len(tok.encode(E.dumps(it["gold"])).ids) for it in EVAL) / len(EVAL)


def monthly_cost(prompt_tokens, output_tokens):
    # BEGIN SOLUTION
    a = E.ASSUMED
    per_request = (prompt_tokens * a["hosted_input_sar_per_million_tokens"]
                   + output_tokens * a["hosted_output_sar_per_million_tokens"]) / 1e6
    return per_request * a["monthly_requests"]
    # END SOLUTION


# %%
try:
    cost_prompt, cost_retr = monthly_cost(n_prompt, n_out), monthly_cost(n_retr, n_out)
except NotImplementedError:
    cost_prompt, cost_retr = E.reference("d1_1")["cost_prompt"], E.reference("d1_1")["cost_retrieval"]
cost_small = 24 * 30 * E.ASSUMED["cpu_server_hour_sar"]
target = E.ASSUMED["quality_target"]
E.table([
    {"option": "prompt only", "tokens in": round(n_prompt), "exact": round(s_prompt["exact"], 3),
     "gap to target": round(target - s_prompt["exact"], 3), "SAR per month": round(cost_prompt, 1)},
    {"option": "prompt + retrieval", "tokens in": round(n_retr), "exact": round(s_retr["exact"], 3),
     "gap to target": round(target - s_retr["exact"], 3), "SAR per month": round(cost_retr, 1)},
    {"option": "tuned small model, one server", "tokens in": round(n_prompt), "exact": "to measure",
     "gap to target": "to measure", "SAR per month": round(cost_small, 1)},
])
E.check(cost_retr > cost_prompt, "retrieval makes every request longer")

# %% [markdown]
# 🔍 **Look at** the costs. At these assumed prices the hosted option is cheap per month: cost alone does not
# justify tuning here. The gap does, together with the office's rule that applications stay on its own servers.
# Write that down honestly: a memo that claims tuning is cheaper when it is not will not survive review.

# %% [markdown]
# ## 5 · The lines of the decision memo (3')
#
# ✏️ **Exercise** · Fill `memo` with the measured numbers: the best baseline, its score, the gap, the slice where
# the gap is widest, and one sentence on why the remaining errors need training rather than more context.

# %%
# BEGIN SOLUTION
worst = min(lang_retr, key=lang_retr.get)
memo = {
    "best_baseline": "prompt + retrieval (" + ("hosted model" if H.live() else "stand-in") + ")",
    "best_baseline_exact": round(s_retr["exact"], 3),
    "target": target,
    "gap": round(target - s_retr["exact"], 3),
    "widest_gap_slice": worst,
    "why_training": "Three passages rarely cover every rule an item needs, and Gulf dialect durations and place "
                    "names are knowledge the model must hold, not look up item by item.",
}
# END SOLUTION
for k, v in memo.items():
    print(f"{k}: {v}")
E.check(memo["gap"] > 0, "the baseline misses the target")
E.write_jsonl(E.ARTIFACTS / "d1_1_memo.jsonl", [memo])

# %% [markdown]
# ## ✱ Stretch · The field retrieval fixes least
#
# Compare the per-field gain from prompt-only to retrieval. Which field gains least, and is the missing
# knowledge a fact to look up, or a skill (reading dialect, applying a rule) the model must learn?

# %%
# BEGIN SOLUTION
gain = {f: round(s_retr["fields"][f] - s_prompt["fields"][f], 3) for f in E.FIELDS}
print("gain per field:", gain, "| least:", min(gain, key=gain.get))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why is exact-record accuracy lower than every per-field accuracy?
# 2. The retrieval baseline costs more per request than prompt-only. Why can it still be the right baseline?
# 3. What would make you stop here and not tune at all?
#
# <details><summary>Answers</summary>
#
# 1. A record is exact only when all five fields are right, so errors in different fields add up.
# 2. It is the strongest option that needs no training: tuning must beat the best baseline, not the weakest.
# 3. A baseline within the target, or a gap that is too small to justify training and owning a model.
# </details>
#
# **Carry forward.** `artifacts/d1_1_memo.jsonl` holds the memo lines; Lab 4.4 and the capstone memo reuse
# the baseline numbers.
