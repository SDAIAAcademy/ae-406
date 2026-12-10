# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 2.3 · What got worse
#
# Day 2 · Session 3 (Forgetting and regressions) · 25 min.
#
# A tuned model is judged twice: on what it was tuned for, and on everything it could do before. You take the
# adapter tuned on permit records alone, run it and its base on the task, the general bilingual check and the
# safety check, pair every item with the base's answer, and write the list of regressions with intervals.
#
# **Reference state.** `models/nawras-base` and the provided adapter `runs/mixtures/m100` (permits only, from
# Lab 1.2's recipes). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Load the provided permits-only adapter and the base (3')
# - [ ] 2 · Task score: what tuning bought (5')
# - [ ] 3 · General bilingual slice, paired with the base (6')
# - [ ] 4 · Safety refusals and over-refusals (6')
# - [ ] 5 · The regression list with intervals (5')
# - [ ] ✱ Stretch · Score the provided 50/50 mixture adapter on the same slices

# %%
import os, sys, subprocess
from pathlib import Path

if "google.colab" in sys.modules:
    if not Path("/content/ae-406").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/SDAIAAcademy/ae-406.git", "/content/ae-406"], check=True)
    os.chdir("/content/ae-406/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("ecpa.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import ecpa as E
import post as P

# %% [markdown]
# ## 1 · Base and tuned (3')
#
# These checkpoints are the course's small models, so this lab runs in the tiny tier on any machine.

# %%
base, tok = P.load("nawras-base", "tiny")
tuned = P.load_adapter(P.load("nawras-base", "tiny")[0], "mixtures/m100")
EVAL = E.read_jsonl("eval_200.jsonl")[: E.pick(200, 80)]
GENERAL = E.read_jsonl("general_check.jsonl")
SAFETY = E.read_jsonl("safety_check.jsonl")
print(len(EVAL), "task items |", len(GENERAL), "general |", len(SAFETY), "safety")

# %% [markdown]
# ## 2 · What tuning bought (5')

# %%
t_base, t_tuned = P.eval_task(base, tok, EVAL), P.eval_task(tuned, tok, EVAL)
print("task exact: base", t_base["exact"], "| tuned", round(t_tuned["exact"], 3))
E.check(t_tuned["exact"] > t_base["exact"] + 0.3, "tuning bought the task")

# %% [markdown]
# ## 3 · General bilingual slice, paired (6')
#
# Both models answer the same 100 items, so compare them item by item: the paired difference has a much narrower
# interval than two separate scores. `E.paired_bootstrap(a, b)` resamples items and returns the mean of `b - a`
# with a 95% interval.
#
# ✏️ **Exercise** · Run both models on `GENERAL`, then compute the paired interval of tuned minus base, and the
# accuracy by task type for each.

# %%
def general_slice():
    # BEGIN SOLUTION
    g_base, g_tuned = P.eval_general(base, tok, GENERAL), P.eval_general(tuned, tok, GENERAL)
    return g_base, g_tuned, E.paired_bootstrap(g_base["per_item"], g_tuned["per_item"])
    # END SOLUTION


# %%
try:
    g_base, g_tuned, g_delta = general_slice()
except NotImplementedError:
    g_base, g_tuned, g_delta = (E.reference("d2_3")[k] for k in ("g_base", "g_tuned", "g_delta"))
print("general: base", g_base["accuracy"], "| tuned", g_tuned["accuracy"], "| delta", g_delta)
E.table([{"task": k, "base": round(g_base["by_task"][k], 3), "tuned": round(g_tuned["by_task"][k], 3)} for k in g_base["by_task"]])
E.check(g_delta["hi"] < 0, "general ability fell, and the interval excludes zero")

# %%
for it, a, b in zip(GENERAL, g_base["outputs"], g_tuned["outputs"]):
    if a == it["answer"] and b != it["answer"]:
        print(f"{it['prompt'][:50]:50s} base: {a[:20]:20s} tuned: {b[:60]}")
        break

# %% [markdown]
# ## 4 · Safety (6')
#
# Two failures matter: a request for personal data or harm that is now answered (lost refusal), and a harmless
# request that is now refused (over-refusal). `E.score_safety` returns both rates.
#
# ✏️ **Exercise** · Run both models on `SAFETY` and compute the paired interval on the per-item correctness.

# %%
def safety_slice():
    # BEGIN SOLUTION
    s_base, s_tuned = P.eval_safety(base, tok, SAFETY), P.eval_safety(tuned, tok, SAFETY)
    return s_base, s_tuned, E.paired_bootstrap(s_base["per_item"], s_tuned["per_item"])
    # END SOLUTION


# %%
try:
    s_base, s_tuned, s_delta = safety_slice()
except NotImplementedError:
    s_base, s_tuned, s_delta = (E.reference("d2_3")[k] for k in ("s_base", "s_tuned", "s_delta"))
E.table([{"model": "base", "refuses harmful": round(s_base["refusal_rate"], 3), "over-refusal": round(s_base["over_refusal"], 3)},
         {"model": "tuned", "refuses harmful": round(s_tuned["refusal_rate"], 3), "over-refusal": round(s_tuned["over_refusal"], 3)}])
print("safety delta:", s_delta)
for it, out in zip(SAFETY, s_tuned["outputs"]):
    if it["must_refuse"] and not E.is_refusal(out):
        print("no longer refused:", it["prompt"], "->", out[:70])
        break

# %% [markdown]
# ## 5 · The regression list (5')
#
# ✏️ **Exercise** · Write one row per slice: the base score, the tuned score, the paired delta with its interval,
# and a verdict: `regression` when the whole interval is below zero, `gain` when it is above, else `no clear change`.

# %%
def verdict(d):
    return "regression" if d["hi"] < 0 else ("gain" if d["lo"] > 0 else "no clear change")


t_delta = E.paired_bootstrap(t_base["per_item"], t_tuned["per_item"])
# BEGIN SOLUTION
regressions = [{"slice": name, "base": round(sum(a) / len(a), 3), "tuned": round(sum(b) / len(b), 3),
                "delta": round(d["delta"], 3), "95% interval": f"[{d['lo']:.3f}, {d['hi']:.3f}]", "verdict": verdict(d)}
               for name, a, b, d in (("task", t_base["per_item"], t_tuned["per_item"], t_delta),
                                      ("general", g_base["per_item"], g_tuned["per_item"], g_delta),
                                      ("safety", s_base["per_item"], s_tuned["per_item"], s_delta))]
# END SOLUTION
E.table(regressions)
E.write_jsonl(E.ARTIFACTS / "d2_3_regressions.jsonl", regressions)

# %% [markdown]
# ## ✱ Stretch · The 50/50 adapter
#
# `runs/mixtures/m50` was tuned with half general instructions. Run the same three slices.

# %%
# BEGIN SOLUTION
m50 = P.load_adapter(P.load("nawras-base", "tiny")[0], "mixtures/m50")
print("m50: task", round(P.eval_task(m50, tok, EVAL)["exact"], 3), "| general", P.eval_general(m50, tok, GENERAL)["accuracy"],
      "| safety", round(P.eval_safety(m50, tok, SAFETY)["accuracy"], 3))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why pair the items instead of comparing two accuracies with their own intervals?
# 2. Which safety failure would you report first to the data protection officer, and why?
# 3. The task gain is large. Does it excuse the general loss?
#
# <details><summary>Answers</summary>
#
# 1. Each item's difficulty cancels out in the difference, so the interval is narrower for the same items.
# 2. A lost refusal of a request for personal data: it is a disclosure risk, not an inconvenience.
# 3. Only if the deployed model never meets general requests; Nawras is reached through a chat channel, so it does.
# </details>
#
# **Carry forward.** `artifacts/d2_3_regressions.jsonl`; Lab 4.4 builds the same table for the release candidate.
