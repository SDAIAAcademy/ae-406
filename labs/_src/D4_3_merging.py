# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 4.3 · Merge
#
# Day 4 · Session 3 (Merging task adapters) · 25 min.
#
# The authority has two adapters on the same small base: one writes the decision record, the other writes the
# agent's tool plan. Serving one merged model is simpler than routing between two. You turn each adapter into a task
# vector (the change it makes to each weight), merge the two by adding, by averaging and by TIES, and measure what
# each merged model keeps of both tasks.
#
# **Reference state.** `models/tiny-sft` and the two provided adapters on it: `runs/adapters/record` (tuned on the
# records decided under the current rules) and `runs/adapters/plan` (tuned on the 165 kept traces of Lab 4.2, with
# as many permit records replayed). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Load the two task adapters (3')
# - [ ] 2 · Score each adapter on both tasks (5')
# - [ ] 3 · Merge by adding and by averaging the task vectors (5')
# - [ ] 4 · Merge with TIES: trim, elect, merge (7')
# - [ ] 5 · One table against the separate adapters (5')
# - [ ] ✱ Stretch · Weight one task vector more than the other and trace the trade-off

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

import torch

import permits as E
import post as P
import prepare_data as D

PLAN = "[plan] "
EVAL = E.read_jsonl("eval_200.jsonl")[:: E.pick(1, 4)]  # every fourth item in quick mode, all three languages

# %% [markdown]
# ## 1 · Two adapters, two task vectors (3')
#
# `P.lora_deltas(adapter)` returns, for each adapted weight, `scale × B @ A`: the task vector of that adapter.

# %%
rec_model = P.load_adapter(P.load("tiny-sft", "tiny")[0], "adapters/record")
plan_model = P.load_adapter(P.load("tiny-sft", "tiny")[0], "adapters/plan")
_, tok = P.load("tiny-sft", "tiny")
tv_rec, tv_plan = P.lora_deltas(rec_model), P.lora_deltas(plan_model)
print(len(tv_rec), "adapted weights; one of them:", next(iter(tv_rec)), tuple(next(iter(tv_rec.values())).shape))

# %% [markdown]
# ## 2 · Each adapter on both tasks (5')

# %%
def score_both(model):
    rec = P.eval_task(model, tok, EVAL)["exact"]
    plans = P.generate(model, tok, [PLAN + it["text"] for it in EVAL], max_new=80)
    ok = sum(not (r := D.execute_plan(p))["errors"] and r["record"] == it["gold"] for p, it in zip(plans, EVAL))
    return {"record exact": round(rec, 3), "plan success": round(ok / len(EVAL), 3)}


scores = {"record adapter": score_both(rec_model), "plan adapter": score_both(plan_model)}
print(scores)

# %% [markdown]
# ## 3 · Merge by adding and by averaging (5')
#
# ✏️ **Exercise** · Write `average(vectors)`: for every weight, the mean of the task vectors. Then add the result to
# a fresh base with `P.apply_deltas` and score it.

# %%
def average(vectors):
    # BEGIN SOLUTION
    return {k: sum(v[k] for v in vectors) / len(vectors) for k in vectors[0]}
    # END SOLUTION


# %%
try:
    merged_avg = P.apply_deltas(P.load("tiny-sft", "tiny")[0], average([tv_rec, tv_plan]))
    scores["average"] = score_both(merged_avg)
except NotImplementedError:
    scores["average"] = E.reference("d4_3")["average"]
print("average:", scores["average"])

# %% [markdown]
# Task arithmetic (Ilharco et al., 2022) adds the vectors instead, each at full strength:

# %%
added = {k: tv_rec[k] + tv_plan[k] for k in tv_rec}
scores["sum"] = score_both(P.apply_deltas(P.load("tiny-sft", "tiny")[0], added))
print("sum:", scores["sum"])

# %% [markdown]
# ## 4 · TIES (7')
#
# TIES-merging (Yadav et al., 2023) reduces interference in three steps, per weight tensor:
#
# 1. **Trim**: keep the `density` share of each task vector's entries with the largest magnitude, zero the rest.
# 2. **Elect**: for each entry, the sign of the sum of the trimmed vectors.
# 3. **Merge**: the mean of the trimmed entries that agree with the elected sign; then scale by `lam`.
#
# ✏️ **Exercise** · Write `ties(vectors, density=0.2, lam=1.0)`.

# %%
def ties(vectors, density=0.2, lam=1.0):
    out = {}
    for k in vectors[0]:
        stack = torch.stack([v[k] for v in vectors])
        # BEGIN SOLUTION
        flat = stack.abs().flatten(1)
        kth = max(1, int(flat.shape[1] * (1 - density)))
        thresh = flat.kthvalue(kth, dim=1).values.view(-1, *([1] * (stack.dim() - 1)))
        trimmed = torch.where(stack.abs() >= thresh, stack, torch.zeros_like(stack))
        sign = torch.sign(trimmed.sum(0))
        agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
        merged = (trimmed * agree).sum(0) / agree.sum(0).clamp(min=1)
        out[k] = lam * merged
        # END SOLUTION
    return out


# %%
try:
    merged_ties = P.apply_deltas(P.load("tiny-sft", "tiny")[0], ties([tv_rec, tv_plan], density=0.2, lam=1.0))
    scores["TIES"] = score_both(merged_ties)
except NotImplementedError:
    scores["TIES"] = E.reference("d4_3")["ties"]
print(scores["TIES"])

# %% [markdown]
# ## 5 · One table (5')

# %%
E.table([{"model": k, **v} for k, v in scores.items()])
E.write_jsonl(E.ARTIFACTS / "d4_3_merges.jsonl", [{"model": k, **v} for k, v in scores.items()])
best_single = {"record exact": scores["record adapter"]["record exact"], "plan success": scores["plan adapter"]["plan success"]}
E.check(scores["sum"]["plan success"] > scores["average"]["plan success"], "adding keeps plans that averaging loses")

# %% [markdown]
# 🔍 **Look at** how much of each separate adapter's score each merge keeps. Averaging halves each task vector: the
# record task, which the checkpoint mostly had already, survives half a change; the plan task, a new output format,
# needs the whole change and disappears. Adding keeps most of both. TIES at density 0.2 keeps a fifth of each
# vector's entries: on this small model, where each adapter is dense, the plan task does not survive the trim. A
# method that wins in a paper still has to be measured on your tasks.

# %% [markdown]
# ## ✱ Stretch · Weights
#
# Merge with `2 × (w × tv_rec + (1 - w) × tv_plan)` for `w` in 0.25, 0.5, 0.75 (task arithmetic with weights; at 0.5
# it is the sum of step 3) and trace both scores.

# %%
# BEGIN SOLUTION
for w in (0.25, 0.5, 0.75):
    mixed = {k: 2 * (w * tv_rec[k] + (1 - w) * tv_plan[k]) for k in tv_rec}
    print(w, score_both(P.apply_deltas(P.load("tiny-sft", "tiny")[0], mixed)))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why can two adapters trained on the same base be merged at all?
# 2. What does TIES's sign election prevent?
# 3. When would you serve two adapters instead of one merged model?
#
# <details><summary>Answers</summary>
#
# 1. Each is a change to the same weights from the same starting point, so the changes can be added.
# 2. Two tasks cancelling each other on an entry where they pull in opposite directions.
# 3. When the merge loses more on either task than the office's target allows; serving several adapters on one base is AE-310's topic.
# </details>
#
# **Carry forward.** `artifacts/d4_3_merges.jsonl`.
