# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 4.2 · Trace tuning
#
# Day 4 · Session 2 (Training on agent traces) · 25 min.
#
# Before the drafting model, the authority piloted a permit agent that decides by calling four tools: `find_zone`, `fee`,
# `rules` and `submit`. Its 300 traces record the plan it ran and whether an officer accepted or overturned the
# decision. You keep the traces whose outcome was accepted and whose every call was valid (rejection sampling),
# tune the small model to write such plans, and score its plans by running them with the real tools.
#
# **Reference state.** `data/traces_300.jsonl`, `models/tiny-sft` (the supervised checkpoint, which already
# writes permit records), and the provided runs on all 300 traces and on the kept ones in `runs/traces/`. Nothing
# from another lab. The tuning in step 3 takes a few minutes on a processor.
#
# Step 3's exercise is the training run itself, so it has no safety net: step 4 scores the model you tune.
#
# **Tasks**
# - [ ] 1 · Read the 300 traces and their outcomes (3')
# - [ ] 2 · Filter by outcome and tool-call validity (6')
# - [ ] 3 · Tune on the successful traces (7')
# - [ ] 4 · Run the plans with the tools and score them (6')
# - [ ] 5 · Compare with the provided run on all traces (3')
# - [ ] ✱ Stretch · Describe how the overturned traces could become rejected answers for preference tuning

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

from collections import Counter

import permits as E
import post as P
import prepare_data as D

TRACES = E.read_jsonl("traces_300.jsonl")
PLAN = "[plan] "  # the instruction prefix that asks for a plan instead of a record

# %% [markdown]
# ## 1 · Read the traces (3')

# %%
print(Counter((t["outcome"], "tool errors" if t["tool_errors"] else "clean") for t in TRACES))
for t in TRACES[:3]:
    print(t["request"][:80], "\n  ", t["plan"], "|", t["outcome"], t["tool_errors"])

# %% [markdown]
# ## 2 · Filter (6')
#
# An accepted trace with an invalid call (a misspelt tool that errored before the agent retried, or a decision
# submitted without asking the rules tool) reached the right answer by a path you do not want to teach.
#
# ✏️ **Exercise** · Keep the traces that were accepted and have no tool errors. Count what each condition removes.

# %%
# BEGIN SOLUTION
accepted = [t for t in TRACES if t["outcome"] == "accepted"]
kept = [t for t in accepted if not t["tool_errors"]]
# END SOLUTION
print(len(TRACES), "traces |", len(TRACES) - len(accepted), "overturned |", len(accepted) - len(kept), "accepted with tool errors |", len(kept), "kept")
E.check(len(kept) == 165, "165 traces are both accepted and clean")

# %% [markdown]
# ## 3 · Tune on the kept traces (7')
#
# ✏️ **Exercise** · Train an adapter (rank 16, alpha 32) on `tiny-sft` to map `PLAN + request` to the plan, for
# `STEPS` steps at learning rate 3e-3.

# %%
STEPS = E.pick(800, 600)
# BEGIN SOLUTION
model, tok = P.load("tiny-sft", "tiny")
model = P.add_lora(model, r=16, alpha=32)
log = P.sft(model, tok, [(PLAN + t["request"], t["plan"]) for t in kept], steps=STEPS, lr=3e-3, batch=16, quiet=True)
# END SOLUTION
print("final loss", log[-1]["smooth"])

# %% [markdown]
# ## 4 · Run the plans (6')
#
# A plan is scored by running it: `D.execute_plan(plan)` calls the authority's tools and returns the record it
# submits and any tool errors. A plan succeeds when it has no tool error and its record equals the gold record.
#
# ✏️ **Exercise** · Write `score_plans(plans, items)`: the share of valid plans (no tool error) and of successful ones.

# %%
def score_plans(plans, items):
    # BEGIN SOLUTION
    valid = success = 0
    for plan, it in zip(plans, items):
        res = D.execute_plan(plan)
        ok = not res["errors"]
        valid += ok
        success += ok and res["record"] == it["gold"]
    return {"valid": round(valid / len(items), 3), "success": round(success / len(items), 3)}
    # END SOLUTION


EVAL = E.read_jsonl("eval_200.jsonl")[:: E.pick(1, 4)]  # every fourth item in quick mode, all three languages
E.need(globals(), "model", "Finish step 3 (tune on the kept traces)")
plans = P.generate(model, tok, [PLAN + it["text"] for it in EVAL], max_new=80)
try:
    filtered = score_plans(plans, EVAL)
except NotImplementedError:
    filtered = E.reference("d4_2")["filtered"]
print(plans[0], "\n", filtered)

# %% [markdown]
# ## 5 · Against the run on all 300 traces (3')

# %%
ALL = E.read_json(E.RUNS / "traces" / "all.json")
FILT = E.read_json(E.RUNS / "traces" / "filtered.json")
E.table([{"tuned on": "all 300 traces (provided)", "steps": ALL["steps"], **ALL["scores"]},
         {"tuned on": "165 kept traces (provided)", "steps": FILT["steps"], **FILT["scores"]},
         {"tuned on": "165 kept traces (yours)", "steps": STEPS, **globals().get("filtered", {})}])
d = E.paired_bootstrap([x["success"] for x in ALL["items"]], [x["success"] for x in FILT["items"]])
print("provided runs, kept minus all, success paired on", d["n"], "items:", d)
E.check(FILT["scores"]["success"] > ALL["scores"]["success"], "filtering the traces raises success")

# %% [markdown]
# 🔍 **Look at** the success column and the paired interval, then at the plans. Runs of this recipe on a processor
# differ by up to about 0.1, so one pair of runs is weak evidence: the course's second pair gave 0.495 (all traces) and
# 0.65 (kept), plan by plan in `runs/traces/second_pair_plans.json`, and an earlier pair only 0.545 and 0.575. The
# plans are stronger evidence. The provided run on all traces learnt the misspelt `fees` call (21 of 200 plans) and the
# missing rules call (11) from traces that were accepted anyway; the run on the kept traces wrote 0 and 1. Count
# `fees(` and the plans without `rules(` in your own `plans`, and in `ALL["items"]`.

# %% [markdown]
# ## ✱ Stretch · Overturned traces as rejected answers
#
# For an overturned trace whose request also has an accepted trace of the same kind, the pair (accepted plan,
# overturned plan) is a preference pair. Count how many overturned traces you could pair this way.

# %%
# BEGIN SOLUTION
overturned = [t for t in TRACES if t["outcome"] == "overturned"]
print(len(overturned), "overturned traces; each needs a chosen plan for the same request, which the tools can produce by",
      "running the rules on the request's facts")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why filter on tool validity when the outcome was accepted?
# 2. Rejection sampling keeps 165 of 300 traces. What is the risk if it kept only 30?
# 3. How does scoring by execution differ from comparing the plan text with a gold plan?
#
# <details><summary>Answers</summary>
#
# 1. The model learns the path, not only the outcome; an invalid call that happened to work is a habit you do not want.
# 2. Too little data, and a biased sample: the easy requests the agent already solved.
# 3. Execution accepts any plan that reaches the right record; text comparison punishes a different, equally good plan.
# </details>
#
# **Carry forward.** Lab 4.3 merges a provided plan adapter with a record adapter.
