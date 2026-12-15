# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0"]
# ///

# %% [markdown]
# # Lab 2.2 · How much data?
#
# Day 2 · Session 2 (How much data: learning curves for tuning) · 25 min.
#
# The office can pay officers to label more permit records. Before it does, you measure how the score grows with the
# records you already have. The provided runs tune the same adapter recipe on nested subsets of the labelled records
# and score each on the validation set. You fit the curve, predict how many records the target needs and what they
# cost, and read the curve by language to decide which records to buy.
#
# **Reference state.** The provided runs in `runs/curves/` (one JSON file per subset). Nothing trains in this lab.
#
# **Tasks**
# - [ ] 1 · Load the runs: records, steps and scores (3')
# - [ ] 2 · The curve, overall and by language (5')
# - [ ] 3 · Fit the score against log10 of the records (6')
# - [ ] 4 · Predict the records for the target, and their cost in SAR (6')
# - [ ] 5 · Which records to buy: the slice that still rises, and a different mix at the same size (5')
# - [ ] ✱ Stretch · Fit again without the largest subset and compare the prediction

# %%
import os, sys, subprocess
from pathlib import Path

if "google.colab" in sys.modules:
    if not Path("/content/ae-406").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/SDAIAAcademy/ae-406.git", "/content/ae-406"], check=True)
    os.chdir("/content/ae-406/labs")
else:
    while not Path("permits.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import numpy as np

import permits as E

# %% [markdown]
# ## 1 · The runs (3')
#
# Every run fully tuned the continued pre-training checkpoint of Lab 2.1 with the same learning rate and batch, for
# three passes over its data (at least 200 steps). Only the number of labelled records changed, plus a quarter as
# many general instructions. Each subset contains the smaller ones. The stale turtle-beach labels from Day 1 were
# removed first.

# %%
RUNS = {p.stem: E.read_json(p) for p in sorted((E.RUNS / "curves").glob("n*.json"))}
CURVE = [r for k, r in RUNS.items() if "_" not in k]
MIX = RUNS.get("n0300_gulf40")
E.table([{"run": k, "records": r["records"], "Gulf records": r["by_lang_records"].get("gulf", 0), "steps": r["steps"],
          "val exact": r["val_exact"]} for k, r in RUNS.items()])

# %% [markdown]
# ## 2 · The curve (5')
#
# ✏️ **Exercise** · Build one row per run of `CURVE`: records, log10 of the records, validation exact, and exact by
# language.

# %%
def curve_rows():
    # BEGIN SOLUTION
    return [{"records": r["records"], "log10": round(float(np.log10(r["records"])), 3), "exact": r["val_exact"],
             **r["val_by_lang"]} for r in CURVE]
    # END SOLUTION


# %%
try:
    rows = curve_rows()
except NotImplementedError:
    rows = E.reference("d2_2")["rows"]
E.table(rows)
E.check(rows[-1]["exact"] > rows[0]["exact"], "more records, a higher score")

# %% [markdown]
# ## 3 · The fit (6')
#
# A straight line in log10 of the records is the usual first model of a learning curve: the slope is what ten times
# the data buys.
#
# ✏️ **Exercise** · Fit `exact = a + b * log10(records)` with `np.polyfit` on the rows that are still rising (drop a
# first point at zero, if any). Return `a` and `b`.

# %%
def fit(rows):
    # BEGIN SOLUTION
    use = [r for r in rows if r["exact"] > 0]
    b, a = np.polyfit([np.log10(r["records"]) for r in use], [r["exact"] for r in use], 1)
    return float(a), float(b)
    # END SOLUTION


# %%
try:
    a, b = fit(rows)
except NotImplementedError:
    a, b = E.reference("d2_2")["fit"]
print(f"exact = {a:.3f} + {b:.3f} * log10(records): ten times the data adds {b:.3f}")

# %% [markdown]
# ## 4 · Predict, and price it (6')
#
# The office's target is 0.90 exact. An officer checks a record in about 3 minutes, at 120 SAR an hour: 6 SAR a record.
#
# ✏️ **Exercise** · From the fit, compute the records the target needs, the records still to label, and their cost.
# Mark the prediction as a guess when it is more than twice the largest measured subset.

# %%
TARGET, SAR_PER_RECORD = E.ASSUMED["quality_target"], 6.0
largest = max(r["records"] for r in rows)


def predict(a, b):
    # BEGIN SOLUTION
    need = 10 ** ((TARGET - a) / b) if b > 0 else float("inf")
    more = max(0.0, need - largest)
    return {"records_needed": round(need), "to_label": round(more), "cost_sar": round(more * SAR_PER_RECORD),
            "guess": need > 2 * largest}
    # END SOLUTION


# %%
try:
    plan = predict(a, b)
except NotImplementedError:
    plan = E.reference("d2_2")["plan"]
print(plan)

# %% [markdown]
# ## 5 · Which records to buy (5')
#
# Read the curve by language, and the provided run with the same number of records as the second subset but with Gulf
# dialect raised to 40%. Then decide which records to buy.

# %%
same = next(r for r in CURVE if r["records"] == MIX["records"]) if MIX else None
if MIX:
    E.table([{"run": "natural mix", "records": same["records"], "Gulf share": round(same["by_lang_records"].get("gulf", 0) / same["records"], 2),
              "val exact": same["val_exact"], **same["val_by_lang"]},
             {"run": "Gulf raised", "records": MIX["records"], "Gulf share": round(MIX["by_lang_records"]["gulf"] / MIX["records"], 2),
              "val exact": MIX["val_exact"], **MIX["val_by_lang"]}])
    print("paired, Gulf raised minus natural, 100 items:", E.paired_bootstrap(same["per_item"], MIX["per_item"]))
# The slice still rising between the two largest subsets is where new labels pay; if none rises, more of the same
# records will not reach the target.
gain = {L: round(CURVE[-1]["val_by_lang"][L] - CURVE[-2]["val_by_lang"][L], 3) for L in ("en", "msa", "gulf")}
best = max(gain, key=gain.get)
decision = {"fit": [round(a, 3), round(b, 3)], **plan, "gain_by_language_last_step": gain,
            "buy": f"{best} records first" if gain[best] > 0.05 else "no slice still rises: change the recipe or the model first"}
print(decision)
E.write_jsonl(E.ARTIFACTS / "d2_2_curve.jsonl", [decision])

# %% [markdown]
# ## ✱ Stretch · Leave the largest point out
#
# Fit again without the largest subset and predict again. How far does the prediction move? What does that say about
# the prediction you would give the head of permit operations?

# %%
# BEGIN SOLUTION
a2, b2 = fit(rows[:-1])
print("without the largest subset:", predict(a2, b2), "| with it:", plan)
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why must each subset contain the smaller ones?
# 2. Why is the score fitted against the logarithm of the records?
# 3. The overall curve still rises, but English is flat. What do you buy next?
#
# <details><summary>Answers</summary>
#
# 1. Otherwise part of the difference between two points is which records happened to be drawn, not how many.
# 2. Each tenfold increase tends to add about the same amount, so the points lie close to a straight line in log10;
#    in the raw number of records, they lie on a curve that flattens.
# 3. Records from the slices still rising, usually the weakest one; more English records buy almost nothing.
# </details>
#
# **Carry forward.** `artifacts/d2_2_curve.jsonl`, the data plan for the capstone.
