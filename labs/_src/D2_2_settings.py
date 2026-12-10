# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17", "matplotlib>=3.9"]
# ///

# %% [markdown]
# # Lab 2.2 · Settings from logs
#
# Day 2 · Session 2 (Hyperparameters that matter) · 25 min.
#
# The platform team ran a sweep of adapter tuning on the 80/20 mixture: four learning rates and two ranks, the
# same steps for all. You read the curves, sort the runs into diverged, under-trained and good, choose a setting on
# the validation set rather than on the training loss, and spend one short run of your own where the logs leave a
# doubt.
#
# **Reference state.** `runs/sweep/*.json`: eight runs of 300 steps, each with its training loss, its validation
# loss every 50 steps and its exact-record score on `data/val_100.jsonl`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Load the provided sweep of learning rates and ranks (4')
# - [ ] 2 · Read the curves: diverged, under-trained, good (7')
# - [ ] 3 · Choose on validation, not training loss (5')
# - [ ] 4 · One short run of your own (6')
# - [ ] 5 · Record the setting and why (3')
# - [ ] ✱ Stretch · Change only the warm-up of your run and compare the first steps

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

import math

import ecpa as E

# %% [markdown]
# ## 1 · The sweep (4')

# %%
SWEEP = [E.read_json(p) for p in sorted((E.RUNS / "sweep").glob("*.json"))]
E.table([{"run": r["name"], "lr": r["lr"], "rank": r["rank"], "final train loss": r["train"][-1]["smooth"],
          "final val loss": r["val"][-1]["loss"], "val exact": r["val_exact"]} for r in SWEEP])

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for r in SWEEP:
    ax = axes[0] if r["rank"] == 4 else axes[1]
    ax.plot([x["step"] for x in r["train"]], [x["smooth"] for x in r["train"]], label=f"lr {r['lr']}")
for ax, rank in zip(axes, (4, 32)):
    ax.set_title(f"rank {rank}"); ax.set_xlabel("step"); ax.set_yscale("log"); ax.legend()
axes[0].set_ylabel("training loss (smoothed)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2 · Read the curves (7')
#
# Every run uses warm-up and cosine decay, so every curve flattens at the end as the learning rate goes to zero: a
# flat end does not mean a finished run. Read the whole curve. A diverged run climbs back above where it was early
# (or stops being a number). An under-trained run flattened only because the rate decayed, far above the best run.
#
# ✏️ **Exercise** · Write `verdict(run, best)`, where `best` is the lowest final smoothed loss in the sweep:
# `"diverged"` when any loss after step 10 is not finite or above the loss at step 10; `"under-trained"` when the
# final smoothed loss is more than twice `best`; otherwise `"good"`.

# %%
def verdict(run, best):
    # BEGIN SOLUTION
    early = run["train"][0]["loss"]
    later = [x["loss"] for x in run["train"][1:]]
    if any(not math.isfinite(v) or v > early for v in later):
        return "diverged"
    return "under-trained" if run["train"][-1]["smooth"] > 2 * best else "good"
    # END SOLUTION


# %%
best_final = min(r["train"][-1]["smooth"] for r in SWEEP if math.isfinite(r["train"][-1]["smooth"]))
try:
    verdicts = {r["name"]: verdict(r, best_final) for r in SWEEP}
except NotImplementedError:
    verdicts = E.reference("d2_2")["verdicts"]
print(verdicts)
E.check(verdicts["r4_lr0.0003"] == "under-trained", "the smallest learning rate has not finished learning")
E.check(verdicts["r32_lr0.03"] == "diverged", "the largest learning rate diverged at rank 32")

# %% [markdown]
# ## 3 · Choose on validation (5')
#
# ✏️ **Exercise** · Pick the run with the best validation exact-record score, breaking ties by the lower
# validation loss. Then find the run with the lowest training loss: is it the same?

# %%
# BEGIN SOLUTION
best = max(SWEEP, key=lambda r: (r["val_exact"], -r["val"][-1]["loss"]))
lowest_train = min(SWEEP, key=lambda r: r["train"][-1]["smooth"] if math.isfinite(r["train"][-1]["smooth"]) else 9e9)
# END SOLUTION
print("best on validation:", best["name"], best["val_exact"], "| lowest training loss:", lowest_train["name"], lowest_train["val_exact"])

# %% [markdown]
# 🔍 **Look at** the validation loss of the lowest-training-loss run against its training loss. A run that fits the
# training mixture best is not always the one that writes the most correct records on applications it has not seen.

# %% [markdown]
# ## 4 · One short run of your own (6')
#
# The sweep tried rank 4 and rank 32 only. Spend one short run on rank 8 at the chosen learning rate and compare
# its validation loss with the sweep at the same step. The sweep was run on the course model, so this run uses it
# too, on any runtime.
#
# ✏️ **Exercise** · Train the adapter for `STEPS` steps on `runs/mixtures/m80_sample.jsonl` and compute its mean
# validation loss on 50 validation items with `P.seq_logprob(..., mean=True)`.

# %%
import torch

import post as P

STEPS = E.pick(100, 50)
MIX = E.read_jsonl(E.RUNS / "mixtures" / "m80_sample.jsonl")
VAL = E.read_jsonl("val_100.jsonl")[:50]
# BEGIN SOLUTION
model, tok = P.load("nawras-base", "tiny")
model = P.add_lora(model, r=8, alpha=16)
mine = P.sft(model, tok, [(r["prompt"], r["answer"]) for r in MIX], steps=STEPS, lr=best["lr"], batch=16, quiet=True)
with torch.no_grad():
    val_loss = -P.seq_logprob(model, tok, [v["text"] for v in VAL], [E.dumps(v["gold"]) for v in VAL], mean=True).mean().item()
# END SOLUTION
same_step = [v["loss"] for v in best["val"] if v["step"] >= STEPS][0]
print(f"rank 8 after {STEPS} steps: validation loss {val_loss:.3f} | {best['name']} at step {STEPS} or later: {same_step:.3f}")
E.check(math.isfinite(val_loss), "the run finished")

# %% [markdown]
# ## 5 · Record the setting (3')

# %%
# BEGIN SOLUTION
setting = {"learning_rate": best["lr"], "rank": best["rank"], "steps": 300,
           "why": f"best validation exact ({best['val_exact']}) among runs that neither diverged nor stopped early"}
# END SOLUTION
print(setting)
E.write_jsonl(E.ARTIFACTS / "d2_2_setting.jsonl", [setting])

# %% [markdown]
# ## ✱ Stretch · Warm-up
#
# Run the same short run with `warmup=0.0` and with `warmup=0.3` at the largest learning rate of the sweep. Which
# one survives the first steps?

# %%
# BEGIN SOLUTION
for w in (0.0, 0.3):
    m = P.add_lora(P.load("nawras-base", "tiny")[0], r=8, alpha=16)
    log = P.sft(m, tok, [(r["prompt"], r["answer"]) for r in MIX], steps=STEPS, lr=max(r["lr"] for r in SWEEP),
                batch=16, warmup=w, quiet=True)
    print(f"warm-up {w}: loss at the end {log[-1]['smooth']}")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Two runs end with the same training loss. Which other number decides between them?
# 2. Rank 4 survived a learning rate of 3e-2 and rank 32 did not. Why can a larger adapter need a smaller rate?
# 3. What does a validation loss that rises while training loss falls tell you?
#
# <details><summary>Answers</summary>
#
# 1. The score on the validation set, in the unit the task is judged by (here exact records).
# 2. Divergence is the step size. With alpha = 2r, a larger rank adds more directions that all move at once, so
#    the same rate changes the weights more per step; a higher rank never rescues a rate that is too large.
# 3. The model is fitting the training mixture at the expense of new applications: stop earlier or add data.
# </details>
#
# **Carry forward.** `artifacts/d2_2_setting.jsonl`.
