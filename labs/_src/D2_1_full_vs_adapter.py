# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17", "matplotlib>=3.9"]
# ///

# %% [markdown]
# # Lab 2.1 · Full or adapter
#
# Day 2 · Session 1 (Full tuning against adapters) · 25 min.
#
# You give the same step budget to two runs from the same base: one updates every weight, the other trains a
# low-rank adapter on all seven projections and leaves the base frozen. Then you compare what each cost (trainable
# parameters, memory held by the training) with what each bought (loss and exact records on the evaluation set).
#
# **Tiers.** On a free Colab GPU, `P.load` gives a 0.5-billion-parameter open-weight instruction model
# (`AE406_BASE`, downloaded into the runtime). On a laptop processor it gives `nawras-base`, the course's
# 0.4-million-parameter stand-in with the same layout: the numbers differ, the comparison is the same.
#
# **Reference state.** The base model and `runs/mixtures/m80_sample.jsonl`, the 80/20 mixture of Lab 1.2. Nothing
# from another lab.
#
# The exercises here are the runs themselves, so they have no safety net: steps 4 and 5 compare the models you
# train in steps 2 and 3.
#
# **Tasks**
# - [ ] 1 · Load the base model and the training pairs (3')
# - [ ] 2 · Full tuning for the step budget, memory measured (7')
# - [ ] 3 · Adapter tuning for the same budget (6')
# - [ ] 4 · Score both on the evaluation set (6')
# - [ ] 5 · One table: loss, parameters, memory, score (3')
# - [ ] ✱ Stretch · Raise the adapter rank and see whether the gap to full tuning closes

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
# ## 1 · Base and data (3')

# %%
MIX = E.read_jsonl(E.RUNS / "mixtures" / "m80_sample.jsonl")
PAIRS = [(r["prompt"], r["answer"]) for r in MIX]
EVAL = E.read_jsonl("eval_200.jsonl")[: E.pick(200, 60)]
HUB = P.tier() == "hub"
# The course model takes large rates; a 0.5-billion instruction model is fully tuned at about 2e-5 and an adapter
# at about 2e-4, with fewer steps and a smaller batch so a free notebook GPU finishes within the lab.
STEPS = E.pick(120, 60) if HUB else E.pick(500, 300)
BATCH = 8 if HUB else 16
LR_FULL, LR_ADAPTER = (2e-5, 2e-4) if HUB else (1e-3, 2e-3)
print("tier:", P.tier(), "|", len(PAIRS), "training pairs |", STEPS, "steps | batch", BATCH, "|", len(EVAL), "evaluation items")

# %% [markdown]
# ## 2 · Full tuning (7')
#
# ✏️ **Exercise** · Load a fresh base, count its trainable parameters, tune it for `STEPS` steps with
# `P.sft(model, tok, PAIRS, steps=STEPS, lr=LR_FULL, batch=BATCH)`, then measure what the training held with
# `P.memory_bytes(model, model._last_optimizer)`.

# %%
# BEGIN SOLUTION
full, tok = P.load("nawras-base")
full_trainable = P.n_params(full, trainable_only=True)
full_log = P.sft(full, tok, PAIRS, steps=STEPS, lr=LR_FULL, batch=BATCH, quiet=True)
full_mem = P.memory_bytes(full, full._last_optimizer)
# END SOLUTION
print("trainable:", full_trainable, "| final loss:", full_log[-1]["smooth"], "| bytes held:", full_mem)

# %% [markdown]
# ## 3 · Adapter tuning, same budget (6')
#
# `P.add_lora(model, r, alpha)` wraps the base with PEFT: rank-`r` matrices on every projection, the base frozen.
# Adapters usually take a larger learning rate than full tuning.
#
# ✏️ **Exercise** · Same steps and data, rank 16, alpha 32, learning rate `LR_ADAPTER`.

# %%
# BEGIN SOLUTION
base, tok = P.load("nawras-base")
lora = P.add_lora(base, r=16, alpha=32)
lora_trainable = P.n_params(lora, trainable_only=True)
lora_log = P.sft(lora, tok, PAIRS, steps=STEPS, lr=LR_ADAPTER, batch=BATCH, quiet=True)
lora_mem = P.memory_bytes(lora, lora._last_optimizer)
# END SOLUTION
print("trainable:", lora_trainable, "| final loss:", lora_log[-1]["smooth"], "| bytes held:", lora_mem)
E.check(lora_trainable < full_trainable, "the adapter trains fewer parameters")
E.check(lora_mem["optimizer"] < full_mem["optimizer"], "and holds less optimiser state")

# %% [markdown]
# ## 4 · Score both (6')
#
# ✏️ **Exercise** · Score both models on `EVAL` with `P.eval_task`, and the base model too, for reference.

# %%
# BEGIN SOLUTION
s_full = P.eval_task(full, tok, EVAL)
s_lora = P.eval_task(lora, tok, EVAL)
s_base = P.eval_task(P.load("nawras-base")[0], tok, EVAL)
# END SOLUTION
for name, s in (("base", s_base), ("full", s_full), ("adapter", s_lora)):
    print(f"{name:8s} exact {s['exact']:.3f}  valid {s['valid']:.3f}")
print("full tuning, first answer:", s_full["outputs"][0])
E.check(s_full["exact"] > s_base["exact"] and s_lora["exact"] > s_base["exact"], "both runs beat the untuned base")

# %% [markdown]
# ## 5 · One table (3')

# %%
import matplotlib.pyplot as plt

if "s_lora" not in globals():
    raise SystemExit("Steps 2 to 4 train and score the two runs this table compares: finish them first.")
E.table([
    {"run": "full", "trainable": full_trainable, "share": round(full_trainable / P.n_params(full), 3),
     "optimizer bytes": full_mem["optimizer"], "final loss": full_log[-1]["smooth"], "exact": round(s_full["exact"], 3)},
    {"run": "adapter r16", "trainable": lora_trainable, "share": round(lora_trainable / P.n_params(lora), 3),
     "optimizer bytes": lora_mem["optimizer"], "final loss": lora_log[-1]["smooth"], "exact": round(s_lora["exact"], 3)},
])
plt.figure(figsize=(7, 3))
plt.plot([r["step"] for r in full_log], [r["smooth"] for r in full_log], label="full")
plt.plot([r["step"] for r in lora_log], [r["smooth"] for r in lora_log], label="adapter r16")
plt.xlabel("step"); plt.ylabel("training loss"); plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# 🔍 **Look at** the share column. On the course's small model the adapter is a large share of all parameters,
# because the model is tiny; on the 0.5-billion model the same rank trains under 2%. The comparison that carries
# over is the shape: full tuning moves faster per step and costs more memory per parameter it trains.

# %% [markdown]
# ## ✱ Stretch · A larger rank
#
# Run the adapter again with rank 64 (alpha 128). Does the gap to full tuning close, and at what cost?

# %%
# BEGIN SOLUTION
big = P.add_lora(P.load("nawras-base")[0], r=64, alpha=128)
big_log = P.sft(big, tok, PAIRS, steps=STEPS, lr=LR_ADAPTER, batch=BATCH, quiet=True)
print("rank 64: trainable", P.n_params(big, trainable_only=True), "| exact", round(P.eval_task(big, tok, EVAL)["exact"], 3))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. The adapter's optimiser state is smaller. Why are the frozen weights still in memory?
# 2. Full tuning reached a lower loss. What would make you choose the adapter anyway?
# 3. Why compare at the same step budget rather than the same wall-clock time?
#
# <details><summary>Answers</summary>
#
# 1. The forward and backward passes run through them; only their gradients and optimiser state are spared.
# 2. Memory or GPU budget, several tasks on one base, a smaller file to ship, less forgetting: and a task score close enough.
# 3. It isolates the method; wall-clock time also measures the hardware and the batch. Report both.
# </details>
#
# **Carry forward.** Nothing: Lab 2.2 starts from provided logs.
