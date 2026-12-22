# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "matplotlib>=3.9"]
# ///

# %% [markdown]
# # Lab 2.4 · Read a sharded run
#
# Day 2 · Session 4 (Scaling out) · 25 min.
#
# The ML platform lead's team ran supervised tuning of the 1.5-billion-parameter candidate with full sharding over four
# GPUs, and it is slower than the arithmetic promised. You read the per-rank log of 300 steps, split each step into
# waiting for data, computing and communicating, find what holds the run back, and price a thousand training
# examples before and after the fix. The last step puts the cost of a training run into the decision memo.
#
# **Reference state.** `data/sharded_run_log.jsonl`: one row per step and rank. **The log is simulated** by the
# course's data generator from the shape of a real fully sharded run; the course has no multi-GPU machine. Nothing
# from another lab.
#
# **Tasks**
# - [ ] 1 · Load the four-rank log (4')
# - [ ] 2 · Break a step into data, compute and communication (6')
# - [ ] 3 · Find the bottleneck and the slow rank (5')
# - [ ] 4 · Throughput and cost per thousand examples (5')
# - [ ] 5 · Estimate the gain of the fix (2')
# - [ ] 6 · Add the training cost to the decision memo (3')
# - [ ] ✱ Stretch · Recompute the cost on eight GPUs if communication time grows by a third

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

import statistics
from collections import defaultdict

import permits as E

LOG = E.read_jsonl("sharded_run_log.jsonl")
PHASES = ["data_wait_s", "forward_s", "backward_s", "comm_s", "optimizer_s"]
print(len(LOG), "rows;", LOG[0])

# %% [markdown]
# ## 1 · One time per step (4')
#
# In synchronous data parallelism every rank waits for the slowest at each collective, so a step lasts as long as
# its slowest rank.
#
# ✏️ **Exercise** · Write `step_times(log)`: a dict from step to the step's duration, the largest sum of phases
# over the four ranks.

# %%
def step_times(log):
    # BEGIN SOLUTION
    out = defaultdict(float)
    for r in log:
        out[r["step"]] = max(out[r["step"]], sum(r[p] for p in PHASES))
    return dict(out)
    # END SOLUTION


# %%
try:
    times = step_times(LOG)
except NotImplementedError:
    times = {int(k): v for k, v in E.reference("d2_4")["times"].items()}
print("median step:", round(statistics.median(times.values()), 3), "s | slowest:", round(max(times.values()), 3), "s")
E.check(len(times) == 300, "one time per step")

# %%
import matplotlib.pyplot as plt

steps = sorted(times)
plt.figure(figsize=(9, 3))
plt.plot(steps, [times[s] for s in steps], lw=1)
plt.xlabel("step"); plt.ylabel("seconds"); plt.title("Step time, slowest rank")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2 · Where a step goes (6')
#
# ✏️ **Exercise** · Write `phase_shares(log)`: for each phase, its share of the total time summed over every row.

# %%
def phase_shares(log):
    # BEGIN SOLUTION
    tot = {p: sum(r[p] for r in log) for p in PHASES}
    s = sum(tot.values())
    return {p: round(v / s, 3) for p, v in tot.items()}
    # END SOLUTION


# %%
try:
    shares = phase_shares(LOG)
except NotImplementedError:
    shares = E.reference("d2_4")["shares"]
E.table([{"phase": p, "share": v} for p, v in shares.items()])
E.check(abs(sum(shares.values()) - 1) < 0.01, "the shares add up to one")

# %% [markdown]
# ## 3 · The bottleneck and the slow rank (5')
#
# Look at the spikes in the plot: what is their period? Compare the data wait of spike steps with the others, and
# the communication time of each rank.
#
# ✏️ **Exercise** · Find the period of the spikes and the rank whose communication is slowest.

# %%
# BEGIN SOLUTION
med = statistics.median(times.values())
spikes = [s for s in steps if times[s] > 2 * med]
period = statistics.mode([b - a for a, b in zip(spikes, spikes[1:])])
comm_by_rank = {k: round(statistics.mean(r["comm_s"] for r in LOG if r["rank"] == k), 3) for k in range(4)}
slow_rank = max(comm_by_rank, key=comm_by_rank.get)
# END SOLUTION
print(len(spikes), "spike steps, one every", period, "steps | communication by rank:", comm_by_rank, "| slowest:", slow_rank)
spike_wait = statistics.mean(r["data_wait_s"] for r in LOG if r["step"] in set(spikes))
print("data wait on a spike step:", round(spike_wait, 2), "s")
E.check(period == 8, "a stall every eighth step")

# %% [markdown]
# 🔍 A stall at a fixed period, in the data wait, on every rank: the loader runs out of ready batches. The usual
# causes are tokenising on the fly in the main process and too few loader workers. The slow rank's extra
# communication is smaller; check its network link after the loader.

# %% [markdown]
# ## 4 · Throughput and cost (5')
#
# Each step trains 16 examples (four per rank) of 4,096 tokens per rank. The price of one GPU hour is a course
# assumption, `E.ASSUMED["gpu_hour_sar"]`.
#
# ✏️ **Exercise** · Write `cost_per_1000(times, examples_per_step=16, gpus=4)`: SAR per thousand examples.

# %%
def cost_per_1000(times, examples_per_step=16, gpus=4):
    # BEGIN SOLUTION
    seconds = sum(times.values())
    examples = examples_per_step * len(times)
    return seconds / examples * 1000 / 3600 * gpus * E.ASSUMED["gpu_hour_sar"]
    # END SOLUTION


# %%
try:
    cost_now = cost_per_1000(times)
except NotImplementedError:
    cost_now = E.reference("d2_4")["cost_now"]
throughput = 16 * len(times) / sum(times.values())
print(f"{throughput:.2f} examples per second | {cost_now:.2f} SAR per thousand examples")

# %% [markdown]
# ## 5 · The gain of the fix (2')
#
# Pre-tokenise the data and give the loader workers: assume a spike step then waits as long as a normal step.

# %%
# BEGIN SOLUTION
normal_wait = statistics.median(r["data_wait_s"] for r in LOG if r["step"] not in set(spikes))
fixed_log = [dict(r, data_wait_s=normal_wait) if r["step"] in set(spikes) else r for r in LOG]
fixed_times = step_times(fixed_log)
cost_fixed = cost_per_1000(fixed_times)
# END SOLUTION
print(f"after the fix: {cost_fixed:.2f} SAR per thousand examples ({(1 - cost_fixed / cost_now) * 100:.0f}% less)")
E.check(cost_fixed < cost_now, "the fix lowers the cost")

# %% [markdown]
# ## 6 · The training cost in the decision memo (3')
#
# Lab 1.1 wrote the memo's first lines: the baseline, the gap, and the cost of serving. Now add the cost of
# training. The largest run of Lab 2.2 (900 records) trained 1,800 steps of 16 examples. Price a run of that length
# on this cluster after the fix.
#
# ✏️ **Exercise** · Fill `memo_training`: the examples one run trains on, the cost of one run in SAR, and the cost
# of three runs with different seeds, because one run is not a result.

# %%
# BEGIN SOLUTION
examples = 1_800 * 16
one_run = examples / 1000 * cost_fixed
memo_training = {
    "training_examples": examples,
    "one_run_sar": round(one_run, 2),
    "three_seeds_sar": round(3 * one_run, 2),
}
# END SOLUTION
for k, v in memo_training.items():
    print(f"{k}: {v}")
server_month = 24 * 30 * E.ASSUMED["cpu_server_hour_sar"]
print(f"for comparison: 900 labels at 6 SAR = {900 * 6:,} SAR | serving = {server_month:.0f} SAR a month")
E.check(memo_training["training_examples"] == 28_800, "1,800 steps of 16 examples")
E.check(abs(memo_training["one_run_sar"] - 28.8 * cost_fixed) < 0.1, "one run is priced per thousand examples")
E.write_jsonl(E.ARTIFACTS / "d2_4_memo.jsonl", [memo_training])

# %% [markdown]
# 🔍 The GPU hours are the smallest line of the memo: labels and serving cost far more. The figure is an estimate:
# this log's examples are longer than permit records, which makes it high, and failed runs are not in it, which
# makes it low.

# %% [markdown]
# ## ✱ Stretch · Eight GPUs
#
# Doubling the GPUs halves the examples each rank trains per step for the same global batch, but sharded
# communication does not shrink. Assume compute per rank halves and communication grows by a third.

# %%
# BEGIN SOLUTION
eight = [dict(r, forward_s=r["forward_s"] / 2, backward_s=r["backward_s"] / 2, optimizer_s=r["optimizer_s"] / 2,
              comm_s=r["comm_s"] * 4 / 3) for r in fixed_log]
print(f"eight GPUs: {cost_per_1000(step_times(eight), gpus=8):.2f} SAR per thousand examples")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why does one rank's slow loader slow all four?
# 2. Communication is about a fifth of a normal step. When does adding GPUs stop paying?
# 3. Which number would you put in the decision memo: step time, throughput or cost per thousand examples?
#
# <details><summary>Answers</summary>
#
# 1. Each step ends with a collective that waits for every rank.
# 2. When the compute saved per rank is smaller than the extra communication and the extra GPU hours.
# 3. Cost per thousand examples: it joins the training cost to the size of the data.
# </details>
#
# **Carry forward.** `artifacts/d2_4_memo.jsonl`: the training cost, beside the lines of Lab 1.1 in your decision memo.
