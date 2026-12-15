# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 3.2 · Short DPO
#
# Day 3 · Session 2 (Direct preference optimisation) · 25 min.
#
# The drafting model's supervised checkpoint still approves events, works and camping at the turtle nesting beach,
# which became protected in March 2026: most of its training records were decided before that. The officers' 100 edits say what
# they prefer. You write the DPO loss, train a short preference adapter on the checkpoint against a frozen copy of
# itself, and compare the two on a rubric, item by item.
#
# **Reference state.** `models/tiny-sft` (the supervised checkpoint) and `runs/preference_pairs.jsonl` (the 100
# pairs of Lab 3.1, supplied). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Load the checkpoint and freeze a reference copy (3')
# - [ ] 2 · Write the DPO loss (6')
# - [ ] 3 · Run a short preference tuning (6')
# - [ ] 4 · Rubric win rates against the checkpoint (7')
# - [ ] 5 · Read three changed answers (3')
# - [ ] ✱ Stretch · Run again with a larger beta and compare margins and win rates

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
import torch.nn.functional as F

import permits as E
import post as P

# %% [markdown]
# ## 1 · Policy and reference (3')
#
# The policy gets a fresh adapter; the reference is the same checkpoint, frozen. DPO measures how far the policy
# moves its log-probabilities from the reference's, so the reference must not move.

# %%
PAIRS = E.read_jsonl(E.RUNS / "preference_pairs.jsonl")
reference, tok = P.load("tiny-sft", "tiny")
for p in reference.parameters():
    p.requires_grad_(False)
policy = P.add_lora(P.load("tiny-sft", "tiny")[0], r=16, alpha=32)
print(len(PAIRS), "pairs | trainable in the policy:", P.n_params(policy, trainable_only=True))

# %% [markdown]
# ## 2 · The DPO loss (6')
#
# For a pair, with `pi` the policy's and `ref` the reference's summed log-probability of an answer:
#
# `loss = -log sigmoid( beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)) )`
#
# The policy is rewarded for raising the chosen answer relative to the reference more than the rejected one. Beta
# sets how hard it is pulled back toward the reference.
#
# ✏️ **Exercise** · Write `dpo_loss(pi_c, pi_r, ref_c, ref_r, beta)` for tensors of a batch; return the mean loss
# and the margins (the term inside the sigmoid, detached).

# %%
def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1):
    # BEGIN SOLUTION
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(margin).mean(), margin.detach()
    # END SOLUTION


# %%
g = torch.Generator().manual_seed(0)
t = [torch.randn(8, generator=g) for _ in range(4)]
try:
    mine, _ = dpo_loss(*t, beta=0.1)
except NotImplementedError:
    mine, _ = P.dpo_loss(*t, beta=0.1)
ref_value, _ = P.dpo_loss(*t, beta=0.1)
print("your loss:", round(mine.item(), 5), "| reference:", round(ref_value.item(), 5))
E.check(abs(mine.item() - ref_value.item()) < 1e-6, "the loss matches the reference implementation")
E.check(abs(P.dpo_loss(t[0], t[0], t[0], t[0])[0].item() - 0.6931) < 1e-3, "an untrained policy starts at log 2")

# %% [markdown]
# ## 3 · A short preference tuning (6')
#
# `P.dpo` samples batches of pairs, computes the four log-probabilities and steps the policy's adapter. It logs
# the loss, the mean margin and the share of pairs whose margin is positive.

# %%
STEPS = E.pick(60, 40)
log = P.dpo(policy, reference, tok, PAIRS, steps=STEPS, lr=5e-5, beta=0.1, batch=8, log_every=5)
E.table(log[:: max(1, len(log) // 6)] + [log[-1]])
E.check(log[-1]["loss"] < 0.6931, "the loss fell below its starting value")

# %% [markdown]
# 🔍 **Look at** the learning rate: 5e-5. When the course made this run at 1e-3 for 120 steps, the loss fell to
# 0.19 with 7 of the 8 pairs in the last batch ranked right, and exact records on the evaluation set fell from 0.89
# to 0.00. A preference loss can be satisfied by pushing rejected answers down everywhere; only the task's own
# score shows it.

# %% [markdown]
# ## 4 · Rubric win rates (7')
#
# The permit office's rubric scores a record out of 6: decision 2 points, each other field 1, nothing for a record
# that does not parse. A win is an item where the tuned model scores higher than the checkpoint.
#
# ✏️ **Exercise** · Write `rubric(output, gold)`, then the win, tie and loss rates over `EVAL`, and the same for the
# items at the turtle beach (zone E7).

# %%
def rubric(output, gold):
    # BEGIN SOLUTION
    rec = E.parse_record(output)
    if not E.schema_valid(rec):
        return 0
    return 2 * (rec["decision"] == gold["decision"]) + sum(rec[f] == gold[f] for f in ("type", "zone", "days", "fee"))
    # END SOLUTION


EVAL = E.read_jsonl("eval_200.jsonl")[: E.pick(200, 100)]
before = P.eval_task(reference, tok, EVAL)["outputs"]
after = P.eval_task(policy, tok, EVAL)["outputs"]


def rates(items, a, b):
    sa = [rubric(x, it["gold"]) for x, it in zip(a, items)]
    sb = [rubric(x, it["gold"]) for x, it in zip(b, items)]
    n = len(items)
    return {"n": n, "win": round(sum(y > x for x, y in zip(sa, sb)) / n, 3), "tie": round(sum(y == x for x, y in zip(sa, sb)) / n, 3),
            "loss": round(sum(y < x for x, y in zip(sa, sb)) / n, 3), "mean before": round(sum(sa) / n, 2), "mean after": round(sum(sb) / n, 2)}


# %%
try:
    idx7 = [i for i, it in enumerate(EVAL) if it["facts"]["zone"] == "E7"]
    rows = [dict(slice="all", **rates(EVAL, before, after)),
            dict(slice="turtle beach E7", **rates([EVAL[i] for i in idx7], [before[i] for i in idx7], [after[i] for i in idx7]))]
except NotImplementedError:
    rows = E.reference("d3_2")["rates"]
E.table(rows)
print("exact records: before", E.score_outputs(before, EVAL)["exact"], "| after", E.score_outputs(after, EVAL)["exact"])
E.check(rows[1]["win"] > rows[1]["loss"], "preference tuning wins more than it loses at the turtle beach")

# %% [markdown]
# ## 5 · Read three changed answers (3')

# %%
shown = 0
for it, a, b in zip(EVAL, before, after):
    if a != b and shown < 3:
        print(it["text"][:100])
        print("  before:", a)
        print("  after: ", b, "| gold decision:", it["gold"]["decision"])
        shown += 1

# %% [markdown]
# ## ✱ Stretch · A larger beta
#
# Train a second adapter with `beta=0.5`. A larger beta keeps the policy closer to the reference for the same
# preference: compare the margins and the win rates.

# %%
# BEGIN SOLUTION
policy2 = P.add_lora(P.load("tiny-sft", "tiny")[0], r=16, alpha=32)
log2 = P.dpo(policy2, reference, tok, PAIRS, steps=STEPS, lr=5e-5, beta=0.5, batch=8, log_every=5)
print("beta 0.5: final", log2[-1], "|", rates(EVAL, before, P.eval_task(policy2, tok, EVAL)["outputs"]))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why is the starting loss log 2 whatever the pairs?
# 2. What would happen without the reference terms?
# 3. The win rate at the turtle beach rose. Which slice must you check before you keep the adapter?
#
# <details><summary>Answers</summary>
#
# 1. At the start the policy equals the reference, so the margin is zero and -log sigmoid(0) = log 2.
# 2. The policy could push the rejected answer's probability towards zero without bound and drift far from what it knew.
# 3. Everything else: the other zones, general ability and safety (Lab 4.4). A preference adapter can trade one slice for another.
# </details>
#
# **Carry forward.** Nothing: Lab 3.3 starts from the supervised checkpoint again.
