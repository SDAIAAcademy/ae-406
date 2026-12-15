# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17", "matplotlib>=3.9"]
# ///

# %% [markdown]
# # Lab 3.3 · Reward and loop
#
# Day 3 · Session 3 (Verifiable rewards) · 25 min.
#
# A permit record can be checked by code: it parses or not, each field is right or not. That makes it a
# verifiable reward. You write the reward, test it on answers you make by hand, and run a short reinforcement
# learning loop in which the drafting model samples four answers per application and learns from the ones that beat their
# group's average.
#
# **Reference state.** `models/tiny-sft` and the training applications decided under the current rules. Nothing
# from another lab. On a processor the loop takes a few minutes in quick mode.
#
# **Tasks**
# - [ ] 1 · Write the reward: schema validity and field accuracy (7')
# - [ ] 2 · Test it on five hand-made answers (4')
# - [ ] 3 · Run a short group-relative loop (8')
# - [ ] 4 · Read the curves, then score held-out applications (4')
# - [ ] 5 · Note how the reward could be gamed (2')
# - [ ] ✱ Stretch · Add a penalty for drifting from the reference model and compare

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
import post as P

ITEMS = [t for t in E.read_jsonl("permits_train.jsonl") if t["decided_on"] >= E.TURTLE_RULE_DATE]
# where the checkpoint is weakest: the turtle beach and Gulf dialect
HARD = [t for t in ITEMS if t["facts"]["zone"] == "E7" or t["lang"] == "gulf"]
EVAL = E.read_jsonl("eval_200.jsonl")[: E.pick(200, 100)]
EVAL_E7 = [x for x in E.read_jsonl("eval_200.jsonl") if x["facts"]["zone"] == "E7"]
print(len(ITEMS), "training applications decided under the current rules;", len(HARD), "at the turtle beach or in Gulf dialect")

# %% [markdown]
# ## 1 · The reward (7')
#
# ✏️ **Exercise** · Write `reward(item, text)`: 0 when the text does not parse into a record with the five fields;
# otherwise 0.2 if every value is allowed (`E.schema_valid`), plus 0.8 times the share of the five fields equal to
# `item["gold"]`. The best answer scores 1.0.

# %%
def reward(item, text):
    # BEGIN SOLUTION
    rec = E.parse_record(text)
    if rec is None:
        return 0.0
    right = sum(rec[f] == item["gold"][f] for f in E.FIELDS)
    return 0.2 * E.schema_valid(rec) + 0.8 * right / len(E.FIELDS)
    # END SOLUTION


# %% [markdown]
# ## 2 · Test it before you train with it (4')
#
# A reward is code that a model will try every way to please. Test the edges first.

# %%
it = ITEMS[0]
g = it["gold"]
cases = {
    "the gold record": E.dumps(g),
    "wrong fee": E.dumps(dict(g, fee=g["fee"] + 1)),
    "not JSON": "approve",
    "a field missing": '{"type":"%s","zone":"%s"}' % (g["type"], g["zone"]),
    "a decision not allowed": E.dumps(dict(g, decision="maybe")),
}
try:
    scores = {k: round(reward(it, v), 3) for k, v in cases.items()}
except NotImplementedError:
    scores = E.reference("d3_3")["cases"]
print(scores)
E.check(scores["the gold record"] == 1.0 and scores["not JSON"] == 0 and scores["a field missing"] == 0, "the edges score as intended")
E.check(scores["wrong fee"] < 1.0 and scores["a decision not allowed"] < scores["wrong fee"], "partial credit is ordered")

# %% [markdown]
# ## 3 · A short group-relative loop (8')
#
# Each step `P.grpo` takes 8 applications, samples 4 answers for each at temperature 1, scores them with your
# reward, and raises the log-probability of the answers that beat their group's mean (and lowers the others). No
# value model, no reward model: the group is the baseline. This is the shape of GRPO without its clipping.
#
# The loop trains on `HARD`, the applications where the checkpoint goes wrong most: an easy application whose
# four answers are all right gives four equal rewards, zero advantages and nothing to learn.

# %%
policy, tok = P.load("tiny-sft", "tiny")
before = {"all": P.eval_task(policy, tok, EVAL)["exact"], "turtle beach": P.eval_task(policy, tok, EVAL_E7)["exact"]}
STEPS = E.pick(40, 20)
try:
    reward(ITEMS[0], "")
    fn = reward
except NotImplementedError:
    fn = lambda item, text: (0.2 * E.schema_valid(E.parse_record(text)) + 0.8 * sum(E.parse_record(text)[f] == item["gold"][f] for f in E.FIELDS) / 5) if E.parse_record(text) else 0.0
log, samples = P.grpo(policy, tok, HARD, fn, steps=STEPS, prompts_per_step=8, group=4, lr=1e-4, temperature=1.0)

# %% [markdown]
# ## 4 · Read the curves (4')

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot([r["step"] for r in log], [r["reward"] for r in log], label="mean reward of samples")
ax.plot([r["step"] for r in log], [r["exact"] for r in log], label="exact records among samples")
ax.set_xlabel("step"); ax.legend(); plt.tight_layout(); plt.show()
first, last = log[: max(1, len(log) // 4)], log[-max(1, len(log) // 4):]
mean = lambda rows, k: round(sum(r[k] for r in rows) / len(rows), 3)
print("reward: first quarter", mean(first, "reward"), "| last quarter", mean(last, "reward"))
print("exact:  first quarter", mean(first, "exact"), "| last quarter", mean(last, "exact"))
E.check(all(0 <= r["reward"] <= 1 for r in log), "rewards stay in range")

# %%
after = {"all": P.eval_task(policy, tok, EVAL)["exact"], "turtle beach": P.eval_task(policy, tok, EVAL_E7)["exact"]}
E.table([{"held-out exact": k, "before": round(before[k], 3), "after": round(after[k], 3)} for k in before])
E.check(after["turtle beach"] > before["turtle beach"], "the loop fixed turtle-beach decisions it got wrong")

# %% [markdown]
# 🔍 **Look at** the two lines together, then at the held-out table. Here the reward is built from field accuracy,
# so the curves move together and the held-out score follows. The sampled curves are noisy because each step sees
# only 32 answers; the held-out table is the evidence. Lab 3.4 shows a run where reward and quality part.

# %% [markdown]
# ## 5 · How could this reward be gamed? (2')
#
# ✏️ **Exercise** · Write one sentence: which shortcut could a policy find if the reward forgot one of its checks?

# %%
# BEGIN SOLUTION
gaming = ("If the reward gave full credit to some answer whatever the application (a referral, say), the policy "
          "would learn to write it everywhere; if it averaged over the fields present, dropping hard fields would pay.")
# END SOLUTION
print(gaming)

# %% [markdown]
# ## ✱ Stretch · A KL penalty
#
# Pass `kl=0.1, reference=<a frozen copy of tiny-sft>` to `P.grpo` and compare the curves. The penalty charges
# the policy for moving its log-probabilities away from where it started.

# %%
# BEGIN SOLUTION
ref, _ = P.load("tiny-sft", "tiny")
policy2, _ = P.load("tiny-sft", "tiny")
log2, _ = P.grpo(policy2, tok, HARD, fn, steps=STEPS, lr=1e-4, kl=0.1, reference=ref, quiet=True)
print("with KL: turtle beach", round(P.eval_task(policy2, tok, EVAL_E7)["exact"], 3), "| without:", round(after["turtle beach"], 3))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why give 0.2 for a valid schema when the fields already carry 0.8?
# 2. What does the group of four replace that other methods need a separate model for?
# 3. Why sample at temperature 1 and not decode greedily?
#
# <details><summary>Answers</summary>
#
# 1. It separates a valid record with wrong values from an invalid one, so the policy is pushed toward the format first.
# 2. A value model (critic) that estimates the expected reward: the group's mean is the baseline.
# 3. Greedy decoding gives four identical answers, so every advantage is zero and nothing is learnt.
# </details>
#
# **Carry forward.** Nothing: Lab 3.4 reads a provided run.
