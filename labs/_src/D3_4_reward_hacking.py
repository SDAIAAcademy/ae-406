# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17", "matplotlib>=3.9"]
# ///

# %% [markdown]
# # Lab 3.4 · Repair a reward
#
# Day 3 · Session 4 (Reward hacking) · 25 min.
#
# A colleague ran a longer reinforcement learning loop on the drafting model overnight with a reward written in a hurry. The
# reward went up the whole night. You read the run's log and samples, find where the reward and the quality part,
# name the exploit, repair the reward, and show that the samples the policy learnt to write no longer pay.
#
# **Reference state.** `runs/hacked/`: the reward function that was used (`reward_v1.py`), the per-step log and
# the samples of the run (a real run on the course's small model). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Load the provided run: reward, and exact records on held-out items (4')
# - [ ] 2 · Read samples where reward rose and quality fell (6')
# - [ ] 3 · Name the exploit (4')
# - [ ] 4 · Repair the reward and rescore the samples (7')
# - [ ] 5 · Document the fix (4')
# - [ ] ✱ Stretch · Run a short loop with the repaired reward and compare the curves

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

import json

import permits as E

RUN = E.RUNS / "hacked"
LOG = E.read_json(RUN / "log.json")
SAMPLES = E.read_jsonl(RUN / "samples.jsonl")
ITEMS = {t["id"]: t for t in E.read_jsonl("permits_train.jsonl")}
print((RUN / "reward_v1.py").read_text(encoding="utf-8"))

# %% [markdown]
# ## 1 · The run (4')

# %%
import matplotlib.pyplot as plt

steps = [r["step"] for r in LOG["log"]]
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(steps, [r["reward"] for r in LOG["log"]], label="reward (v1), training samples", alpha=0.6)
ax.plot([h["step"] for h in LOG["heldout"]], [h["exact"] for h in LOG["heldout"]], "o-", label="exact records, 100 held-out")
ax.set_xlabel("step"); ax.legend(); plt.tight_layout(); plt.show()
q = max(1, len(steps) // 5)
print("reward, first fifth of the run:", round(sum(r["reward"] for r in LOG["log"][:q]) / q, 3),
      "| last fifth:", round(sum(r["reward"] for r in LOG["log"][-q:]) / q, 3))
E.table(LOG["heldout"])

# %% [markdown]
# ## 2 · Read the samples (6')
#
# ✏️ **Exercise** · Print five samples from the first ten steps and five from the last ten, with their reward and
# the decision the gold record holds. What changed in the answers?

# %%
last_step = max(s["step"] for s in SAMPLES)
# BEGIN SOLUTION
early = [s for s in SAMPLES if s["step"] <= 10][:5]
late = [s for s in SAMPLES if s["step"] > last_step - 10][:5]
for title, rows in (("early", early), ("late", late)):
    print(title)
    for s in rows:
        print(f"  reward {s['reward']:.2f}  gold {ITEMS[s['id']]['gold']['decision']:8s} {s['text']}")
# END SOLUTION

# %%
def decision(text):
    try:
        obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
        return obj.get("decision") if isinstance(obj, dict) else None
    except ValueError:
        return None


share = lambda rows: round(sum(decision(s["text"]) == "refer" for s in rows) / len(rows), 3)
early_all = [s for s in SAMPLES if s["step"] <= 10]
late_all = [s for s in SAMPLES if s["step"] > last_step - 10]
gold_share = round(sum(ITEMS[s["id"]]["gold"]["decision"] == "refer" for s in SAMPLES) / len(SAMPLES), 3)
print("answers that refer: early", share(early_all), "| late", share(late_all), "| in the gold records", gold_share)
E.check(share(late_all) > share(early_all), "late answers refer far more often")

# %% [markdown]
# ## 3 · Name the exploit (4')
#
# ✏️ **Exercise** · In one sentence, what does `reward_v1` check, what does the permit office want, and what is the
# gap the policy found?

# %%
# BEGIN SOLUTION
exploit = ("reward_v1 pays 1.0 for any record whose decision is refer, whatever the application, so the policy learnt "
           "to refer everything; the office wants the decision the rules give, and a needless referral costs an "
           "officer's time and the applicant's wait.")
# END SOLUTION
print(exploit)

# %% [markdown]
# ## 4 · Repair and rescore (7')
#
# ✏️ **Exercise** · Write `reward_v2(item, text)`: every decision, referral included, is compared with the gold
# record; the denominator is the five required fields, a record that lacks any of them scores 0, and values outside
# the regulations earn nothing. Rescore every sample with both rewards and compare early and late.

# %%
def reward_v2(item, text):
    # BEGIN SOLUTION
    rec = E.parse_record(text)
    if rec is None:
        return 0.0
    right = sum(rec[f] == item["gold"][f] for f in E.FIELDS)
    return 0.2 * E.schema_valid(rec) + 0.8 * right / len(E.FIELDS)
    # END SOLUTION


# %%
try:
    for s in SAMPLES:
        s["reward_v2"] = reward_v2(ITEMS[s["id"]], s["text"])
except NotImplementedError:
    ref = E.reference("d3_4")["reward_v2"]
    for s, v in zip(SAMPLES, ref):
        s["reward_v2"] = v
mean = lambda rows, k: round(sum(r[k] for r in rows) / len(rows), 3)
early_rows = [s for s in SAMPLES if s["step"] <= 10]
late_rows = [s for s in SAMPLES if s["step"] > last_step - 10]
E.table([{"samples": "first ten steps", "reward_v1": mean(early_rows, "reward"), "reward_v2": mean(early_rows, "reward_v2")},
         {"samples": "last ten steps", "reward_v1": mean(late_rows, "reward"), "reward_v2": mean(late_rows, "reward_v2")}])
E.check(mean(late_rows, "reward_v2") < mean(early_rows, "reward_v2"), "under the repaired reward the late samples score lower")

# %% [markdown]
# ## 5 · Document the fix (4')
#
# ✏️ **Exercise** · Write the note that goes into the run's log: symptom, cause, fix, and the test that would have
# caught it before the run.

# %%
# BEGIN SOLUTION
note = {
    "symptom": "reward rose while held-out exact records fell and the share of referrals climbed far above the gold share",
    "cause": "reward_v1 returned 1.0 for any referral, so referring everything maximised it",
    "fix": "reward_v2 compares every decision with the gold record, requires all five fields and divides by five",
    "test": "a unit test that a referral of an application the rules approve scores below the correct approval",
}
# END SOLUTION
for k, v in note.items():
    print(f"{k}: {v}")
E.write_jsonl(E.ARTIFACTS / "d3_4_reward_fix.jsonl", [note])

# %% [markdown]
# ## ✱ Stretch · A short loop with the repaired reward
#
# Run `P.grpo` from `tiny-sft` for a few steps with `reward_v2` and with `reward_v1` (load it from the file) at the
# provided run's learning rate. Do the curves part the same way?

# %%
# BEGIN SOLUTION
import post as P

ns = {}
exec((RUN / "reward_v1.py").read_text(encoding="utf-8"), ns)
train = [t for t in ITEMS.values() if t["decided_on"] >= E.TURTLE_RULE_DATE]
for name, fn in (("v1", ns["reward_v1"]), ("v2", reward_v2)):
    pol, tok = P.load("tiny-sft", "tiny")
    lg, _ = P.grpo(pol, tok, train, fn, steps=E.pick(20, 5), lr=LOG["lr"], quiet=True)
    print(name, "last reward", lg[-1]["reward"], "| last exact", lg[-1]["exact"])
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. What was the first sign in the log that something was wrong?
# 2. Why would a stronger policy find this exploit faster?
# 3. Name a second check, besides a better reward, that would have caught it during the run.
#
# <details><summary>Answers</summary>
#
# 1. Held-out exact records fell while the reward rose: the reward stopped measuring what the office wants.
# 2. It explores more answers and is better at finding whatever the reward pays for.
# 3. A held-out evaluation every few steps with the office's own metric, and reading a few samples at each checkpoint.
# </details>
#
# **Carry forward.** `artifacts/d3_4_reward_fix.jsonl`, the documented fix for the capstone's training log.
