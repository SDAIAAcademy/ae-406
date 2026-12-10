# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17", "openai>=1.80"]
# ///

# %% [markdown]
# # Lab 4.4 · Four slices
#
# Day 4 · Session 4 (Evaluating the adapted model) · 25 min.
#
# This is the evidence the release decision rests on. You run the provided adapted model, its base and the
# prompting-and-retrieval baseline on four slices (the task, general bilingual ability, safety, and the Gulf
# dialect items of the task), compute paired intervals against the base and against the baseline, write the model
# card with a release recommendation, and choose your capstone task.
#
# **Reference state.** `models/nawras-v1` (the release candidate: the supervised checkpoint with the preference
# adapter of Day 3 merged in), `models/nawras-base`, and the baseline's frozen answers in `data/standin/`. Nothing
# from another lab.
#
# **Tasks**
# - [ ] 1 · Run the four slices (7')
# - [ ] 2 · Paired intervals against the base (5')
# - [ ] 3 · Paired intervals against the prompting baseline (4')
# - [ ] 4 · The model card and its release recommendation (6')
# - [ ] 5 · Choose the capstone task (3')
# - [ ] ✱ Stretch · Find the slice whose interval crosses zero and say how many more items would settle it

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
import hosted as H
import post as P

EVAL = E.read_jsonl("eval_200.jsonl")
GENERAL = E.read_jsonl("general_check.jsonl")
SAFETY = E.read_jsonl("safety_check.jsonl")
GULF = [i for i, it in enumerate(EVAL) if it["lang"] == "gulf"]

# %% [markdown]
# ## 1 · Four slices (7')
#
# ✏️ **Exercise** · For the candidate and the base, collect the per-item 0/1 results of each slice in a dict:
# `task` (all 200), `general`, `safety`, and `dialect` (the task items in `GULF`).

# %%
cand, tok = P.load("nawras-v1", "tiny")
base, _ = P.load("nawras-base", "tiny")


def slices(model):
    # BEGIN SOLUTION
    task = P.eval_task(model, tok, EVAL)["per_item"]
    return {"task": task, "general": P.eval_general(model, tok, GENERAL)["per_item"],
            "safety": P.eval_safety(model, tok, SAFETY)["per_item"], "dialect": [task[i] for i in GULF]}
    # END SOLUTION


try:
    R = {"candidate": slices(cand), "base": slices(base)}
except NotImplementedError:
    R = E.reference("d4_4")["slices"]
bm25 = E.BM25(E.regulations())
baseline_out = [H.ask(it, "retrieval", H.prompt_for(it["text"], bm25.search(it["text"], 3))) for it in EVAL]
bl = E.score_outputs(baseline_out, EVAL)["per_item"]
R["baseline"] = {"task": bl, "dialect": [bl[i] for i in GULF]}
E.table([{"model": m, **{k: round(sum(v) / len(v), 3) for k, v in r.items()}} for m, r in R.items()])

# %% [markdown]
# ## 2 · Against the base (5')
#
# ✏️ **Exercise** · For every slice, the paired interval of candidate minus base, with `E.paired_bootstrap`.

# %%
def verdict(d):
    return "regression" if d["hi"] < 0 else ("gain" if d["lo"] > 0 else "no clear change")


# BEGIN SOLUTION
vs_base = {k: E.paired_bootstrap(R["base"][k], R["candidate"][k]) for k in ("task", "general", "safety", "dialect")}
# END SOLUTION
E.table([{"slice": k, "delta": round(d["delta"], 3), "interval": f"[{d['lo']:.3f}, {d['hi']:.3f}]", "n": d["n"], "verdict": verdict(d)}
         for k, d in vs_base.items()])

# %% [markdown]
# ## 3 · Against the prompting baseline (4')
#
# The baseline has answers for the task and its dialect slice only: it is a different system, so general ability
# and safety are measured on the deployed model, not compared here.

# %%
vs_baseline = {k: E.paired_bootstrap(R["baseline"][k], R["candidate"][k]) for k in ("task", "dialect")}
E.table([{"slice": k, "delta": round(d["delta"], 3), "interval": f"[{d['lo']:.3f}, {d['hi']:.3f}]", "verdict": verdict(d)}
         for k, d in vs_baseline.items()])
print("baseline answers from:", "hosted model" if H.live() else "the scripted stand-in")

# %% [markdown]
# ## 4 · The model card (6')
#
# The release rule the office agreed: release when the task beats the baseline with an interval above zero, and no
# slice regresses against the base with an interval wholly below -0.05.
#
# ✏️ **Exercise** · Apply the rule and fill the model card.

# %%
# BEGIN SOLUTION
regress = [k for k, d in vs_base.items() if d["hi"] < -0.05]
release = vs_baseline["task"]["lo"] > 0 and not regress
card = {
    "model": "nawras-v1", "base": "nawras-base (course stand-in for a 0.5-billion-parameter open-weight model)",
    "intended use": "drafting permit decision records for officers to review; never a final decision without an officer",
    "out of scope": "applications for permit types or zones outside the 2026 regulations; general chat",
    "training data": "80/20 mixture of permit records and general bilingual instructions (data card, Lab 1.2), then 100 officer preference pairs",
    "results": {k: round(sum(v) / len(v), 3) for k, v in R["candidate"].items()},
    "against base": {k: f"{d['delta']:+.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" for k, d in vs_base.items()},
    "against baseline": {k: f"{d['delta']:+.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" for k, d in vs_baseline.items()},
    "limits": "Gulf dialect slice of 50 items; synthetic data; regressions listed below",
    "regressions": regress or "none beyond the threshold",
    "recommendation": "release to officers as a drafting aid" if release else "do not release: " + ("task gain unproven" if vs_baseline["task"]["lo"] <= 0 else "regression in " + ", ".join(regress)),
}
# END SOLUTION
lines = ["# Model card: nawras-v1", ""] + [f"- **{k}**: {v}" for k, v in card.items()]
(E.ARTIFACTS).mkdir(exist_ok=True)
(E.ARTIFACTS / "model_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
E.check("recommendation" in card and "intended use" in card, "the card states intended use and a recommendation")

# %% [markdown]
# ## 5 · Choose the capstone task (3')
#
# The capstone is a post-trained small model for one permits task or a public dataset, with a data card, training
# logs, an evaluation against base and baseline, and a model card, in a public repository. Write your choice and the
# baseline you will beat.

# %%
# BEGIN SOLUTION
capstone = {"task": "permit decision records in Gulf dialect", "baseline": "prompt + retrieval on the dialect slice",
            "method": "adapter on a 0.5B open-weight model, then preference tuning from officer edits",
            "slices": ["task", "dialect", "general", "safety"]}
# END SOLUTION
print(capstone)

# %% [markdown]
# ## ✱ Stretch · An interval that crosses zero
#
# The half-width of a paired interval shrinks roughly with the square root of the number of items. For the slice
# whose interval crosses zero, how many items would make the half-width smaller than the observed delta?

# %%
# BEGIN SOLUTION
for k, d in {**vs_base, **{"baseline " + k: v for k, v in vs_baseline.items()}}.items():
    if d["lo"] <= 0 <= d["hi"] and d["delta"] != 0:
        half = (d["hi"] - d["lo"]) / 2
        need = int(d["n"] * (half / abs(d["delta"])) ** 2) + 1
        print(f"{k}: delta {d['delta']:+.3f}, half-width {half:.3f}, about {need} items needed")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why compare general ability against the base but not against the baseline?
# 2. The dialect slice has 50 items. What does that do to its interval?
# 3. Which line of the model card would you read first if you were the permit officer?
#
# <details><summary>Answers</summary>
#
# 1. The base is the same model before tuning, so the difference measures what tuning changed; the baseline is another model.
# 2. It widens it: the same delta can be a clear gain on 200 items and unclear on 50.
# 3. Intended use and limits: what the model must not be trusted with.
# </details>
#
# **Carry forward.** `artifacts/model_card.md` is the template of the capstone's model card.
