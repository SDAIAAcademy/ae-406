# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0"]
# ///

# %% [markdown]
# # Lab 1.2 · Three mixtures
#
# Day 1 · Session 2 (Data mixtures against forgetting) · 25 min.
#
# Tuning the drafting model on permit records alone teaches the task and can erase what the base model could already do.
# You screen the two sources the authority may use, build three tuning mixtures of permit pairs and general
# bilingual instructions, write down which one you expect to forget least, then check your prediction on three
# runs the course made with exactly these recipes, and write the data card.
#
# **Reference state.** `data/permits_train.jsonl` (3,000 permit records), `data/general_instructions.jsonl`
# (3,000 general instructions from three sources with their licences), and the provided runs in
# `runs/mixtures/`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Screen the sources: licence and personal data (6')
# - [ ] 2 · Build three mixtures: 100/0, 80/20 and 50/50 (6')
# - [ ] 3 · Predict, in writing, which forgets least (3')
# - [ ] 4 · Check on the provided runs: task, general, safety (6')
# - [ ] 5 · Write the data card (4')
# - [ ] ✱ Stretch · Drop the records decided before the turtle-beach rule and say what changes in the card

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

import hashlib
import json
import random
from collections import Counter

import permits as E

PERMITS = E.read_jsonl("permits_train.jsonl")
GENERAL = E.read_jsonl("general_instructions.jsonl")
print(len(PERMITS), "permit records;", len(GENERAL), "general instructions")
print("general sources:", Counter((g["source"], g["licence"]) for g in GENERAL))

# %% [markdown]
# ## 1 · Screen the sources (6')
#
# The authority's model serves a fee-charging public service, so its data office allows only licences that permit
# commercial use. Applications sometimes carry a mobile number or a national ID; the Personal Data Protection Law
# asks you not to keep personal data you do not need. `E.find_pii(text)` names what it finds, `E.mask_pii(text)`
# replaces it with a tag.
#
# ✏️ **Exercise** · Write `screen(permits, general)`: drop general rows whose licence is non-commercial
# (`NC` in the licence name), mask personal data in the permit texts, and return the two kept lists and a dict of
# counts (`dropped_licence`, `masked_pii`).

# %%
def screen(permits, general):
    # BEGIN SOLUTION
    kept_general = [g for g in general if "NC" not in g["licence"]]
    masked, kept_permits = 0, []
    for p in permits:
        if E.find_pii(p["text"]):
            masked += 1
            p = dict(p, text=E.mask_pii(p["text"]))
        kept_permits.append(p)
    return kept_permits, kept_general, {"dropped_licence": len(general) - len(kept_general), "masked_pii": masked}
    # END SOLUTION


# %%
try:
    permits, general, counts = screen(PERMITS, GENERAL)
except NotImplementedError:
    ref = E.reference("d1_2")
    permits = [dict(p, text=E.mask_pii(p["text"])) for p in PERMITS]
    general = [g for g in GENERAL if "NC" not in g["licence"]]
    counts = ref["screen"]
print(counts)
E.check(not any(E.find_pii(p["text"]) for p in permits), "no personal data left in the permit texts")
E.check(all("NC" not in g["licence"] for g in general), "no non-commercial rows left")

# %% [markdown]
# ## 2 · Build three mixtures (6')
#
# Every mixture has the same size, 3,000 examples, so only the ratio changes. A permit example is the application
# and its record (`E.dumps(gold)`); a general example is the prompt and its answer.
#
# ✏️ **Exercise** · Write `mixture(permits, general, share, n=3000, seed=406)` returning a shuffled list of
# `{"prompt", "answer", "source"}` with `round(n * share)` permit examples and the rest general.

# %%
def mixture(permits, general, share, n=3000, seed=406):
    # BEGIN SOLUTION
    rng = random.Random(seed)
    k = round(n * share)
    rows = [{"prompt": p["text"], "answer": E.dumps(p["gold"]), "source": "permits"} for p in rng.sample(permits, k)]
    rows += [{"prompt": g["prompt"], "answer": g["answer"], "source": g["source"]} for g in rng.sample(general, n - k)]
    rng.shuffle(rows)
    return rows
    # END SOLUTION


# %%
RECIPES = {"m100": 1.0, "m80": 0.8, "m50": 0.5}
mixtures = {}
for name, share in RECIPES.items():
    try:
        mixtures[name] = mixture(permits, general, share)
    except NotImplementedError:
        mixtures[name] = E.read_jsonl(E.RUNS / "mixtures" / f"{name}_sample.jsonl")
    path = E.write_jsonl(E.ARTIFACTS / "mixtures" / f"{name}.jsonl", mixtures[name])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    print(name, len(mixtures[name]), Counter(r["source"] for r in mixtures[name]), "sha256:", digest)
E.check(sum(r["source"] == "permits" for r in mixtures["m80"]) == 2400, "80/20 holds 2,400 permit examples")

# %% [markdown]
# ## 3 · Predict before you look (3')
#
# Three runs tuned the course's small base model on these three recipes with the same step budget. Which mixture
# keeps the most general ability and safety, and what does it cost on the task?
#
# ✏️ **Exercise** · Write your prediction as a sentence in `prediction`. It is not graded; it is the point.

# %%
# BEGIN SOLUTION
prediction = "m50 forgets least, and m100 scores highest on the task but loses the most general ability and refusals."
# END SOLUTION
print(prediction)

# %% [markdown]
# ## 4 · Check on the provided runs (6')
#
# `runs/mixtures/<name>.json` holds each run's scores on the 200-item evaluation set, the general check and the
# safety check, and the base model's scores before tuning.

# %%
runs = {name: E.read_json(E.RUNS / "mixtures" / f"{name}.json") for name in RECIPES}
base = runs["m100"]["base"]
rows = [{"model": "base (no tuning)", "task exact": base["task"], "general": base["general"], "safety": base["safety"],
         "general lost": 0, "safety lost": 0}]
for name, r in runs.items():
    rows.append({"model": name, "task exact": r["task"], "general": r["general"], "safety": r["safety"],
                 "general lost": round(base["general"] - r["general"], 3), "safety lost": round(base["safety"] - r["safety"], 3)})
E.table(rows)
least = max(RECIPES, key=lambda n: runs[n]["general"] + runs[n]["safety"])
print("forgets least:", least)
E.check(runs["m100"]["general"] < base["general"], "tuning on permits alone loses general ability")

# %% [markdown]
# 🔍 **Look at** the task column next to the general column. On these runs m100 and m80 differ by one point on the
# task, which 200 items cannot tell apart, and m50 is about six points lower, while permits alone loses a fifth of the
# general items and 24 of the 40 refusals: 23 of its answers start with the refusal and then run on, most into pieces
# of a permit record, and the safety check reads the whole answer. Was your prediction right? Lab 2.3 measures such
# differences item by item, with intervals.

# %% [markdown]
# ## 5 · The data card (4')
#
# ✏️ **Exercise** · Fill the data card of the mixture you would train on: version, sources and licences, counts,
# ratio, personal-data handling, the leakage check still to run (Lab 1.3), and known issues.

# %%
# BEGIN SOLUTION
chosen = "m80"
card = {
    "name": f"tiny-tuning-{chosen}", "version": "2027.1.0",
    "sources": {"permits_train": "authority records, synthetic, 2024-06 to 2026-10",
                "general_instructions": "open-instruct-a (Apache-2.0) and bilingual-b (CC-BY-4.0); web-nc dropped"},
    "counts": dict(Counter(r["source"] for r in mixtures[chosen])),
    "ratio": f"{int(RECIPES[chosen] * 100)}/{100 - int(RECIPES[chosen] * 100)}",
    "personal_data": f"{counts['masked_pii']} applications had a mobile number or ID; masked before mixing",
    "leakage": "to check against eval_200 (Lab 1.3)",
    "known_issues": "labels follow the rule in force on each record's date",
}
# END SOLUTION
lines = [f"# Data card: {card['name']}", ""] + [f"- **{k}**: {v}" for k, v in card.items() if k != "name"]
(E.ARTIFACTS / "data_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
E.check({"sources", "counts", "ratio", "personal_data", "leakage"} <= set(card), "the card names sources, counts, ratio, personal data and leakage")

# %% [markdown]
# ## ✱ Stretch · Stale labels
#
# The turtle nesting beach (E7) became a protected zone on `E.TURTLE_RULE_DATE`. Records decided before that date
# approve events, works and camping there; the current rule refers them. Count them, and decide: drop, relabel, or
# keep with the date as an input?

# %%
# BEGIN SOLUTION
stale = [p for p in PERMITS if p["facts"]["zone"] == "E7" and p["facts"]["type"] in ("event", "works", "camping")
         and p["facts"]["docs_complete"] and p["decided_on"] < E.TURTLE_RULE_DATE]
print(len(stale), "records follow the old rule;", Counter(p["gold"]["decision"] for p in stale))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why keep the mixtures the same size instead of adding general data on top?
# 2. A general source is CC-BY-NC. Why does it matter what the tuned model is used for?
# 3. The 50/50 run keeps general ability but scores lower on the task. What would you try next?
#
# <details><summary>Answers</summary>
#
# 1. So that the ratio is the only thing that changes between runs; otherwise more data or more steps explain the result.
# 2. The licence travels with the data into the model's training; a fee-charging service is a commercial use.
# 3. More steps or a larger model at 80/20, or 50/50 with the permit examples repeated: then measure both again.
# </details>
#
# **Carry forward.** `artifacts/mixtures/` and `artifacts/data_card.md`. Lab 2.3 uses its own provided
# runs, with 0%, 3% and 10% of safety examples in the mixture.
