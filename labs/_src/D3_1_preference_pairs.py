# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0"]
# ///

# %% [markdown]
# # Lab 3.1 · Pairs from edits
#
# Day 3 · Session 1 (Preference data from expert edits) · 25 min.
#
# Every day permit officers open the drafting model's draft record, correct it and save it. The head of
# permit operations exported 140 of these edits. An edit is a preference: the officer preferred what they saved to
# the draft. You turn the usable edits into chosen and rejected pairs, measure how far two officers agree, and read
# what the edits say about the model.
#
# **Reference state.** `data/officer_edits.jsonl`: request, draft, what the officer saved, the officer's code, and
# for 20 edits a second officer's independent judgement. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Read the officer edits (4')
# - [ ] 2 · Drop unchanged and malformed edits (6')
# - [ ] 3 · Build 100 prompt, chosen and rejected triples (5')
# - [ ] 4 · Agreement and kappa on 20 double-labelled edits (6')
# - [ ] 5 · What the edits say about the model's errors (4')
# - [ ] ✱ Stretch · Tag each pair with the field that changed and count the tags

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

EDITS = E.read_jsonl("officer_edits.jsonl")
print(len(EDITS), "edits by", Counter(e["officer"] for e in EDITS))

# %% [markdown]
# ## 1 · Read the edits (4')
#
# Print three edits. For each, say in one line what the officer changed.

# %%
for e in EDITS[:3]:
    print(e["request"])
    print("  draft:", e["draft"])
    print("  saved:", e["final"])

# %% [markdown]
# ## 2 · Drop what carries no preference (6')
#
# An edit saved without a change says nothing about which answer is better. An edit saved with a broken field
# (the form sometimes stores a value with a stray character) would teach the model to prefer an invalid record.
#
# ✏️ **Exercise** · Write `usable(edit)`: true when the saved record parses, is schema-valid, and differs from the
# draft.

# %%
def usable(edit):
    # BEGIN SOLUTION
    saved = E.parse_record(edit["final"])
    return E.schema_valid(saved) and saved != E.parse_record(edit["draft"])
    # END SOLUTION


# %%
try:
    kept = [e for e in EDITS if usable(e)]
except NotImplementedError:
    ids = set(E.reference("d3_1")["usable"])
    kept = [e for e in EDITS if e["id"] in ids]
unchanged = sum(e["final"] == e["draft"] for e in EDITS)
print(len(kept), "usable |", unchanged, "unchanged |", len(EDITS) - len(kept) - unchanged, "malformed")
E.check(len(kept) == 100, "100 usable edits")

# %% [markdown]
# ## 3 · Build the triples (5')
#
# DPO trainers (TRL's `DPOTrainer`, or the loss you write in Lab 3.2) read `prompt`, `chosen` and `rejected`.
#
# ✏️ **Exercise** · Build `pairs`: the request is the prompt, the saved record is chosen, the draft is rejected.
# Re-serialise both with `E.dumps` so formatting cannot be what the model learns to prefer.

# %%
# BEGIN SOLUTION
pairs = [{"id": e["id"], "prompt": e["request"], "chosen": E.dumps(E.parse_record(e["final"])),
          "rejected": E.dumps(E.parse_record(e["draft"])), "officer": e["officer"]} for e in kept]
# END SOLUTION
E.write_jsonl(E.ARTIFACTS / "preference_pairs.jsonl", pairs)
print(pairs[0])
E.check(len(pairs) == 100 and all(p["chosen"] != p["rejected"] for p in pairs), "100 pairs, each with a real difference")

# %% [markdown]
# ## 4 · Do officers agree? (6')
#
# For 20 edits a second officer judged, without seeing the first, whether the draft or the saved record should go
# out (`judgement_a`, `judgement_b`). Raw agreement flatters when one answer is common; Cohen's kappa corrects for
# the agreement chance alone would give.
#
# ✏️ **Exercise** · Compute raw agreement and `E.cohen_kappa` on the 20 double-labelled edits.

# %%
double = [e for e in EDITS if "judgement_b" in e]
# BEGIN SOLUTION
a, b = [e["judgement_a"] for e in double], [e["judgement_b"] for e in double]
agreement = sum(x == y for x, y in zip(a, b)) / len(a)
kappa = E.cohen_kappa(a, b)
# END SOLUTION
print(len(double), "double-labelled | agreement", round(agreement, 2), "| kappa", round(kappa, 2))
print("disagreements:", [(e["id"], e["judgement_b"]) for e in double if e["judgement_a"] != e["judgement_b"]])
E.check(len(double) == 20, "20 double-labelled edits")

# %% [markdown]
# 🔍 **Look at** the kappa next to the raw agreement. Both officers choose "final" most of the time, so they
# would agree often by chance alone; kappa keeps only the agreement beyond that. Read the three disagreements:
# are they errors, or cases where the rule is unclear?

# %% [markdown]
# ## 5 · What the edits say (4')
#
# ✏️ **Exercise** · Count, over the 100 pairs, which field the officer changed (one pair may change several), and
# by zone for the decision field.

# %%
# BEGIN SOLUTION
changed = Counter()
decision_zones = Counter()
for p in pairs:
    c, r = E.parse_record(p["chosen"]), E.parse_record(p["rejected"])
    for f in E.FIELDS:
        if c[f] != r[f]:
            changed[f] += 1
    if c["decision"] != r["decision"]:
        decision_zones[c["zone"]] += 1
# END SOLUTION
print("fields changed:", dict(changed))
print("decision changed, by zone:", dict(decision_zones))
E.check(decision_zones.most_common(1)[0][0] == "E7", "most decision edits are at the turtle beach")

# %% [markdown]
# 🔍 The draft model still approves events, works and camping at the turtle nesting beach: it learnt from records
# decided before the beach became protected. That is the preference Lab 3.2 trains in.

# %% [markdown]
# ## ✱ Stretch · Tag each pair
#
# Give each pair a tag naming the fields that changed (`decision`, `days+fee`, ...) and count the tags.

# %%
# BEGIN SOLUTION
tags = Counter("+".join(f for f in E.FIELDS if E.parse_record(p["chosen"])[f] != E.parse_record(p["rejected"])[f]) for p in pairs)
print(tags.most_common())
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why is an unchanged edit not a pair with chosen equal to rejected?
# 2. Raw agreement is 0.85 and kappa is about half that. What does that tell you?
# 3. What could make officer edits a biased source of preferences?
#
# <details><summary>Answers</summary>
#
# 1. A pair with no difference has no gradient in DPO and says nothing about which answer is better.
# 2. The labels are unbalanced: one answer is chosen most of the time, so chance agreement is high and only
#    moderate agreement remains beyond it.
# 3. Officers edit only what they notice; errors they miss look like approval, and busy days produce fewer edits.
# </details>
#
# **Carry forward.** `artifacts/preference_pairs.jsonl`. Lab 3.2 starts from `runs/preference_pairs.jsonl`, the same
# 100 pairs, supplied.
