# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 1.3 · Teacher examples
#
# Day 1 · Session 3 (Synthetic data and its validation) · 25 min.
#
# The authority has 600 unlabelled applications. A larger teacher model can write a record for each, but a teacher
# answer is a candidate, not a label. You generate 200, filter them with rules and with a grader that checks
# each field against the application, remove near-duplicates, and measure how many are near-copies of the
# evaluation set: a leak that would make every later score too good.
#
# **Reference state.** `data/pool_600.jsonl`, `data/eval_200.jsonl` and the teacher model `models/tiny-teacher`
# (on a GPU runtime, `AE406_TEACHER`, an Apache-2.0 open-weight model). Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Generate 200 teacher answers for pool requests (5')
# - [ ] 2 · Rule filter: schema, zone codes and the fee table (5')
# - [ ] 3 · Grader filter: every field supported by the request (6')
# - [ ] 4 · Near-duplicates inside the set (4')
# - [ ] 5 · Leakage against the 200-item evaluation set, then coverage by language (5')
# - [ ] ✱ Stretch · Check each filter against the pool's hidden truth: what did it keep that was wrong?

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

import re
from collections import Counter

import permits as E
import post as P
import prepare_data as D

POOL = E.read_jsonl("pool_600.jsonl")[:200]
EVAL = E.read_jsonl("eval_200.jsonl")
teacher, tok = P.load("tiny-teacher")
print("tier:", P.tier(), "| teacher parameters:", P.n_params(teacher), "| requests:", len(POOL))

# %% [markdown]
# ## 1 · Generate 200 teacher answers (5')
#
# Greedy decoding, one answer per request. On a processor the course's teacher takes about a minute.

# %%
answers = P.generate(teacher, tok, [p["text"] for p in POOL], max_new=60)
cands = [dict(p, answer=a) for p, a in zip(POOL, answers)]
for c in cands[:3]:
    print(c["text"][:90], "->", c["answer"])

# %% [markdown]
# ## 2 · Rule filter (5')
#
# Rules check the answer alone, against the regulations: it parses with the five fields, every value is allowed,
# and the fee is the fee table's for that type and duration.
#
# ✏️ **Exercise** · Write `passes_rules(answer)`.

# %%
def passes_rules(answer):
    # BEGIN SOLUTION
    rec = E.parse_record(answer)
    return E.schema_valid(rec) and rec["fee"] == E.FEES[rec["type"]][rec["days"]]
    # END SOLUTION


# %%
try:
    after_rules = [c for c in cands if passes_rules(c["answer"])]
except NotImplementedError:
    keep = set(E.reference("d1_3")["after_rules"])
    after_rules = [c for c in cands if c["id"] in keep]
print(len(after_rules), "of", len(cands), "pass the rules")
E.check(len(after_rules) < len(cands), "the rules reject some teacher answers")

# %% [markdown]
# ## 3 · Grader filter (6')
#
# A rule cannot see that the teacher wrote 14 days when the applicant asked for a month. The grader reads the
# application: the longest type phrase and the longest duration phrase it contains (`D.TYPE_WORDS`,
# `D.DAY_WORDS`, for every language), the zone named by code or by place, a missing document, and then the
# decision the published rules give. Every field of the answer must agree.
#
# ✏️ **Exercise** · Complete `grade(text, answer)`; `longest_match` is given.

# %%
def longest_match(text, table):
    """The key whose longest phrase occurs in text, over every language of a D.*_WORDS table."""
    best, key = 0, None
    for lang in table.values():
        for k, phrases in lang.items():
            for ph in phrases:
                if ph in text and len(ph) > best:
                    best, key = len(ph), k
    return key


def zone_in(text):
    for z, (en, ar) in E.ZONES.items():
        if re.search(rf"\b{z}\b", text) or en in text or ar in text:
            return z
    return None


def grade(text, answer):
    rec = E.parse_record(answer)
    if not rec:
        return False
    # BEGIN SOLUTION
    ptype, days, zone = longest_match(text, D.TYPE_WORDS), longest_match(text, D.DAY_WORDS), zone_in(text)
    missing = any(ph in text for lang in D.DOC_WORDS.values() for ph in lang[False])
    want = E.decide(ptype, zone, days, not missing) if ptype and zone and days else None
    return rec["type"] == ptype and rec["days"] == days and rec["zone"] == zone and rec["decision"] == want
    # END SOLUTION


# %%
try:
    after_grader = [c for c in after_rules if grade(c["text"], c["answer"])]
except NotImplementedError:
    keep = set(E.reference("d1_3")["after_grader"])
    after_grader = [c for c in after_rules if c["id"] in keep]
print(len(after_grader), "of", len(after_rules), "pass the grader")
print("rejected by the grader, by language:", Counter(c["lang"] for c in after_rules if c not in after_grader))
E.check(len(after_grader) < len(after_rules), "the grader rejects answers the rules let through")

# %% [markdown]
# ## 4 · Near-duplicates (4')
#
# The pool holds requests sent twice with a changed space or full stop. Near-duplicates give one application
# double weight. `E.near_duplicates(texts, threshold)` compares character 5-gram sets.
#
# ✏️ **Exercise** · Remove the second item of every pair at similarity 0.9 or above.

# %%
pairs = E.near_duplicates([c["text"] for c in after_grader], threshold=0.9)


def dedupe(cands, pairs):
    # BEGIN SOLUTION
    drop = {j for i, j, s in pairs}
    return [c for k, c in enumerate(cands) if k not in drop]
    # END SOLUTION


# %%
try:
    deduped = dedupe(after_grader, pairs)
except NotImplementedError:
    keep = set(E.reference("d1_3")["deduped"])
    deduped = [c for c in after_grader if c["id"] in keep]
print(len(pairs), "near-duplicate pairs;", len(deduped), "left")
E.check(len(deduped) == len(after_grader) - len({j for _, j, _ in pairs}), "every second copy removed")

# %% [markdown]
# ## 5 · Leakage against the evaluation set, then coverage (5')
#
# An evaluation item that also sits in the tuning data measures memory, not skill. `E.leaks(texts, eval_texts,
# threshold)` returns `(i, k, similarity)` for every training text i that is a near-copy of evaluation text k.
#
# ✏️ **Exercise** · Remove the leaks and write the leakage report: how many, which evaluation items, and the
# threshold you used.

# %%
found = E.leaks([c["text"] for c in deduped], [e["text"] for e in EVAL], threshold=0.9)


def remove_leaks(cands, found):
    """The candidates without the leaked ones, and the leakage report."""
    # BEGIN SOLUTION
    leaked = {i for i, k, s in found}
    clean = [c for i, c in enumerate(cands) if i not in leaked]
    report = {"threshold": 0.9, "method": "character 5-gram Jaccard", "leaks": len(found),
              "eval_items": sorted(EVAL[k]["id"] for _, k, _ in found), "kept": len(clean)}
    return clean, report
    # END SOLUTION


# %%
try:
    clean, report = remove_leaks(deduped, found)
except NotImplementedError:
    ref = E.reference("d1_3")
    clean, report = [c for c in deduped if c["id"] in set(ref["clean"])], ref["report"]
print(report)
E.write_jsonl(E.ARTIFACTS / "teacher_filtered.jsonl", [{"id": c["id"], "prompt": c["text"], "answer": c["answer"]} for c in clean])
E.write_jsonl(E.ARTIFACTS / "leakage_report.jsonl", [report])
E.check(report["leaks"] >= 1, "the pool leaks evaluation items")

# %% [markdown]
# 🔍 **Look at** the funnel: 200 answers, then rules, grader, duplicates and leaks. A filter that removes
# nothing is either unnecessary or broken; one that removes most of the data says the teacher is the wrong teacher.

# %%
E.table([{"stage": "teacher answers", "kept": len(cands)}, {"stage": "rules", "kept": len(after_rules)},
         {"stage": "grader", "kept": len(after_grader)}, {"stage": "near-duplicates", "kept": len(deduped)},
         {"stage": "leakage", "kept": len(clean)}])

# %% [markdown]
# 🔍 **Look at** coverage. The filters keep correct answers; they do not keep the mix of languages. Compare each
# language's share of the requests with its share of what the rules and the grader kept, and work out how many more
# Gulf-dialect candidates a quota of 25% of 400 examples would need at the teacher's Gulf pass rate.

# %%
cover = [{"language": L, "requests": sum(c["lang"] == L for c in cands),
          "kept": sum(c["lang"] == L for c in after_grader),
          "share of requests": round(sum(c["lang"] == L for c in cands) / len(cands), 2),
          "share kept": round(sum(c["lang"] == L for c in after_grader) / max(1, len(after_grader)), 2)}
         for L in ("en", "msa", "gulf")]
E.table(cover)
g = next(r for r in cover if r["language"] == "gulf")
rate = g["kept"] / max(1, g["requests"])
print(f"Gulf pass rate {rate:.2f}; for 100 Gulf examples (25% of 400): about {round((100 - g['kept']) / max(rate, 0.01))} more candidates")

# %% [markdown]
# ## ✱ Stretch · Against the hidden truth
#
# `data/reference/pool_truth.jsonl` has the correct record of every pool request (participants of a real project
# never have this). How many of the answers each stage kept are wrong?

# %%
# BEGIN SOLUTION
truth = {t["id"]: t["gold"] for t in E.read_jsonl("reference/pool_truth.jsonl")}
for stage, rows in (("teacher", cands), ("rules", after_rules), ("grader", after_grader)):
    wrong = sum(E.parse_record(c["answer"]) != truth[c["id"]] for c in rows)
    print(f"{stage}: {wrong} wrong of {len(rows)}")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Name a teacher error the rule filter cannot catch, and the check that does.
# 2. Why is a near-copy of an evaluation item worse than a duplicate inside the training set?
# 3. What must you check about the teacher before you use its outputs at all?
#
# <details><summary>Answers</summary>
#
# 1. A consistent record for the wrong duration (a month read as two weeks): only a check against the application finds it.
# 2. It inflates the score you report, not just the weight of one example.
# 3. Its licence and acceptable-use terms, including whether its outputs may train another model.
# </details>
#
# **Carry forward.** `artifacts/teacher_filtered.jsonl` and `artifacts/leakage_report.jsonl`. Lab 4.1 filters a
# larger set of teacher answers with the same checks.
