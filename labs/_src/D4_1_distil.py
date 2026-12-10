# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 4.1 · Distil
#
# Day 4 · Session 1 (Distilling a teacher) · 25 min.
#
# The teacher writes good records but is too slow and too costly to answer every application on the authority's
# processor-only servers. You let it label the unlabelled pool, keep only the answers that pass Day 1's rules and
# grader, tune the small student on them, and put student and teacher side by side: quality, latency per request
# on this machine, and cost per thousand requests.
#
# **Reference state.** `models/nawras-teacher`, `models/nawras-base` (the student before tuning) and
# `data/pool_600.jsonl`. Nothing from another lab: the Day 1 checks are `E.passes_rules` and `E.grade`.
#
# The exercises in steps 2 and 3 are the filter and the training run themselves, so they have no safety net: the
# later steps measure the student you tune.
#
# **Tasks**
# - [ ] 1 · Teacher answers for the pool (4')
# - [ ] 2 · Filter them with the rules of Day 1 (4')
# - [ ] 3 · Tune the student on the filtered answers (7')
# - [ ] 4 · Quality and latency of student and teacher (6')
# - [ ] 5 · Cost per thousand requests (4')
# - [ ] ✱ Stretch · Tune a second student on the unfiltered answers and compare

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

import random

import ecpa as E
import post as P

EVAL = E.read_jsonl("eval_200.jsonl")
LEAKED = {e["text"].rstrip(". ") for e in EVAL}
POOL = [p for p in E.read_jsonl("pool_600.jsonl") if p["text"].rstrip(". ") not in LEAKED][: E.pick(560, 240)]
teacher, tok = P.load("nawras-teacher", "tiny")
print(len(POOL), "pool requests after removing evaluation near-copies | teacher:", P.n_params(teacher), "parameters")

# %% [markdown]
# ## 1 · Teacher answers (4')

# %%
answers = P.generate(teacher, tok, [p["text"] for p in POOL], max_new=60)
labelled = [{"prompt": p["text"], "answer": a} for p, a in zip(POOL, answers)]
print(labelled[0])

# %% [markdown]
# ## 2 · Filter (4')
#
# ✏️ **Exercise** · Keep the answers that pass both `E.passes_rules(answer)` and `E.grade(text, answer)`.

# %%
# BEGIN SOLUTION
kept = [r for r in labelled if E.passes_rules(r["answer"]) and E.grade(r["prompt"], r["answer"])]
# END SOLUTION
print(len(kept), "of", len(labelled), "kept")
E.check(0.5 * len(labelled) < len(kept) < len(labelled), "the filter removes some answers, not most")

# %% [markdown]
# ## 3 · Tune the student (7')
#
# The student is the small base. Mix the teacher's answers with general instructions (one in five) so that it
# keeps what it could do (Lab 1.2).
#
# ✏️ **Exercise** · Build the training pairs and tune the student fully for `STEPS` steps at learning rate `LR`.

# %%
STEPS, LR = E.pick(800, 400), E.pick(1e-3, 2e-3)
general = [g for g in E.read_jsonl("general_instructions.jsonl") if "NC" not in g["licence"]]
# BEGIN SOLUTION
rng = random.Random(406)
pairs = [(r["prompt"], r["answer"]) for r in kept]
pairs += [(g["prompt"], g["answer"]) for g in rng.sample(general, len(pairs) // 4)]
student, _ = P.load("nawras-base", "tiny")
log = P.sft(student, tok, pairs, steps=STEPS, lr=LR, batch=16, quiet=True)
# END SOLUTION
print(len(pairs), "pairs | final loss", log[-1]["smooth"])

# %% [markdown]
# ## 4 · Quality and latency (6')
#
# Latency is measured here, one request at a time, on this machine's processor: the median of `N_LAT` requests.

# %%
E.need(globals(), "student", "Finish step 3 (tune the student)")
N_LAT = E.pick(30, 10)
SUB = EVAL[:: E.pick(1, 2)]  # every item, or every second one in quick mode: all three languages either way
s_student = P.eval_task(student, tok, SUB)
s_teacher = P.eval_task(teacher, tok, SUB)
lat_student = P.latency_ms(student, tok, [e["text"] for e in EVAL[:N_LAT]], max_new=60)
lat_teacher = P.latency_ms(teacher, tok, [e["text"] for e in EVAL[:N_LAT]], max_new=60)
print(f"student: exact {s_student['exact']:.3f}, {lat_student:.0f} ms | teacher: exact {s_teacher['exact']:.3f}, {lat_teacher:.0f} ms")

# %% [markdown]
# ## 5 · Cost per thousand requests (4')
#
# One processor-only server answers requests one after another. `E.ASSUMED["cpu_server_hour_sar"]` is the course's
# assumed hourly price.
#
# ✏️ **Exercise** · Write `cost_per_1000(latency_ms)` and fill the table.

# %%
def cost_per_1000(latency_ms):
    # BEGIN SOLUTION
    return latency_ms / 1000 * 1000 / 3600 * E.ASSUMED["cpu_server_hour_sar"]
    # END SOLUTION


# %%
E.need(globals(), "student", "Finish step 3 (tune the student)")
rows = [{"model": name, "parameters": P.n_params(m), "exact": round(s["exact"], 3), "median ms": round(lat),
         "SAR per 1,000 requests": round(cost_per_1000(lat), 4)}
        for name, m, s, lat in (("student", student, s_student, lat_student), ("teacher", teacher, s_teacher, lat_teacher))]
E.table(rows)
E.write_jsonl(E.ARTIFACTS / "d4_1_distil.jsonl", rows)
E.check(lat_student < lat_teacher, "the student is faster")

# %% [markdown]
# 🔍 **Look at** the gap in quality against the gap in latency. A student that keeps most of the teacher's quality at a
# fraction of its latency is the point of distillation; a student that loses the hard slice (Gulf dialect, the
# turtle beach) may not be. Check by language before you decide.

# %%
E.need(globals(), "student", "Finish step 3 (tune the student)")
by = lambda s: {L: round(sum(s["per_item"][i] for i, x in enumerate(SUB) if x["lang"] == L) / max(1, sum(x["lang"] == L for x in SUB)), 3) for L in ("en", "msa", "gulf")}
print("student by language:", by(s_student), "| teacher:", by(s_teacher))

# %% [markdown]
# ## ✱ Stretch · Unfiltered
#
# Tune a second student on all the teacher's answers, unfiltered, with the same steps. Does the filter pay?

# %%
# BEGIN SOLUTION
raw_pairs = [(r["prompt"], r["answer"]) for r in labelled] + pairs[len(kept):]
student2, _ = P.load("nawras-base", "tiny")
P.sft(student2, tok, raw_pairs, steps=STEPS, lr=LR, batch=16, quiet=True)
s2 = P.eval_task(student2, tok, SUB)
print("unfiltered student: exact", round(s2["exact"], 3), "| by language:", by(s2))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why does the student train on the teacher's answers and not on the gold records?
# 2. Latency was measured on this laptop. What changes on the authority's server, and what does not?
# 3. When is distillation the wrong choice?
#
# <details><summary>Answers</summary>
#
# 1. The pool has no gold records: the teacher is how unlabelled applications become training data.
# 2. The absolute milliseconds change with the hardware and batching; the ratio between student and teacher mostly holds.
# 3. When the teacher is not much better than the baseline, or its licence forbids training on its outputs.
# </details>
#
# **Carry forward.** `artifacts/d4_1_distil.jsonl`: the quality, latency and cost table of LO5.
