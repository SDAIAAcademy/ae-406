# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 2.1 · Read the archive first
#
# Day 2 · Session 1 (Continued pre-training on domain text) · 25 min.
#
# The authority has 3,000 labelled records. It also has a larger archive of past decision letters that nobody
# labelled, and four letters in ten are in Gulf dialect. You measure how well the base model predicts that text.
# Then you continue its pre-training on the archive, with the learning rate warmed up again and general
# instructions replayed. You measure again. Last, you read whether supervised tuning from the new checkpoint beats
# tuning from the base when only 200 labelled records exist.
#
# **Reference state.** `models/tiny-base`, the archive (`data/archive_letters.jsonl`, `data/archive_heldout.jsonl`),
# the provided checkpoint `models/tiny-cpt` and the provided runs in `runs/cpt/`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · The archive: letters, languages and tokens (3')
# - [ ] 2 · Perplexity before: domain text by language, and general text (5')
# - [ ] 3 · Continued pre-training with a re-warmed learning rate and replay (8')
# - [ ] 4 · Perplexity after, and what replay protected (4')
# - [ ] 5 · Does reading pay? Tuning from the base against tuning from the checkpoint (5')
# - [ ] ✱ Stretch · The provided run without replay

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

# %% [markdown]
# ## 1 · The archive (3')
#
# This lab uses the course's small models, so it runs in the tiny tier on any machine. A letter is raw text: the
# application as it arrived, then the decision in prose. Nobody turned it into a record.

# %%
base, tok = P.load("tiny-base", "tiny")
LETTERS = E.read_jsonl("archive_letters.jsonl")
HELD = E.read_jsonl("archive_heldout.jsonl")
print(LETTERS[0]["text"], "\n")
E.table([{"language": L, "letters": sum(a["lang"] == L for a in LETTERS),
          "tokens": sum(len(tok.encode(a["text"])) for a in LETTERS if a["lang"] == L)} for L in ("en", "msa", "gulf")])
print("labelled records:", len(E.read_jsonl("permits_train.jsonl")), "| held-out letters:", len(HELD))

# %% [markdown]
# ## 2 · Perplexity before (5')
#
# Perplexity is the exponential of the mean next-token loss per token. Read it as the number of tokens the model is
# choosing between, on average, at each step. Lower is better. `P.perplexity(model, tok, texts)` reads texts as raw
# text, with no chat markers.
#
# ✏️ **Exercise** · Write `perplexities(model)`. Return the perplexity on the held-out letters of each language, and
# on the general check written as plain text (`GENERAL_TEXT`).

# %%
GENERAL = E.read_jsonl("general_check.jsonl")
GENERAL_TEXT = [g["prompt"] + " " + g["answer"] for g in GENERAL]


def perplexities(model):
    # BEGIN SOLUTION
    out = {L: round(P.perplexity(model, tok, [h["text"] for h in HELD if h["lang"] == L]), 2) for L in ("en", "msa", "gulf")}
    out["general"] = round(P.perplexity(model, tok, GENERAL_TEXT), 2)
    return out
    # END SOLUTION


# %%
try:
    before = perplexities(base)
except NotImplementedError:
    before = E.reference("d2_1")["before"]
E.table([{"model": "tiny-base", **before}])
E.check(before["gulf"] > 1000, "the base was never trained to predict raw domain text")

# %% [markdown]
# The numbers are huge because `tiny-base` was trained only to write answers, never to predict the words of an
# application. A real open-weight base read trillions of raw tokens first, so its perplexity on new domain text
# starts in the tens. The method is the same; the size of the drop is not.
#
# ## 3 · Continued pre-training (8')
#
# The base ended its own training with the learning rate decayed to almost zero. Continued pre-training warms the
# rate up again over the first 5% of steps, then decays it on a cosine (`P.lr_at`). A fifth of every batch replays
# general instructions, so the model keeps following instructions while it reads the archive.
#
# ✏️ **Exercise** · Print the learning rate at steps 0, 5, 15, 150 and 299 of a 300-step run at 1e-3. Then run
# `P.cpt` on the letters for `STEPS` steps: batch 32, learning rate 1e-3, and 20% replay of `REPLAY`.

# %%
STEPS = E.pick(300, 40)
REPLAY = [(g["prompt"], g["answer"]) for g in E.read_jsonl("general_instructions.jsonl") if "NC" not in g["licence"]]
own, _ = P.load("tiny-base", "tiny")


def read_archive():
    # BEGIN SOLUTION
    print({s: round(P.lr_at(s, 300, 1e-3), 6) for s in (0, 5, 15, 150, 299)})
    return P.cpt(own, tok, [a["text"] for a in LETTERS], steps=STEPS, lr=1e-3, batch=32,
                 replay=REPLAY, replay_share=0.2, log_every=10)
    # END SOLUTION


# %%
PROVIDED = E.read_json(E.RUNS / "cpt" / "cpt.json")
try:
    log = read_archive()
except NotImplementedError:
    own, _ = P.load("tiny-cpt", "tiny")
    log = PROVIDED["log"]
    print("using the provided checkpoint models/tiny-cpt")
print("smoothed loss: first", log[0]["smooth"], "| last", log[-1]["smooth"], "| steps", log[-1]["step"])
E.check(log[-1]["smooth"] < log[0]["smooth"], "the loss on the letters fell")

# %% [markdown]
# ## 4 · After: what the model learned, and what replay protected (4')
#
# Your run is short in quick mode. The provided checkpoint ran the full 300 steps with the same settings.

# %%
cpt, _ = P.load("tiny-cpt", "tiny")
try:
    after_own, after = perplexities(own), perplexities(cpt)
except NotImplementedError:
    after_own = after = PROVIDED["perplexity"]
E.table([{"model": "tiny-base", **before}, {"model": f"your run, {log[-1]['step']} steps", **after_own},
         {"model": "tiny-cpt, 300 steps", **after}])
g_base, g_cpt = P.eval_general(base, tok, GENERAL), P.eval_general(cpt, tok, GENERAL)
print("general check: base", g_base["accuracy"], "| tiny-cpt", g_cpt["accuracy"])
print("paired change:", E.paired_bootstrap(g_base["per_item"], g_cpt["per_item"]))
E.check(after["gulf"] < before["gulf"] / 100, "the checkpoint predicts Gulf-dialect letters far better")

# %% [markdown]
# ## 5 · Does reading pay? (5')
#
# The provided runs tune the base and the checkpoint the same way: the same 200 labelled records with a quarter as
# many general pairs, the same steps and learning rate. Both are scored on the 100 validation items.
#
# ✏️ **Exercise** · Compute the paired interval of checkpoint minus base on all validation items, and on the Gulf
# items only. Then write `pays`: `True` when an interval lies wholly above zero.

# %%
VAL = E.read_jsonl("val_100.jsonl")
R = {k: E.read_json(E.RUNS / "cpt" / f"sft_200_from_{k}.json") for k in ("base", "cpt")}
E.table([{"tuned from": k, "records": r["records"], "steps": r["steps"], "val exact": r["val_exact"], **r["val_by_lang"]}
         for k, r in R.items()])


def does_it_pay():
    # BEGIN SOLUTION
    d_all = E.paired_bootstrap(R["base"]["per_item"], R["cpt"]["per_item"])
    gulf = [i for i, x in enumerate(VAL) if x["lang"] == "gulf"]
    d_gulf = E.paired_bootstrap([R["base"]["per_item"][i] for i in gulf], [R["cpt"]["per_item"][i] for i in gulf])
    return d_all, d_gulf, d_all["lo"] > 0 or d_gulf["lo"] > 0
    # END SOLUTION


# %%
try:
    d_all, d_gulf, pays = does_it_pay()
except NotImplementedError:
    d_all, d_gulf, pays = (E.reference("d2_1")[k] for k in ("d_all", "d_gulf", "pays"))
print("all items:", d_all, "\nGulf items:", d_gulf, "\ncontinued pre-training pays here:", pays)
E.write_jsonl(E.ARTIFACTS / "d2_1_cpt.jsonl", [{"before": before, "after": after, "general_base": g_base["accuracy"],
                                                 "general_cpt": g_cpt["accuracy"], "d_all": d_all, "d_gulf": d_gulf,
                                                 "pays": pays}])

# %% [markdown]
# 🔍 **Look at** `pays`, then at the size of the interval. The provided runs use one seed. The course authors chose
# their recipe on 200 other applications over three other seeds, and there the checkpoint was behind by 0.04 on
# average (−0.09, −0.115 and +0.075 by seed). One paired run can point either way: repeat it over seeds before
# you pay for reading.
#
# ## ✱ Stretch · Without replay
#
# `runs/cpt/cpt_noreplay.json` read the same letters with the same settings and no general instructions in the
# batches. Compare its general check with the checkpoint's. What would you expect on a real model?

# %%
# BEGIN SOLUTION
path = E.RUNS / "cpt" / "cpt_noreplay.json"
if path.exists():
    nr = E.read_json(path)
    print("general check: with replay", PROVIDED["general"], "| without", nr["general"])
    print("perplexity without replay:", nr["perplexity"])
else:
    print("the run without replay is not provided in this version")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why is the learning rate warmed up again at the start of continued pre-training?
# 2. What does the replay share protect, and how do you see it in the numbers?
# 3. With 3,000 labelled records instead of 200, would you expect the gain from reading to grow or shrink?
#
# <details><summary>Answers</summary>
#
# 1. The base ended with a rate near zero and an optimiser state that does not fit the new text. A short warm-up
#    raises the rate gently, so the first large gradients on unfamiliar text do not wreck what the model knows.
# 2. Following general instructions. Compare the general check of the base and the checkpoint: replay should keep
#    the change small. The stretch shows the same run without it.
# 3. Shrink. Reading helps most where labelled data is scarce. With many labels, tuning alone learns the domain's
#    words too (Gururangan et al., 2020 saw the same pattern).
# </details>
#
# **Carry forward.** `artifacts/d2_1_cpt.jsonl`, and the checkpoint `models/tiny-cpt` for the capstone if your
# task has an archive of its own.
