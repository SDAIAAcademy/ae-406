# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17"]
# ///

# %% [markdown]
# # Lab 4.1 · Distil the probabilities
#
# Day 4 · Session 1 (Distilling probabilities: token-level and on-policy distillation) · 25 min.
#
# AE-310 distilled a behaviour by tuning a student on a teacher's filtered answers: one target token at each
# position. Here the student learns the teacher's whole next-token distribution at every position instead. You look
# at what that distribution holds, write the loss, run a short distillation, and compare two provided students
# trained on the same 400-odd filtered answers for the same steps: one on the answers, one on the probabilities.
#
# **Reference state.** `models/nawras-base` (student), `models/nawras-teacher`, the teacher's answers on the pool with
# the filter's verdict (`runs/distil/teacher_answers.jsonl`), and the two provided students in `runs/distil/`.
# Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · The filtered teacher answers, by language (3')
# - [ ] 2 · One position, two targets: the teacher's distribution and its temperature (5')
# - [ ] 3 · Write the token-level loss (6')
# - [ ] 4 · A short run, then the two provided students on quality, latency and cost (7')
# - [ ] 5 · When the token level is worth its cost (4')
# - [ ] ✱ Stretch · A few steps of on-policy distillation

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

import torch
import torch.nn.functional as F

import ecpa as E
import post as P

# %% [markdown]
# ## 1 · The filtered answers (3')
#
# The teacher answered the unlabelled pool after the near-copies of evaluation items were removed. The rules and the
# grader from AE-310 kept the answers marked `kept`. This lab uses the course's small models, so it runs in the
# tiny tier on any machine.

# %%
ROWS = E.read_jsonl(E.RUNS / "distil" / "teacher_answers.jsonl")
KEPT = [(r["text"], r["answer"]) for r in ROWS if r["kept"]]
E.table([{"language": L, "answers": sum(r["lang"] == L for r in ROWS),
          "kept": sum(r["lang"] == L and r["kept"] for r in ROWS)} for L in ("en", "msa", "gulf")])
student, tok = P.load("nawras-base", "tiny")
teacher, _ = P.load("nawras-teacher", "tiny")
print("one tokeniser for both:", student.config.vocab_size == teacher.config.vocab_size == tok.vocab_size)

# %% [markdown]
# ## 2 · One position, two targets (5')
#
# Take pool request PL-0001: three months («ثلاث شهور») of marine works, in Gulf dialect. The teacher's answer says
# 14 days and failed the grader. Look at the position where the teacher writes the first digit of the duration.
# Sequence-level distillation trains the student on the one token the teacher wrote there. Token-level distillation
# trains it on the whole distribution, softened by a temperature T: `softmax(logits / T)`.
#
# ✏️ **Exercise** · Write `soften(logits, T)` and print the teacher's five most likely tokens at that position, at
# T = 1 and T = 2.

# %%
ROW = next(r for r in ROWS if r["id"] == "PL-0001")
ids, labels, mask = P.collate(P.encode_pairs(tok, [(ROW["text"], ROW["answer"])]), tok.pad_id)
with torch.no_grad():
    t_logits = teacher(input_ids=ids, attention_mask=mask).logits[0, :-1]
ans = tok.answer_ids(ROW["answer"])
k = next(j for j in range(len(ans)) if tok.decode(ans[:j]).endswith('"days":'))
pos = len(tok.prompt_ids(ROW["text"])) + k - 1          # this position predicts the first digit of "days"
print("teacher's answer:", ROW["answer"], "| kept:", ROW["kept"])
print("teacher wrote:", repr(tok.tok.id_to_token(labels[0, pos + 1].item())))


def soften(logits, T):
    # BEGIN SOLUTION
    return F.softmax(logits / T, -1)
    # END SOLUTION


# %%
try:
    for T in (1.0, 2.0):
        p = soften(t_logits[pos], T)
        top = p.topk(5)
        print(f"T={T}:", [(tok.tok.id_to_token(i.item()), round(v.item(), 3)) for v, i in zip(top.values, top.indices)])
except NotImplementedError:
    print("✏️ write soften() to see the teacher's distribution")

# %% [markdown]
# ## 3 · The token-level loss (6')
#
# At every answer position, the loss is the Kullback-Leibler divergence from the teacher's softened distribution to
# the student's, KL(teacher ‖ student), averaged over answer tokens and multiplied by T² so that its gradients keep
# the same size as T changes (Hinton et al., 2015). Prompt positions are skipped: their labels are -100.
#
# ✏️ **Exercise** · Write `token_kl(student_logits, teacher_logits, labels, T)` and check it against `P.token_kl`.

# %%
def token_kl(s_logits, t_logits, labels, T=2.0):
    # BEGIN SOLUTION
    s = F.log_softmax(s_logits[:, :-1] / T, -1)
    t = F.log_softmax(t_logits[:, :-1] / T, -1)
    keep = (labels[:, 1:] != -100).float()
    kl = (t.exp() * (t - s)).sum(-1)
    return (kl * keep).sum() / keep.sum() * T ** 2
    # END SOLUTION


# %%
ids, labels, mask = P.collate(P.encode_pairs(tok, KEPT[:16]), tok.pad_id)
with torch.no_grad():
    s_l, t_l = student(input_ids=ids, attention_mask=mask).logits, teacher(input_ids=ids, attention_mask=mask).logits
ref = P.token_kl(s_l, t_l, labels, 2.0).item()
try:
    mine = token_kl(s_l, t_l, labels, 2.0).item()
except NotImplementedError:
    mine = ref
print("your loss", round(mine, 4), "| P.token_kl", round(ref, 4))
E.check(abs(mine - ref) < 1e-4, "the two losses agree")

# %% [markdown]
# ## 4 · A short run, then the provided students (7')
#
# `P.distil` trains with this loss on the kept answers, with a fifth of each batch replaying general instructions
# under the plain next-token loss. Run it briefly to see the loss fall. Then read the two provided students: the same
# kept answers, the same 400 steps, learning rate and replay; one trained on the answers (sequence level), one on the
# teacher's probabilities (token level).

# %%
REPLAY = [(g["prompt"], g["answer"]) for g in E.read_jsonl("general_instructions.jsonl") if "NC" not in g["licence"]]
log = P.distil(student, teacher, tok, KEPT, steps=E.pick(100, 20), lr=2e-3, batch=16, temperature=2.0,
               replay=REPLAY, replay_share=0.2, log_every=5)
print("loss: first", log[0]["smooth"], "| last", log[-1]["smooth"])

# %%
S = {k: E.read_json(E.RUNS / "distil" / f"{k}.json") for k in ("sequence", "token")}
EVAL = E.read_jsonl("eval_200.jsonl")
T = E.read_json(E.RUNS / "distil" / "teacher.json")
E.table([{"model": f"{k} student", "steps": r["recipe"]["steps"], "exact": r["exact"], **r["by_lang"], "general": r["general"]}
         for k, r in S.items()] + [{"model": "teacher", "steps": "", "exact": T["exact"], **T["by_lang"], "general": ""}])
d = E.paired_bootstrap(S["sequence"]["per_item"], S["token"]["per_item"])
print("token minus sequence, 200 items:", d)

# %% [markdown]
# Speed and cost depend on the model's size, not on how it was trained, so both students cost the same to serve.
# Measure one student and the teacher on a few requests, one request at a time.
#
# ✏️ **Exercise** · Write `cost_per_1000(latency_ms)`: SAR per 1,000 requests on a processor server at
# `E.ASSUMED["cpu_server_hour_sar"]`, one request at a time.

# %%
def cost_per_1000(latency_ms):
    # BEGIN SOLUTION
    return latency_ms / 1000 * 1000 / 3600 * E.ASSUMED["cpu_server_hour_sar"]
    # END SOLUTION


# %%
probe = [e["text"] for e in EVAL[: E.pick(20, 5)]]
lat_s, lat_t = P.latency_ms(student, tok, probe), P.latency_ms(teacher, tok, probe)
try:
    E.table([{"model": "student", "ms per request": round(lat_s), "SAR per 1,000": round(cost_per_1000(lat_s), 3)},
             {"model": "teacher", "ms per request": round(lat_t), "SAR per 1,000": round(cost_per_1000(lat_t), 3)}])
except NotImplementedError:
    print("✏️ write cost_per_1000(); latency student", round(lat_s), "ms | teacher", round(lat_t), "ms")
E.write_jsonl(E.ARTIFACTS / "d4_1_distil.jsonl", [{"student": k, "exact": r["exact"], "by_lang": r["by_lang"],
                                                    "general": r["general"]} for k, r in S.items()]
              + [{"token_minus_sequence": d, "latency_ms": {"student": lat_s, "teacher": lat_t}}])

# %% [markdown]
# ## 5 · When the token level is worth its cost (4')
#
# Token-level distillation runs the teacher forward on every training batch and needs the teacher's vocabulary to be
# the student's. Answer in a markdown cell: for the Nawras capstone, with a 7-billion teacher and a 1-billion student
# from another model family, which kind of distillation can you use, and why?
#
# ## ✱ Stretch · On-policy distillation
#
# In on-policy distillation the student writes its own answers and the teacher scores every token of them (Agarwal et
# al., 2024). The student then learns to recover from its own mistakes, not only to copy the teacher's path. Run a few
# steps with half of the batches on-policy and compare the time per step with your run in step 4.

# %%
# BEGIN SOLUTION
on = P.distil(student, teacher, tok, KEPT, steps=E.pick(40, 6), lr=1e-3, batch=8, temperature=2.0,
              replay=REPLAY, replay_share=0.25, on_policy=0.5, log_every=2)
print("seconds per step: off-policy", round(log[-1]["seconds"] / log[-1]["step"], 2),
      "| half on-policy", round(on[-1]["seconds"] / on[-1]["step"], 2))
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. What does the teacher's distribution tell the student that the teacher's answer does not?
# 2. Why multiply the loss by T²?
# 3. Why can a student from another model family not learn the teacher's token distribution directly?
#
# <details><summary>Answers</summary>
#
# 1. How sure the teacher is, and which other tokens it found plausible: a ranking of the wrong answers, not only the
#    right one.
# 2. Softening by T shrinks the gradients by about 1/T²; the factor keeps the loss on the same scale for any T.
# 3. Its vocabulary differs, so the two distributions are over different tokens. Use sequence-level distillation, or
#    a method that aligns the two vocabularies.
# </details>
#
# **Carry forward.** `artifacts/d4_1_distil.jsonl`; Lab 4.4 compares the release candidate on the same slices.
