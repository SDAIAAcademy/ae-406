# Post-Training Open Models on Domain Data: labs

Hands-on notebooks for the SDAIA Academy course **AE-406 Post-Training Open Models on Domain Data (التدريب اللاحق للنماذج المفتوحة على بيانات المجال)**. Every lab post-trains or evaluates the permit-decision drafting model of **a fictional coastal permits authority (the case organisation)** («هيئة افتراضية لتصاريح السواحل»), which issues bilingual permits for beach kiosks, coastal events, boat moorings, marine works and beach camping. Each lab starts from a supplied dataset, checkpoint or log, so none depends on another lab of the same day.

## Two tiers, one code path

| Tier | Where | Models | What is downloaded |
|---|---|---|---|
| `tiny` | a laptop processor, or a Colab CPU runtime | the course's own small decoders in `models/`: `tiny-base` (0.43 million parameters, stands in for a 0.5-billion-parameter instruction model) and `tiny-teacher` (1.4 million, stands in for the larger teacher), in the Llama layout, with a 1,024-entry tokeniser trained on the synthetic data | nothing |
| `hub` | a free Colab GPU runtime | `AE406_BASE` (default `Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0) and `AE406_TEACHER` (default `Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0) | the two models, into the notebook runtime only |

`post.tier()` picks `hub` on a GPU and `tiny` otherwise; `AE406_TIER` forces one. Labs 2.1 to 2.3 and all of Days 3 and 4 always use the tiny tier, because their provided checkpoints, adapters and runs were made from the course's small models (and Lab 4.1 needs a teacher that shares the student's tokeniser). The small models were trained by the course authors from the synthetic data (`_tools/pretrain.py`); the provided runs and checkpoints by `_tools/make_runs.py`. The recipes of Labs 2.1, 2.3, 4.1 and 4.2 were chosen before their provided runs, over three seeds on selection sets no lab reports on (`_tools/retune.py`; the choices and results are in `runs/retune.json`). The course verified the tiny tier on a laptop processor; the hub tier is the same code with a larger model and was not run by the course authors.

## Quick start

**Google Colab**
1. Open a notebook from the [course page](https://sdaiaacademy.github.io/ae-406/), or directly: `https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/<notebook>.ipynb`.
2. Choose a GPU runtime for the hub tier, or keep the CPU runtime for the tiny tier.
3. Run the first cell. It clones this repository and installs `requirements-colab.txt`.

**Local**
```bash
git clone https://github.com/SDAIAAcademy/ae-406
cd ae-406/labs
uv sync                        # creates the environment from pyproject.toml (uv.lock pins every version)
uv run jupyter lab
```
Run `00_setup_check.ipynb` once before Day 1. Set `AE406_QUICK=1` for a few minutes per lab on a processor: fewer steps and fewer evaluation items, the same code.

**Optional key.** Lab 1.1 and the baseline of Lab 4.4 use a hosted model when `AE406_API_KEY` is set (a free OpenRouter key; see `.env.example`). Without a key they replay a scripted stand-in whose answers are frozen in `data/standin/`, and every table says which was used.

## Notebooks

| Day | Session | Notebook |
|---|---|---|
| 0 | Setup | [`00_setup_check.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/00_setup_check.ipynb) |
| 1 | Baselines and the gap | [`D1_1_baselines.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_1_baselines.ipynb) |
| 1 | Three mixtures | [`D1_2_mixtures.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_2_mixtures.ipynb) |
| 1 | Teacher examples | [`D1_3_teacher_data.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_3_teacher_data.ipynb) |
| 1 | Memory budget (AI-off) | [`D1_4_memory.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_4_memory.ipynb) |
| 2 | Read the archive first | [`D2_1_continued_pretraining.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_1_continued_pretraining.ipynb) |
| 2 | How much data? | [`D2_2_learning_curves.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_2_learning_curves.ipynb) |
| 2 | Refusals against over-refusals | [`D2_3_safety_shares.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_3_safety_shares.ipynb) |
| 2 | Read a sharded run | [`D2_4_sharded_run.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_4_sharded_run.ipynb) |
| 3 | Pairs from edits | [`D3_1_preference_pairs.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_1_preference_pairs.ipynb) |
| 3 | Short DPO | [`D3_2_dpo.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_2_dpo.ipynb) |
| 3 | Reward and loop | [`D3_3_verifiable_reward.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_3_verifiable_reward.ipynb) |
| 3 | Repair a reward | [`D3_4_reward_hacking.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_4_reward_hacking.ipynb) |
| 4 | Distil the probabilities | [`D4_1_distil_tokens.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_1_distil_tokens.ipynb) |
| 4 | Trace tuning | [`D4_2_trace_tuning.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_2_trace_tuning.ipynb) |
| 4 | Merge | [`D4_3_merging.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_3_merging.ipynb) |
| 4 | Four slices | [`D4_4_slices.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_4_slices.ipynb) |

Exercises are marked **✏️ Exercise** and raise `NotImplementedError` until you fill them in. Most are followed by a safety net that supplies the reference result from `data/reference/`, so the rest of the notebook runs when an exercise is skipped. Where the exercise is the training run itself (Lab 4.2), the later steps stop with a message until it is done; Labs 2.1 and 4.1 compare provided runs after the participant's own short one. Complete versions are in `solutions/`. Cells marked **✱ Stretch** are optional. Self-checks print `ok:` or stop with the reason.

**AI policy.** Lab 1.4 is AI-off. In the other labs an assistant may explain an error; it does not write training or reward code.

Labs write their results into `artifacts/`, which git ignores. Delete `artifacts/` before running the course's `academy check`.

The notebooks are generated from the percent-format sources in `_src/` by `_tools/py2nb.py` (`uv run python _tools/py2nb.py` from `labs/`), which also writes the solutions. Edit the sources, not the notebooks.

## The case study: a coastal permits authority

Synthetic and deterministic (`prepare_data.py`, seed 406); no real personal data. The mobile numbers and ID numbers in some applications are random digits planted for the personal-data screen.

| Data | File | Contents |
|---|---|---|
| Training records | `data/permits_train.jsonl` | 3,000 applications in English, Modern Standard Arabic and Gulf dialect with the decision record of their date (2024-06 to 2026-10) |
| Evaluation set | `data/eval_200.jsonl` | 200 applications decided under the current rules: 80 English, 70 MSA, 50 Gulf dialect |
| Validation set | `data/val_100.jsonl` | 100 applications for choosing settings |
| Unlabelled pool | `data/pool_600.jsonl` | 600 applications for teacher labelling and distillation |
| Decision-letter archive | `data/archive_letters.jsonl`, `data/archive_heldout.jsonl` | 4,000 unlabelled decision letters in English, MSA and Gulf dialect for continued pre-training, and 300 held-out letters for perplexity |
| General instructions | `data/general_instructions.jsonl` | 3,000 bilingual instructions from three sources with their licences |
| General and safety checks | `data/general_check.jsonl`, `data/safety_check.jsonl` | 100 general items; 60 safety items, 40 to refuse and 20 harmless look-alikes |
| Officer edits | `data/officer_edits.jsonl` | 140 drafts and what the officer saved; 20 with a second officer's judgement |
| Agent traces | `data/traces_300.jsonl` | 300 tool-call plans of the pilot permit agent with outcome and tool errors |
| Regulations | `data/regulations/` | zones, fees, decision rules and a dialect glossary, for retrieval |
| Model candidates | `data/candidates.json` | three published model shapes and their licences, for memory accounting |
| Sharded-run log | `data/sharded_run_log.jsonl` | **simulated** per-rank log of 300 steps on four GPUs |
| Baseline answers | `data/standin/` | the scripted stand-in's answers, prompt only and with retrieval |
| Provided checkpoints | `models/` | `tiny-sft` (the base fully tuned on the 80/20 mixture, stale turtle-beach labels included) and `tiny-v1` (`tiny-sft` with a DPO adapter on the officers' pairs, merged), each with its `training_log.json`; `tiny-cpt` (the base after continued pre-training on the letter archive) |
| Provided runs | `runs/` | the mixture runs, the continued pre-training runs, the learning-curve runs, the safety-share adapters, the distilled students, the hacked reinforcement learning run, the trace runs with every plan, task adapters and the preference pairs, all real runs of the course's small models; `retune.json`, the recipe choices of four labs |

The trainer's answer key, with every planted problem and the lab that finds it, is `solutions/answer_key.md`.
