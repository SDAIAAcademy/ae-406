<!-- academy:title -->
# Post-Training Open Models on Domain Data

التدريب اللاحق للنماذج المفتوحة على بيانات المجال

AI Engineering Track · SDAIA Academy · AE-406 · Level 400

Post-train small open-weight models on domain data, and prove with paired evidence that the result beats prompting and retrieval without losing general ability, safety or Arabic quality

Participants post-train open-weight models on domain data and prove the result is worth serving. For a fictional coastal permits authority they turn synthetic bilingual permit records, an archive of unlabelled decision letters, officer edits and agent traces into training data. They continue pre-training on domain text, plan labelled data from learning curves, keep refusals without over-refusal, run sharded supervised tuning, preference optimisation and a short reinforcement learning loop with verifiable rewards, distil a teacher's token probabilities into a small student and tune on filtered agent traces. Each model is compared with its base and a prompting and retrieval baseline, for task gains and for regressions in general ability, safety and Arabic quality. The course assumes supervised tuning, adapters, retrieval, distillation and leakage in outline; a one-slide refresher recalls them on Day 1.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with a short revision list before Day 1 and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/ae-406/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Decide whether post-training is justified over prompting and retrieval for a task, and which method fits it, given baseline results, a quality target and serving cost limits | Performance | a decision memo with the measured gap, the chosen method and the cost of training and serving |
| LO2 | Build a validated tuning mixture of domain records, teacher-generated examples and general data with licence, deduplication and leakage checks, given synthetic permit records, officer edits, a general bilingual instruction set and an open-weight teacher model | Performance | a versioned dataset with a data card, mixture ratios and a leakage report against the evaluation set |
| LO3 | Configure post-training at scale, choosing whether to continue pre-training on domain text, full-parameter or adapter tuning, and a sharding strategy that fit a stated accelerator memory budget, given a memory limit, a GPU count, three candidate model sizes and an unlabelled domain archive | Applied | a memory and throughput calculation, a training configuration with its learning-rate schedule, and loss and perplexity results from a completed run |
| LO4 | Train with preference data or verifiable rewards and diagnose reward hacking in the result, given a supervised checkpoint, officer preference pairs and a schema-based reward | Performance | run logs, rubric win rates before and after, and a documented fix for one reward exploit |
| LO5 | Produce a small model by token-level and sequence-level distillation and by tuning on outcome-filtered agent traces that meets a latency and cost target, given a larger open-weight teacher that shares the student's tokeniser and 300 permit-agent traces | Performance | a table of quality, latency and cost per thousand requests comparing the small model with the teacher |
| LO6 | Evaluate an adapted model against its base and baseline and decide its release by a rule agreed in advance, covering task improvement and regressions in general ability, safety (refusals and over-refusals) and Arabic dialect quality, given the course evaluation suite with paired comparison | Performance | an evaluation report with paired intervals and a model card stating a release recommendation |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Data decides the result | When post-training beats prompting and retrieval; Data mixtures against forgetting; Synthetic data: correctness and coverage; Memory and compute accounting | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Supervised tuning at scale | Continued pre-training on domain text; How much data: learning curves for tuning; Safety after tuning: refusals against over-refusals; Scaling out | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Preferences and rewards | Preference data from expert edits; Direct preference optimisation; Verifiable rewards; Reward hacking | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Distillation, traces and the decision | Distilling probabilities: token-level and on-policy distillation; Training on agent traces; Merging task adapters; The release decision for a post-trained model | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone project presentations |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**A fictional coastal permits authority (هيئة افتراضية لتصاريح السواحل)**: the case organisation, which issues bilingual permits for beach kiosks, coastal events, boat moorings, marine works and beach camping. Every lab post-trains or evaluates the authority's permit-decision drafting model (نموذج الصياغة), on synthetic, deterministic data: applications in English, Modern Standard Arabic and Gulf dialect, officer edits, agent traces and a rule change at a protected turtle beach; no real personal data.

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Baselines and the gap | [`D1_1_baselines.ipynb`](labs/D1_1_baselines.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_1_baselines.ipynb) |
| 1.2 | Day 1 · Session 2 | Three mixtures | [`D1_2_mixtures.ipynb`](labs/D1_2_mixtures.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_2_mixtures.ipynb) |
| 1.3 | Day 1 · Session 3 | Teacher examples | [`D1_3_teacher_data.ipynb`](labs/D1_3_teacher_data.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_3_teacher_data.ipynb) |
| 1.4 | Day 1 · Session 4 | Memory budget | [`D1_4_memory.ipynb`](labs/D1_4_memory.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_4_memory.ipynb) |
| 2.1 | Day 2 · Session 1 | Read the archive first | [`D2_1_continued_pretraining.ipynb`](labs/D2_1_continued_pretraining.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_1_continued_pretraining.ipynb) |
| 2.2 | Day 2 · Session 2 | How much data? | [`D2_2_learning_curves.ipynb`](labs/D2_2_learning_curves.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_2_learning_curves.ipynb) |
| 2.3 | Day 2 · Session 3 | Refusals against over-refusals | [`D2_3_safety_shares.ipynb`](labs/D2_3_safety_shares.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_3_safety_shares.ipynb) |
| 2.4 | Day 2 · Session 4 | Read a sharded run | [`D2_4_sharded_run.ipynb`](labs/D2_4_sharded_run.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_4_sharded_run.ipynb) |
| 3.1 | Day 3 · Session 1 | Pairs from edits | [`D3_1_preference_pairs.ipynb`](labs/D3_1_preference_pairs.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_1_preference_pairs.ipynb) |
| 3.2 | Day 3 · Session 2 | Short DPO | [`D3_2_dpo.ipynb`](labs/D3_2_dpo.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_2_dpo.ipynb) |
| 3.3 | Day 3 · Session 3 | Reward and loop | [`D3_3_verifiable_reward.ipynb`](labs/D3_3_verifiable_reward.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_3_verifiable_reward.ipynb) |
| 3.4 | Day 3 · Session 4 | Repair a reward | [`D3_4_reward_hacking.ipynb`](labs/D3_4_reward_hacking.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_4_reward_hacking.ipynb) |
| 4.1 | Day 4 · Session 1 | Distil the probabilities | [`D4_1_distil_tokens.ipynb`](labs/D4_1_distil_tokens.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_1_distil_tokens.ipynb) |
| 4.2 | Day 4 · Session 2 | Trace tuning | [`D4_2_trace_tuning.ipynb`](labs/D4_2_trace_tuning.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_2_trace_tuning.ipynb) |
| 4.3 | Day 4 · Session 3 | Merge | [`D4_3_merging.ipynb`](labs/D4_3_merging.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_3_merging.ipynb) |
| 4.4 | Day 4 · Session 4 | Four slices | [`D4_4_slices.ipynb`](labs/D4_4_slices.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_4_slices.ipynb) |
<!-- /academy:labs -->

## Capstone

A post-trained small model for one permits task or a public dataset, trained on provided GPU hours, with data card, training logs, evaluation against base and baseline, and model card, in a public repository whose README reports measured results, defended live

**Submission:** the link to a public GitHub repository, sent to the trainer before the deadline on the capstone day. It holds the data card, the training configuration and timestamped logs, the checkpoint or adapter, the evaluation script and outputs of all four slices, and the model card; the README reports the measured results.

## Before Day 1

Revise three topics: writing and debugging a training loop in a deep-learning framework, tuning a model with adapters and comparing it with its base, and evaluating a language model application on a fixed test set. Run [`labs/00_setup_check.ipynb`](labs/00_setup_check.ipynb) once, on your laptop or in Colab. The practice questions on the course page are a self-check: they are not supervised and carry no marks.

## Prerequisites

- AE-310 Model Adaptation: Fine-Tuning, Distillation and Small Models
- AE-303 Evaluation-Driven Development for Language Model Applications
- Writes and debugs a training loop in a deep-learning framework
- Has tuned a model with adapters and evaluated it against its base

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Post-training library:** TRL with PEFT adapters, a plain PyTorch training loop
- **Sharded training:** PyTorch FSDP, DeepSpeed ZeRO
- **Open-weight models:** small open-weight instruction models, a larger open-weight teacher served locally or hosted
- **Inference engine for generation and evaluation:** vLLM, llama.cpp
- **Model merging:** mergekit, task arithmetic in a notebook
- **Evaluation harness:** Inspect, lm-evaluation-harness
- **Experiment tracking:** MLflow, TensorBoard
- **Compute:** a free notebook GPU for labs, Academy-provided multi-GPU hours for the capstone
<!-- /academy:tools -->

<!-- academy:sources -->
## Sources

### Post-training methods

- [Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Rafailov et al. (2023). Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Shao et al. (2024). DeepSeekMath, which introduces Group Relative Policy Optimization](https://arxiv.org/abs/2402.03300)
- [Lambert et al. (2024). Tulu 3: Pushing Frontiers in Open Language Model Post-Training (reinforcement learning with verifiable rewards)](https://arxiv.org/abs/2411.15124)
- [Hinton, Vinyals and Dean (2015). Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Ilharco et al. (2022). Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)
- [Yadav et al. (2023). TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708)
- [Gururangan et al. (2020). Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964)
- [Ibrahim et al. (2024). Simple and Scalable Strategies to Continually Pre-train Large Language Models](https://arxiv.org/abs/2403.08763)
- [Biderman et al. (2024). LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)
- [Zhou et al. (2023). LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)
- [Qi et al. (2023). Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!](https://arxiv.org/abs/2310.03693)
- [Bianchi et al. (2023). Safety-Tuned LLaMAs: Lessons From Improving the Safety of Large Language Models that Follow Instructions](https://arxiv.org/abs/2309.07875)
- [Kim and Rush (2016). Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)
- [Agarwal et al. (2024). On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)

### Memory and scale

- [Rajbhandari et al. (2019). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [PyTorch documentation: FullyShardedDataParallel](https://docs.pytorch.org/docs/stable/fsdp.html)
- [Hugging Face Transformers documentation: Parallelism methods](https://huggingface.co/docs/transformers/perf_train_gpu_many)
- [DeepSpeed documentation: ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)
- [Korthikanti et al. (2022). Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)
- [Kaplan et al. (2020). Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)

### Libraries and tools

- [TRL documentation (Hugging Face)](https://huggingface.co/docs/trl/index)
- [PEFT documentation (Hugging Face)](https://huggingface.co/docs/peft/index)
- [mergekit (Arcee AI)](https://github.com/arcee-ai/mergekit)
- [vLLM documentation](https://docs.vllm.ai/)
- [Inspect (UK AI Security Institute)](https://inspect.aisi.org.uk/)
- [lm-evaluation-harness (EleutherAI)](https://github.com/EleutherAI/lm-evaluation-harness)
- [Qwen2.5-0.5B-Instruct model card and licence](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Qwen2.5-1.5B-Instruct model card and licence](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Qwen2.5-3B-Instruct model card and licence](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

### National references

- [Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf)
- [Implementing Regulation of the Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf)
- [Data Classification Policy (National Data Management Office)](https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf)
- [Principles of AI Ethics (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
- [Generative AI Guidelines for Government (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf)
<!-- /academy:sources -->
