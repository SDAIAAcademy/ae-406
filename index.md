---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.5.1"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/index.html"
---

# Post-Training Open Models on Domain Data

التدريب اللاحق للنماذج المفتوحة على بيانات المجال

AI Engineering Track · 4 teaching days + capstone day · 26 hours · Level 400

Post-train small open-weight models on domain data, and prove with paired evidence that the result beats prompting and retrieval without losing general ability, safety or Arabic quality

Participants post-train open-weight models on domain data and prove the result is worth serving. For a fictional coastal permits authority they turn synthetic bilingual permit records, an archive of unlabelled decision letters, officer edits and agent traces into training data. They continue pre-training on domain text, plan labelled data from learning curves, keep refusals without over-refusal, run sharded supervised tuning, preference optimisation and a short reinforcement learning loop with verifiable rewards, distil a teacher's token probabilities into a small student and tune on filtered agent traces. Each model is compared with its base and a prompting and retrieval baseline, for task gains and for regressions in general ability, safety and Arabic quality. The course assumes supervised tuning, adapters, retrieval, distillation and leakage in outline; a one-slide refresher recalls them on Day 1.

**Who it is for:** Practitioners. Engineers who have completed the level 300 core and the practicum, or can show equivalent work: an AI system they built, operated and defended in review.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with a short revision list before Day 1 and a tracked follow-up task

## The case study

**A coastal permits authority.** The case organisation is a fictional coastal permits authority that issues bilingual permits for beach kiosks, coastal events, boat moorings, marine works and beach camping in eight zones, two of them protected. Its permit-decision drafting model must turn an application written in English, Modern Standard Arabic or Gulf dialect into a decision record: type, zone, days, fee and decision. Participants measure prompting and retrieval baselines, build tuning mixtures from 3,000 permit records, teacher outputs and general bilingual instructions, account for memory and sharding, tune fully and with adapters, turn 140 officer edits into preference pairs, run a verifiable-reward loop and repair its exploit, distil a teacher, tune on 300 filtered agent traces, merge task adapters, and evaluate every model against its base and the baseline on task, general, safety and dialect slices. All data is synthetic and generated with a fixed seed; the labs run on a laptop processor on the course's own small models, and on a free notebook GPU with a small open-weight model.

## The course

### Day 1: Data decides the result

Slides: https://sdaiaacademy.github.io/ae-406/slides/day1.md

- **Session 1: When post-training beats prompting and retrieval**
  - Measure prompt-only and retrieval baselines field by field
  - State the gap to a quality target as the case for tuning
  - Compare the cost of training once with the cost of serving every request
  - [Lab 1.1: Baselines and the gap](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_1_baselines.ipynb)
- **Session 2: Data mixtures against forgetting**
  - Screen data sources for licence terms and personal data
  - Build tuning mixtures at stated ratios
  - Predict and check which mixture forgets least
  - [Lab 1.2: Three mixtures](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_2_mixtures.ipynb)
- **Session 3: Synthetic data: correctness and coverage**
  - Filter teacher answers with rules and a grader, and measure leakage against the evaluation set
  - Measure what the filters do to each slice's share of the data
  - Plan quotas and label-preserving generation for a weak slice
  - [Lab 1.3: Teacher examples](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_3_teacher_data.ipynb)
- **Session 4: Memory and compute accounting**
  - Compute training memory per parameter for full, adapter and quantised-adapter tuning
  - Check the arithmetic against a measured optimiser
  - Choose a model size and set-up that fit a memory budget
  - [Lab 1.4: Memory budget](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_4_memory.ipynb)

### Day 2: Supervised tuning at scale

Slides: https://sdaiaacademy.github.io/ae-406/slides/day2.md

- **Session 1: Continued pre-training on domain text**
  - Measure a model's perplexity on domain text and on general text
  - Run continued pre-training with a re-warmed schedule and general replay
  - Decide from tuned results whether reading the domain pays
  - [Lab 2.1: Read the archive first](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_1_continued_pretraining.ipynb)
- **Session 2: How much data: learning curves for tuning**
  - Build a learning curve from nested subsets and a fixed recipe
  - Fit the score against the logarithm of the data and predict the records a target needs
  - Choose which records to label from the curve by language
  - [Lab 2.2: How much data?](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_2_learning_curves.ipynb)
- **Session 3: Safety after tuning: refusals against over-refusals**
  - Measure lost refusals and over-refusals after tuning
  - Compare mixtures with different shares of safety examples and harmless look-alikes
  - Choose the smallest safety share that meets both floors, and record it with its evidence
  - [Lab 2.3: Refusals against over-refusals](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_3_safety_shares.ipynb)
- **Session 4: Scaling out**
  - Explain what each kind of parallelism splits
  - Break a sharded run's step time into data, compute and communication
  - Estimate throughput and cost per thousand examples
  - [Lab 2.4: Read a sharded run](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_4_sharded_run.ipynb)

### Day 3: Preferences and rewards

Slides: https://sdaiaacademy.github.io/ae-406/slides/day3.md

- **Session 1: Preference data from expert edits**
  - Turn officer edits into chosen and rejected pairs
  - Drop edits that carry no preference
  - Measure agreement between officers with kappa
  - [Lab 3.1: Pairs from edits](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_1_preference_pairs.ipynb)
- **Session 2: Direct preference optimisation**
  - Write the DPO loss from log-probabilities
  - Run preference tuning from a supervised checkpoint
  - Compare rubric win rates before and after
  - [Lab 3.2: Short DPO](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_2_dpo.ipynb)
- **Session 3: Verifiable rewards**
  - Write a reward that code can verify
  - Run a short group-relative policy-gradient loop
  - Read reward and accuracy together
  - [Lab 3.3: Reward and loop](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_3_verifiable_reward.ipynb)
- **Session 4: Reward hacking**
  - Detect a reward exploit from logs and samples
  - Name the gap between what the reward checks and what is wanted
  - Repair the reward and show the exploit no longer pays
  - [Lab 3.4: Repair a reward](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_4_reward_hacking.ipynb)

### Day 4: Distillation, traces and the decision

Slides: https://sdaiaacademy.github.io/ae-406/slides/day4.md

- **Session 1: Distilling probabilities: token-level and on-policy distillation**
  - Write the token-level distillation loss with a temperature
  - Compare token-level with sequence-level distillation at the same data and steps
  - Choose a distillation method from the tokeniser, the budget and the student's errors
  - [Lab 4.1: Distil the probabilities](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_1_distil_tokens.ipynb)
- **Session 2: Training on agent traces**
  - Filter agent traces by outcome and by tool-call validity
  - Tune a model on the successful traces
  - Score plans by running them with the tools
  - [Lab 4.2: Trace tuning](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_2_trace_tuning.ipynb)
- **Session 3: Merging task adapters**
  - Express an adapter as a task vector
  - Merge two task vectors by averaging and by TIES
  - Measure interference against the separate adapters
  - [Lab 4.3: Merge](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_3_merging.ipynb)
- **Session 4: The release decision for a post-trained model**
  - Run task, general, safety and dialect slices on an adapted model
  - Apply a release rule agreed before the evaluation
  - Write a model card with a release recommendation
  - [Lab 4.4: Four slices](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_4_slices.ipynb)

### Capstone: Capstone project presentations

Slides: https://sdaiaacademy.github.io/ae-406/slides/capstone.md

## Capstone

A post-trained small model for one permits task or a public dataset, trained on provided GPU hours, with data card, training logs, evaluation against base and baseline, and model card, in a public repository whose README reports measured results, defended live

**What you submit:** A public GitHub repository link. Its README reports measured results against the base and the baseline; the repository holds the data card, the timestamped training and evaluation logs, the checkpoints or adapter, and the model card. In the live defence the participant re-runs one evaluation slice and explains the cause and a remedy of one regression the assessor picks.

**Rubric:**

- Decision and data: 25%
- Training: 25%
- Evaluation against base and baseline: 35%
- Model card: 15%

## Outcomes

- **LO1** Decide whether post-training is justified over prompting and retrieval for a task, and which method fits it, given baseline results, a quality target and serving cost limits (Performance) Evidence: a decision memo with the measured gap, the chosen method and the cost of training and serving
- **LO2** Build a validated tuning mixture of domain records, teacher-generated examples and general data with licence, deduplication and leakage checks, given synthetic permit records, officer edits, a general bilingual instruction set and an open-weight teacher model (Performance) Evidence: a versioned dataset with a data card, mixture ratios and a leakage report against the evaluation set
- **LO3** Configure post-training at scale, choosing whether to continue pre-training on domain text, full-parameter or adapter tuning, and a sharding strategy that fit a stated accelerator memory budget, given a memory limit, a GPU count, three candidate model sizes and an unlabelled domain archive (Applied) Evidence: a memory and throughput calculation, a training configuration with its learning-rate schedule, and loss and perplexity results from a completed run
- **LO4** Train with preference data or verifiable rewards and diagnose reward hacking in the result, given a supervised checkpoint, officer preference pairs and a schema-based reward (Performance) Evidence: run logs, rubric win rates before and after, and a documented fix for one reward exploit
- **LO5** Produce a small model by token-level and sequence-level distillation and by tuning on outcome-filtered agent traces that meets a latency and cost target, given a larger open-weight teacher that shares the student's tokeniser and 300 permit-agent traces (Performance) Evidence: a table of quality, latency and cost per thousand requests comparing the small model with the teacher
- **LO6** Evaluate an adapted model against its base and baseline and decide its release by a rule agreed in advance, covering task improvement and regressions in general ability, safety (refusals and over-refusals) and Arabic dialect quality, given the course evaluation suite with paired comparison (Performance) Evidence: an evaluation report with paired intervals and a model card stating a release recommendation

## Tools

- **Post-training library:** TRL with PEFT adapters, a plain PyTorch training loop
- **Sharded training:** PyTorch FSDP, DeepSpeed ZeRO
- **Open-weight models:** small open-weight instruction models, a larger open-weight teacher served locally or hosted
- **Inference engine for generation and evaluation:** vLLM, llama.cpp
- **Model merging:** mergekit, task arithmetic in a notebook
- **Evaluation harness:** Inspect, lm-evaluation-harness
- **Experiment tracking:** MLflow, TensorBoard
- **Compute:** a free notebook GPU for labs, Academy-provided multi-GPU hours for the capstone

## Prerequisites

- AE-310 Model Adaptation: Fine-Tuning, Distillation and Small Models
- AE-303 Evaluation-Driven Development for Language Model Applications
- Writes and debugs a training loop in a deep-learning framework
- Has tuned a model with adapters and evaluated it against its base
- Setup: a laptop with uv, or Google Colab. On a laptop the labs run on the course's small models in labs/models; on a Colab GPU they can use a small open-weight model downloaded into the runtime. Run 00_setup_check before Day 1; see labs/README.md.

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

---

SDAIA Academy · AI Engineering Track · Post-Training Open Models on Domain Data

Course version 2027.5.1 · engine 1.1.2 · built 2026-12-24 · commit 530565e
