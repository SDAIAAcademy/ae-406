---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.1.0"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/index.html"
---

# Post-Training Open Models on Domain Data

التدريب اللاحق للنماذج المفتوحة على بيانات المجال

AI Engineering Track · 4 teaching days + capstone day · 26 hours · Level 400

Post-train small open-weight models on domain data, and prove with paired evidence that the result beats prompting and retrieval without losing general ability, safety or Arabic quality

Participants post-train open-weight models on domain data and prove the result is worth serving. For the fictional Eastern Coast Permits Authority they turn synthetic bilingual permit records, officer edits and agent traces into tuning mixtures, then run full and sharded supervised tuning, preference optimisation, a short reinforcement learning loop with verifiable rewards, distillation from a larger teacher and tuning on filtered agent traces. Each model is compared with its base and a prompting and retrieval baseline, for task gains and for regressions in general ability, safety and Arabic quality. AE-310 covers single-GPU adapters and serving; this course goes beyond them.

**Who it is for:** Specialists. Engineers who have completed the level 300 core and the practicum, or can show equivalent work: an AI system they built, operated and defended in review.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

## The case study

**Eastern Coast Permits Authority.** The Eastern Coast Permits Authority is a fictional coastal authority that issues bilingual permits for beach kiosks, coastal events, boat moorings, marine works and beach camping in eight zones, two of them protected. Its permit-decision model, Nawras, must turn an application written in English, Modern Standard Arabic or Gulf dialect into a decision record: type, zone, days, fee and decision. Participants measure prompting and retrieval baselines, build tuning mixtures from 3,000 permit records, teacher outputs and general bilingual instructions, account for memory and sharding, tune fully and with adapters, turn 140 officer edits into preference pairs, run a verifiable-reward loop and repair its exploit, distil a teacher, tune on 300 filtered agent traces, merge task adapters, and evaluate every model against its base and the baseline on task, general, safety and dialect slices. All data is synthetic and generated with a fixed seed; the labs run on a laptop processor on the course's own small models, and on a free notebook GPU with a small open-weight model.

## The course

### Day 1: Data decides the result

Slides: https://sdaiaacademy.github.io/ae-406/slides/day1.md

- **Session 1: When post-training beats prompting and retrieval**
  - Measure prompt-only and retrieval baselines field by field
  - State the gap to a quality target as the case for tuning
  - Compare the cost of training once with the cost of serving every request
  - [Lab 1.1: Baselines and the gap (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_1_baselines.ipynb)
- **Session 2: Data mixtures against forgetting**
  - Screen data sources for licence terms and personal data
  - Build tuning mixtures at stated ratios
  - Predict and check which mixture forgets least
  - [Lab 1.2: Three mixtures (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_2_mixtures.ipynb)
- **Session 3: Synthetic data and its validation**
  - Generate teacher answers under the teacher's terms of use
  - Filter them with rules and a grader that each catch different faults
  - Measure near-duplication and leakage against the evaluation set
  - [Lab 1.3: Teacher examples (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_3_teacher_data.ipynb)
- **Session 4: Memory and compute accounting**
  - Compute training memory per parameter for full, adapter and quantised-adapter tuning
  - Check the arithmetic against a measured optimiser
  - Choose a model size and set-up that fit a memory budget
  - [Lab 1.4: Memory budget (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_4_memory.ipynb)

### Day 2: Supervised tuning

Slides: https://sdaiaacademy.github.io/ae-406/slides/day2.md

- **Session 1: Full tuning against adapters**
  - Run full and adapter tuning on the same data and step budget
  - Measure trainable parameters and training memory
  - Decide which the task score justifies
  - [Lab 2.1: Full or adapter (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_1_full_vs_adapter.ipynb)
- **Session 2: Hyperparameters that matter**
  - Read a loss curve for divergence, under-training and overfitting
  - Choose settings on validation, not on training loss
  - Spend one short run where the logs leave doubt
  - [Lab 2.2: Settings from logs (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_2_settings.ipynb)
- **Session 3: Forgetting and regressions**
  - Evaluate a tuned model on general, safety and task slices
  - Pair each item with the base model's answer
  - Report regressions with intervals, not anecdotes
  - [Lab 2.3: What got worse (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_3_regressions.ipynb)
- **Session 4: Scaling out**
  - Explain what each kind of parallelism splits
  - Break a sharded run's step time into data, compute and communication
  - Estimate throughput and cost per thousand examples
  - [Lab 2.4: Read a sharded run (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D2_4_sharded_run.ipynb)

### Day 3: Preferences and rewards

Slides: https://sdaiaacademy.github.io/ae-406/slides/day3.md

- **Session 1: Preference data from expert edits**
  - Turn officer edits into chosen and rejected pairs
  - Drop edits that carry no preference
  - Measure agreement between officers with kappa
  - [Lab 3.1: Pairs from edits (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_1_preference_pairs.ipynb)
- **Session 2: Direct preference optimisation**
  - Write the DPO loss from log-probabilities
  - Run preference tuning from a supervised checkpoint
  - Compare rubric win rates before and after
  - [Lab 3.2: Short DPO (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_2_dpo.ipynb)
- **Session 3: Verifiable rewards**
  - Write a reward that code can verify
  - Run a short group-relative policy-gradient loop
  - Read reward and accuracy together
  - [Lab 3.3: Reward and loop (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_3_verifiable_reward.ipynb)
- **Session 4: Reward hacking**
  - Detect a reward exploit from logs and samples
  - Name the gap between what the reward checks and what is wanted
  - Repair the reward and show the exploit no longer pays
  - [Lab 3.4: Repair a reward (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_4_reward_hacking.ipynb)

### Day 4: Distillation, traces and the decision

Slides: https://sdaiaacademy.github.io/ae-406/slides/day4.md

- **Session 1: Distilling a teacher**
  - Distil a teacher's filtered answers into a small student
  - Measure latency per request on the target hardware
  - Compute cost per thousand requests for student and teacher
  - [Lab 4.1: Distil (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_1_distil.ipynb)
- **Session 2: Training on agent traces**
  - Filter agent traces by outcome and by tool-call validity
  - Tune a model on the successful traces
  - Score plans by running them with the tools
  - [Lab 4.2: Trace tuning (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_2_trace_tuning.ipynb)
- **Session 3: Merging task adapters**
  - Express an adapter as a task vector
  - Merge two task vectors by averaging and by TIES
  - Measure interference against the separate adapters
  - [Lab 4.3: Merge (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_3_merging.ipynb)
- **Session 4: Evaluating the adapted model**
  - Run task, general, safety and dialect slices on an adapted model
  - Report paired intervals against the base and the baseline
  - Write a model card with a release recommendation
  - [Lab 4.4: Four slices (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_4_slices.ipynb)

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
- **LO3** Configure supervised tuning at scale, choosing full-parameter or adapter tuning and a sharding strategy that fit a stated accelerator memory budget, given a memory limit, a GPU count and three candidate model sizes (Applied) Evidence: a memory and throughput calculation, a training configuration and loss curves from a completed run
- **LO4** Train with preference data or verifiable rewards and diagnose reward hacking in the result, given a supervised checkpoint, officer preference pairs and a schema-based reward (Performance) Evidence: run logs, rubric win rates before and after, and a documented fix for one reward exploit
- **LO5** Produce a small model by distillation and by tuning on outcome-filtered agent traces that meets a latency and cost target, given a larger open-weight teacher and 300 permit-agent traces (Performance) Evidence: a table of quality, latency and cost per thousand requests comparing the small model with the teacher
- **LO6** Evaluate an adapted model against its base for task improvement and for regressions in general ability, safety and Arabic dialect quality, given the course evaluation suite with paired comparison (Performance) Evidence: an evaluation report with paired intervals and a model card stating a release recommendation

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

### Memory and scale

- [Rajbhandari et al. (2019). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [PyTorch documentation: FullyShardedDataParallel](https://docs.pytorch.org/docs/stable/fsdp.html)
- [DeepSpeed documentation: ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)
- [Korthikanti et al. (2022). Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)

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

Course version 2027.1.0 · engine 1.0.4 · built 2026-12-14 · commit b310887
