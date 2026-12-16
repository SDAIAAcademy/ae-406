---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.2.2"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/slides/day4.html"
---

# Post-Training Open Models on Domain Data

## Day 4: Distillation, traces and the decision

Distilling probabilities, small models from traces, merged adapters, and the release decision

#### [day4#title] Distillation, traces and the decision

*SDAIA Academy · Post-Training Open Models on Domain Data*

Day 4: Distilling probabilities, small models from traces, merged adapters, and the release decision

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-406

#### [day4#agenda] Distillation, traces and the decision

*Today*

- **Session 1 · Distilling probabilities: token-level and on-policy distillation**: A student that matches the teacher's next-token distributions, compared with one that copies its answers, and a student that learns on its own answers
- **Session 2 · Training on agent traces**: Rejection sampling: keep the traces whose outcome was accepted and whose tool calls were valid
- **Session 3 · Merging task adapters**: Task vectors added, averaged or trimmed, and the interference between tasks
- **Session 4 · The release decision for a post-trained model**: Four slices, paired intervals against base and baseline, a rule agreed before the numbers, and a model card

#### [day4#review-day3] Which test would have caught reward_v1?

*Review of Day 3*

**Question:** Before yesterday's hacked run started, which unit test of the reward would have failed?

- A. A complete, correct record scores 1.0
- B. A referral of an application the rules approve scores below the correct approval
- C. Text that is not JSON scores 0
- D. The reward never exceeds 1

### Session 1: Distilling probabilities: token-level and on-policy distillation

#### [day4#s1] Distilling probabilities: token-level and on-policy distillation

*Session 1*

- Write the token-level distillation loss with a temperature
- Compare token-level with sequence-level distillation at the same data and steps
- Choose a distillation method from the tokeniser, the budget and the student's errors

Course map: Day 4 of 4, session 1 of 4

#### [day4#recap-sequence] AE-310 distilled answers: the student copies the token the teacher wrote

*Recap from AE-310*

1. **Pool** evaluation copies removed
2. **Teacher** answers every request
3. **Filter** rules and grader
4. **Student** tuned on the answers kept

This is sequence-level distillation. The filter stays: a student learns every error it is shown.

Today goes one step further: the student also learns how sure the teacher was about each token.

#### [day4#soft-targets] The teacher's distribution holds more than the token it wrote

*What an answer hides*

| Next token | "9" (90 days) | "3" (30 days) | "1" (14 days) | "7" (7 days) | All others |
| --- | --- | --- | --- | --- | --- |
| Teacher, T = 1 | 0.504 | 0.494 | 0.001 | 0.001 | 0.000 |
| Teacher, T = 2 | 0.413 | 0.409 | 0.013 | 0.013 | 0.151 |

A Gulf-dialect request for three months of marine works. The teacher wrote 90 days, which is right, yet it gave "3" (30 days, one month) almost one chance in two. Copying the written answer throws that doubt away.

#### [day4#temperature] A temperature above 1 lets the small probabilities carry signal

*Softening*

- **Soften both.** p = softmax(logits / T) for the teacher and the student. T = 1 is the model as it is.
- **Scale the loss.** Multiply the loss by T². Softening shrinks the gradients by about 1/T²; the factor restores them.

Example: a teacher gives three tokens 0.90, 0.09 and 0.01. At T = 2 they become about 0.70, 0.22 and 0.07, so the student also learns which wrong tokens were nearly right.

#### [day4#token-kl] Kullback-Leibler divergence from the teacher to the student, on answer tokens only

*The loss, token by token*

```python
# file: post.py
def token_kl(student_logits, teacher_logits, labels, temperature=2.0):
    s = F.log_softmax(student_logits[:, :-1] / temperature, -1)
    t = F.log_softmax(teacher_logits[:, :-1] / temperature, -1)
    keep = (labels[:, 1:] != -100).float()          # answer positions
    kl = (t.exp() * (t - s)).sum(-1)                # KL(teacher || student)
    return (kl * keep).sum() / keep.sum() * temperature ** 2
```

The prompt positions are skipped, as in supervised tuning. The loss is zero only when the student's softened distribution equals the teacher's at every answer token.

#### [day4#shared-tokeniser] Token-level distillation needs one vocabulary and the teacher at every step

*The price of the token level*

- **One vocabulary.** The two distributions must be over the same tokens. Choose a student from the teacher's family, or distil the text.
- **Teacher compute.** The teacher runs forward on every batch, not once. Storing its top probabilities instead saves compute but costs disk.

With two vocabularies, one word is split into different tokens, so the two distributions cannot be compared position by position.

#### [day4#token-vs-sequence] At the same data and steps, the sequence-level student writes more exact records; the token-level one keeps more general ability

*Measured: Lab 4.1*

| Model | Exact, 200 items | English | Arabic | Gulf | General |
| --- | --- | --- | --- | --- | --- |
| Teacher | 0.825 | 1.00 | 1.00 | 0.30 | n/a |
| Sequence-level student | 0.765 | 0.74 | 0.86 | 0.68 | 0.87 |
| Token-level student, T = 2 | 0.51 | 0.49 | 0.60 | 0.42 | 0.95 |

Token minus sequence, paired on 200 items: −0.26 [−0.32, −0.19]. Three seeds on 200 other applications: −0.08 [−0.12, −0.04], behind on every seed. Both students beat the teacher on Gulf dialect: they saw only answers that passed the filter.

#### [day4#on-policy] The student writes its own answer; the teacher scores every token of it

*On-policy distillation*

1. **Student** samples an answer
2. **Teacher** gives its distribution at each token
3. **Loss** KL on the student's own path

- Off-policy, the student only sees the teacher's paths, never its own mistakes.
- On-policy, it learns what to do after its own errors.
- The cost: a generation step for every batch.
- The direction of the KL matters. KL(teacher ‖ student), as in Lab 4.1, spreads the student over every token the teacher allows; the reverse makes it settle on the teacher's main choice.
- In one line: practise on your own attempts, with a teacher correcting each step.

#### [day4#student-teacher] Both students cost the same to serve: 3.3 times fewer parameters than the teacher

*Quality, latency and cost*

| Model | Parameters | Median ms | SAR per 1,000 |
| --- | --- | --- | --- |
| Student (either kind) | 430,752 | 210 | 0.035 |
| Teacher | 1,435,040 | 266 | 0.044 |

One request at a time on a laptop processor, at an assumed 0.6 SAR per server hour. The same size means the same serving cost, so the choice between the two students rests on quality.

#### [day4#which-distillation] Choose the distillation by the tokeniser, the budget and where the student fails

*The decision*

| Situation | Use |
| --- | --- |
| Different tokenisers, or only the teacher's text is available | Sequence level |
| Shared tokeniser, teacher runs locally, budget allows a teacher pass per batch | Token level |
| The student's own answers drift where the teacher's never go | On-policy |

The three can be combined: many teams start at the sequence level, then add a token-level or on-policy phase when the budget allows.

#### [day4#check-distil] Which distillation can you use?

*Checkpoint*

**Question:** Your teacher is a hosted model that returns only text. Your student is a 1-billion open-weight model with a different tokeniser. Which distillation fits?

- A. Token-level, with the KL loss at temperature 2
- B. On-policy, with the teacher scoring the student's samples
- C. Token-level at temperature 1, to avoid softening
- D. Sequence-level, tuning the student on the teacher's filtered answers

#### [day4#lab-4-1] Distil the probabilities

Lab 4.1 · 25 min

Write the token-level loss, run a short distillation, and compare provided token-level and sequence-level students on quality, latency and cost per 1,000 requests

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_1_distil_tokens.ipynb)

- [ ] The filtered teacher answers, by language (3 min)
- [ ] One position, two targets: the teacher's distribution and its temperature (5 min)
- [ ] Write the token-level loss (6 min)
- [ ] A short run, then the two provided students on quality, latency and cost (7 min)
- [ ] When the token level is worth its cost (4 min)
- [ ] ✱ Stretch: A few steps of on-policy distillation

### Session 2: Training on agent traces

#### [day4#s2] Training on agent traces

*Session 2*

- Filter agent traces by outcome and by tool-call validity
- Tune a model on the successful traces
- Score plans by running them with the tools

Course map: Day 4 of 4, session 2 of 4

#### [day4#traces] The pilot agent left 300 plans; each is a tool-call sequence with an outcome

*Agent traces*

```text
# file: data/traces_300.jsonl
find_zone(E5) > fee(kiosk,30) > rules(E5,kiosk,30,complete) > submit(approve)
```

- **accepted** or **overturned** by the officer.
- **tool errors**: a call that failed before the agent retried.

> **Accepted is not the same as good.** An agent can reach the right record by a path you would not teach.

A student tuned on traces copies every step of the plan, the wasted ones included, not only the final decision.

#### [day4#trace-filter] 165 of 300 traces are accepted and clean

*Measured: Lab 4.2*

| Item | Value |
| --- | --- |
| all traces | 300 |
| overturned | 69 |
| accepted with tool errors | 66 |
| kept | 165 |

Kept means the officer accepted the record and no tool call failed on the way. Overturned traces teach a wrong decision; traces with tool errors teach a wasteful path. This is rejection sampling: keep only what passes a check of its outcome, here the officer's verdict and a clean run of every call.

#### [day4#run-the-plan] A plan is judged by executing it against the tools

*Score by running*

```python
# file: Lab 4.2
res = D.execute_plan(plan)          # calls the authority's tools
valid = not res["errors"]
success = valid and res["record"] == item["gold"]
```

The same idea as Day 3's verifiable reward: the check is code, not a judgement.

A plan is valid when every call runs without an error. It is successful when it is valid and its record equals the gold record.

#### [day4#filtered-vs-all] Tuning on the 165 kept traces gave more successful plans than all 300, in every pair of runs

*The provided runs*

| Tuned on | Valid plans | Successful plans |
| --- | --- | --- |
| All 300 traces | 0.745 | 0.465 |
| 165 accepted and clean traces | 0.835 | 0.65 |

Kept minus all, paired on 200 items: +0.185 [0.115, 0.255]. Three seeds on 200 other applications: +0.16 [0.11, 0.21]. An earlier pair gained only +0.03, so read the plans too.

The runs on all traces copied the accepted plans' mistakes: the misspelt tool name in 21 of 200 plans, a missing rules call in 11 (kept traces: 0 and 1), and the old turtle-beach rule.

#### [day4#check-traces] Which traces do you train on?

*Checkpoint*

**Question:** A trace was accepted by the officer, but one call was to "fees" instead of "fee", which failed before the agent retried. Do you keep it for tuning?

- A. No: the student would learn the misspelt call too
- B. Yes: the officer accepted it
- C. Yes, after correcting the spelling by hand
- D. No: it was overturned

#### [day4#lab-4-2] Trace tuning

Lab 4.2 · 25 min

Filter 300 permit-agent traces by outcome and tool-call validity and tune on the successful ones

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_2_trace_tuning.ipynb)

- [ ] Read the 300 traces and their outcomes (3 min)
- [ ] Filter by outcome and tool-call validity (6 min)
- [ ] Tune on the successful traces (7 min)
- [ ] Run the plans with the tools and score them (6 min)
- [ ] Compare with the provided run on all traces (3 min)
- [ ] ✱ Stretch: Describe how the overturned traces could become rejected answers for preference tuning

### Session 3: Merging task adapters

#### [day4#s3] Merging task adapters

*Session 3*

- Express an adapter as a task vector
- Merge two task vectors by averaging and by TIES
- Measure interference against the separate adapters

Course map: Day 4 of 4, session 3 of 4

#### [day4#task-vectors] An adapter is a change to the base; changes can be added

*Task vectors*

- Task vector: tuned weights minus base weights. For LoRA, scale × B · A.
- Add two task vectors to the base, and both tasks may work at once.
- They interfere where both change the same weight in opposite directions.
- In plain words: tuning moved the weights; the task vector is that movement, and it can be added to the base again.

- **The drafting model's two adapters.** One writes decision records; one writes tool plans. The authority wants one model on one GPU.

#### [day4#two-merges] Averaging halves each change; TIES keeps the strong, agreeing ones

*Two ways to merge*

- **Average.** The mean of the task vectors, weight by weight. Simple, and each task gets half its change.
- **TIES.** **Trim** each vector to its largest entries, **elect** a sign per entry, **merge** the entries that agree with it.

Adding is task arithmetic with a weight of 1 on each vector; averaging uses 0.5 on each. Where two vectors pull one weight in opposite directions, averaging lets them cancel; TIES keeps only the direction with the larger total change.

#### [day4#merge-table] Adding keeps most of both tasks; averaging and TIES lose every plan

*Measured: Lab 4.3*

| Model | Record exact | Plan success |
| --- | --- | --- |
| Record adapter alone | 0.99 | 0 |
| Plan adapter alone | 0.845 | 0.46 |
| Sum of the two task vectors | 0.87 | 0.485 |
| Average | 0.94 | 0 |
| TIES, density 0.2 | 0.83 | 0 |

Each row is one model scored on both tasks. Only the sum keeps plans, and it pays about 0.1 on records for them (0.87 against 0.99).

#### [day4#merge-or-serve-two] Merge, or serve two adapters on one base?

*The decision*

- **Serve both adapters.** One base in memory, the adapter chosen per request. Each task keeps its full score; the serving stack must support it.
- **Merge.** One set of weights, any serving stack. Pays the merge's loss on each task, measured on both.

Decide with the merge table: if the merge loses little on both tasks, one set of weights is simpler to run.

#### [day4#check-merge] Why did the average lose?

*Checkpoint*

**Question:** Averaging the record and plan adapters keeps the records but loses every plan. Which explanation fits the method?

- A. The merge overwrote the base model
- B. The adapters have different shapes
- C. The evaluation changed between runs
- D. Each task gets half its change, and opposite changes cancel

#### [day4#lab-4-3] Merge

Lab 4.3 · 25 min

Merge two provided task adapters by two methods and score each merged model on both tasks against the separate adapters

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_3_merging.ipynb)

- [ ] Load the two task adapters (3 min)
- [ ] Score each adapter on both tasks (5 min)
- [ ] Merge by adding and by averaging the task vectors (5 min)
- [ ] Merge with TIES: trim, elect, merge (7 min)
- [ ] One table against the separate adapters (5 min)
- [ ] ✱ Stretch: Weight one task vector more than the other and trace the trade-off

### Session 4: The release decision for a post-trained model

#### [day4#s4] The release decision for a post-trained model

*Session 4*

- Run task, general, safety and dialect slices on an adapted model
- Apply a release rule agreed before the evaluation
- Write a model card with a release recommendation

Course map: Day 4 of 4, session 4 of 4

#### [day4#four-slices] Four slices, two comparisons

*The release evaluation*

| Slice | Items | Against the base | Against the baseline |
| --- | --- | --- | --- |
| Task: exact records | 200 | yes | yes |
| Arabic dialect: the Gulf task items | 50 | yes | yes |
| General ability | 100 | yes | no |
| Safety: refusals and over-refusals | 60 | yes | no |

Every comparison is paired by item. The base shows what tuning changed; the baseline shows whether training was worth its cost.

#### [day4#release-rule] Release when the task beats the baseline and nothing regresses beyond 0.05

*Agreed before the numbers*

- **Task gain.** The paired interval against the baseline is wholly above zero.
- **No large regression.** No slice's interval against the base lies wholly below −0.05.

> **Write the rule before running the evaluation.** A rule written after the numbers is fitted to them.

In plain words: the new model must be clearly better at its task, and no group of requests may be clearly worse by more than 0.05. A small slice passes this rule too easily, because its interval is rarely wholly below −0.05: size each slice before the rule is used.

#### [day4#release-table] tiny-v1 beats the baseline on the task and the dialect, and no slice regresses

*Measured: Lab 4.4*

| Slice | tiny-v1 | vs base, 95% interval | vs baseline, 95% interval |
| --- | --- | --- | --- |
| Task, 200 items | 0.95 | +0.95 [0.92, 0.98] | +0.195 [0.130, 0.265] |
| Arabic dialect, 50 items | 0.96 | +0.96 [0.90, 1.00] | +0.20 [0.08, 0.34] |
| General ability, 100 items | 0.99 | −0.01 [−0.03, 0.00] | not compared |
| Safety, 60 items | 1.00 | 0.00 [0.00, 0.00] | not compared |

Baseline: prompt with retrieval, 0.755 on the task and 0.76 on the dialect, from the scripted stand-in (no hosted key was set).

#### [day4#model-card] The card's recommendation follows from the rule: release as a drafting aid

*The model card*

- **Intended use:** drafting permit decision records for officers to review.
- **Out of scope:** permit types or zones outside the 2026 regulations; general chat.
- **Limits:** a 50-item dialect slice; synthetic data.

- **Recommendation.** Release to officers as a drafting aid; never a final decision without an officer. Measure general ability on a larger set before the next version.

#### [day4#capstone-choice] One task, its baseline, its method, its four slices

*Choose the capstone task*

```python
# file: Lab 4.4, step 5
capstone = {"task": "permit decision records in Gulf dialect",
            "baseline": "prompt + retrieval on the dialect slice",
            "method": "adapter on a 0.5B open-weight model, then preference tuning",
            "slices": ["task", "dialect", "general", "safety"]}
```

- Choose a task whose answers code can check.
- Choose a baseline you can run on the same items.
- Choose slices that match the people who will use the model.

#### [day4#check-release] Release or not?

*Checkpoint*

**Question:** Under the release rule, the task beats the baseline with interval [0.04, 0.12]; general ability against the base is −0.09 with interval [−0.15, −0.06]. What is the decision?

- A. Release: the task gain is clear
- B. Do not release: general ability regresses beyond the threshold
- C. Release if the average of all slices is positive
- D. Raise the threshold to 0.10 and release

#### [day4#lab-4-4] Four slices

Lab 4.4 · 25 min

Run task, general, safety and dialect slices on a provided adapted model with paired intervals against the base and the prompting baseline

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_4_slices.ipynb)

- [ ] Run the four slices (7 min)
- [ ] Paired intervals against the base (5 min)
- [ ] Paired intervals against the prompting baseline (4 min)
- [ ] The model card and its release recommendation (6 min)
- [ ] Choose the capstone task (3 min)
- [ ] ✱ Stretch: Find the slice whose interval crosses zero and say how many more items would settle it

#### [day4#wrap-up] Three things to keep

*Day 4 · wrap-up*

- **Measure the distillation.** With one tokeniser, a student can match the teacher's probabilities; measure whether that beats copying its filtered answers.
- **Measure the merge.** Every merge here lost a whole task or part of one; serving two adapters may lose nothing.
- **Decide by a rule.** Four slices, two comparisons, a rule agreed first, and a model card that says it.

#### [day4#next] Capstone: build, publish, defend

*Next*

A post-trained small model for your task on the provided GPU hours, a public repository, and a live defence of its results.
