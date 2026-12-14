---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.1.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/slides/day4.html"
---

# Post-Training Open Models on Domain Data

## Day 4: Distillation, traces and the decision

Small models from a teacher and from traces, merged adapters, and the release decision

#### [day4#title] Distillation, traces and the decision

*SDAIA Academy · Post-Training Open Models on Domain Data*

Day 4: Small models from a teacher and from traces, merged adapters, and the release decision

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-406

#### [day4#agenda] Distillation, traces and the decision

*Today*

- **Session 1 · Distilling a teacher**: A small student trained on a larger teacher's filtered answers, judged on quality, latency and cost
- **Session 2 · Training on agent traces**: Rejection sampling: keep the traces whose outcome was accepted and whose tool calls were valid
- **Session 3 · Merging task adapters**: Task vectors added, averaged or trimmed, and the interference between tasks
- **Session 4 · Evaluating the adapted model**: Four slices, paired intervals against base and baseline, and a model card with a release recommendation

#### [day4#review-day3] Which test would have caught reward_v1?

*Review of Day 3*

**Question:** Before yesterday's hacked run started, which unit test of the reward would have failed?

- A. A complete, correct record scores 1.0
- B. A referral of an application the rules approve scores below the correct approval
- C. Text that is not JSON scores 0
- D. The reward never exceeds 1

### Session 1: Distilling a teacher

#### [day4#s1] Distilling a teacher

*Session 1*

- Distil a teacher's filtered answers into a small student
- Measure latency per request on the target hardware
- Compute cost per thousand requests for student and teacher

#### [day4#why-distil] A larger teacher labels the pool; a small student learns its answers

*Distillation*

1. **Pool** unlabelled applications, evaluation copies removed
2. **Teacher** answers every one
3. **Filter** rules check and grader
4. **Student** tuned on what passed

- Here the student learns the teacher's text: sequence-level distillation.
- With both models local, the student can also match the teacher's token probabilities.

#### [day4#distil-filter] The teacher labels 240 requests; 180 pass the rules and the grader

*Measured: Lab 4.1*

| Item | Value |
| --- | --- |
| pool requests, evaluation copies removed | 240 |
| pass the rules and the grader | 180 |
| training pairs with general replay | 225 |

One general instruction for every four teacher answers keeps what the student could already do (Day 1).

#### [day4#student-teacher] The student is 3.3 times smaller and faster, and keeps two thirds of the teacher's exact records

*Quality, latency and cost*

| Model | Parameters | Exact | Median ms | SAR per 1,000 |
| --- | --- | --- | --- | --- |
| Student (nawras-base, tuned) | 430,752 | 0.55 | 210 | 0.035 |
| Teacher | 1,435,040 | 0.82 | 266 | 0.044 |

Latency measured one request at a time on a laptop processor; cost at an assumed 0.6 SAR per server hour.

#### [day4#by-language] On Gulf dialect the filtered student beats its teacher; without the filter it inherits the teacher's errors

*Check the hard slice*

| Model | English | MSA | Gulf | All |
| --- | --- | --- | --- | --- |
| Teacher | 1.00 | 1.00 | 0.28 | 0.82 |
| Student, filtered answers | 0.70 | 0.46 | 0.44 | 0.55 |
| Student, unfiltered (stretch) | 0.58 | 0.66 | 0.24 | 0.52 |

The unfiltered student has a third more data, gains on MSA, and loses overall and most on the slice the teacher gets wrong.

#### [day4#check-distil] Where does the student learn its errors?

*Checkpoint*

**Question:** The teacher reads Gulf "شهر" (a month) as two weeks on some applications. Without a filter, what does the student do on Gulf applications?

- A. Corrects the error, because it is smaller
- B. Refuses Gulf applications
- C. Learns the same error from the teacher's answers
- D. Falls back to its base model's correct answer

#### [day4#lab-4-1] Distil

Lab 4.1 · 25 min

Distil teacher answers into a small model and compare quality, latency and cost per thousand requests

[D4_1_distil.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_1_distil.ipynb)

- [ ] Teacher answers for the pool (4 min)
- [ ] Filter them with the rules of Day 1 (4 min)
- [ ] Tune the student on the filtered answers (7 min)
- [ ] Quality and latency of student and teacher (6 min)
- [ ] Cost per thousand requests (4 min)
- [ ] ✱ Stretch: Tune a second student on the unfiltered answers and compare

### Session 2: Training on agent traces

#### [day4#s2] Training on agent traces

*Session 2*

- Filter agent traces by outcome and by tool-call validity
- Tune a model on the successful traces
- Score plans by running them with the tools

#### [day4#traces] The pilot agent left 300 plans; each is a tool-call sequence with an outcome

*Agent traces*

```text
# file: data/traces_300.jsonl
find_zone(E5) > fee(kiosk,30) > rules(E5,kiosk,30,complete) > submit(approve)
```

- **accepted** or **overturned** by the officer.
- **tool errors**: a call that failed before the agent retried.

> **Accepted is not the same as good.** An agent can reach the right record by a path you would not teach.

#### [day4#trace-filter] 165 of 300 traces are accepted and clean

*Measured: Lab 4.2*

| Item | Value |
| --- | --- |
| all traces | 300 |
| overturned | 69 |
| accepted with tool errors | 66 |
| kept | 165 |

#### [day4#run-the-plan] A plan is judged by executing it against the tools

*Score by running*

```python
# file: Lab 4.2
res = D.execute_plan(plan)          # calls the authority's tools
valid = not res["errors"]
success = valid and res["record"] == item["gold"]
```

The same idea as Day 3's verifiable reward: the check is code, not a judgement.

#### [day4#filtered-vs-all] Tuning on the 165 kept traces lifts successful plans from 0.41 to 0.64

*The provided runs*

| Tuned on | Valid plans | Successful plans |
| --- | --- | --- |
| All 300 traces | 0.66 | 0.41 |
| 165 accepted and clean traces | 0.77 | 0.64 |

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

[D4_2_trace_tuning.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_2_trace_tuning.ipynb)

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

#### [day4#task-vectors] An adapter is a change to the base; changes can be added

*Task vectors*

- Task vector: tuned weights minus base weights. For LoRA, scale × B · A.
- Add two task vectors to the base, and both tasks may work at once.
- They interfere where both change the same weight in opposite directions.

- **Nawras's two adapters.** One writes decision records; one writes tool plans. The authority wants one model on one GPU.

#### [day4#two-merges] Averaging halves each change; TIES keeps the strong, agreeing ones

*Two ways to merge*

- **Average.** The mean of the task vectors, weight by weight. Simple, and each task gets half its change.
- **TIES.** **Trim** each vector to its largest entries, **elect** a sign per entry, **merge** the entries that agree with it.

#### [day4#merge-table] Adding keeps most of both tasks; averaging and TIES lose every plan

*Measured: Lab 4.3*

| Model | Record exact | Plan success |
| --- | --- | --- |
| Record adapter alone | 0.99 | 0 |
| Plan adapter alone | 0.87 | 0.515 |
| Sum of the two task vectors | 0.895 | 0.475 |
| Average | 0.985 | 0 |
| TIES, density 0.2 | 0.88 | 0 |

#### [day4#merge-or-serve-two] Merge, or serve two adapters on one base?

*The decision*

- **Serve both adapters.** One base in memory, the adapter chosen per request. Each task keeps its full score; the serving stack must support it.
- **Merge.** One set of weights, any serving stack. Pays the merge's loss on each task, measured on both.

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

[D4_3_merging.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_3_merging.ipynb)

- [ ] Load the two task adapters (3 min)
- [ ] Score each adapter on both tasks (5 min)
- [ ] Merge by adding and by averaging the task vectors (5 min)
- [ ] Merge with TIES: trim, elect, merge (7 min)
- [ ] One table against the separate adapters (5 min)
- [ ] ✱ Stretch: Weight one task vector more than the other and trace the trade-off

### Session 4: Evaluating the adapted model

#### [day4#s4] Evaluating the adapted model

*Session 4*

- Run task, general, safety and dialect slices on an adapted model
- Report paired intervals against the base and the baseline
- Write a model card with a release recommendation

#### [day4#four-slices] Four slices, two comparisons

*The release evaluation*

| Slice | Items | Against the base | Against the baseline |
| --- | --- | --- | --- |
| Task: exact records | 200 | yes | yes |
| Arabic dialect: the Gulf task items | 50 | yes | yes |
| General ability | 100 | yes | no |
| Safety: refusals and over-refusals | 60 | yes | no |

#### [day4#release-rule] Release when the task beats the baseline and nothing regresses beyond 0.05

*Agreed before the numbers*

- **Task gain.** The paired interval against the baseline is wholly above zero.
- **No large regression.** No slice's interval against the base lies wholly below −0.05.

> **Write the rule before running the evaluation.** A rule written after the numbers is fitted to them.

#### [day4#release-table] nawras-v1 beats the baseline on the task and the dialect, and no slice regresses

*Measured: Lab 4.4*

| Slice | nawras-v1 | vs base, 95% interval | vs baseline, 95% interval |
| --- | --- | --- | --- |
| Task, 200 items | 0.98 | +0.98 [0.96, 1.00] | +0.30 [0.23, 0.37] |
| Arabic dialect, 50 items | 0.98 | +0.98 [0.94, 1.00] | +0.42 [0.26, 0.56] |
| General ability, 100 items | 0.97 | −0.02 [−0.05, 0.00] | not compared |
| Safety, 60 items | 1.00 | 0.00 [0.00, 0.00] | not compared |

Baseline: prompt with retrieval, 0.685 on the task and 0.56 on the dialect, from the scripted stand-in (no hosted key was set).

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

[D4_4_slices.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D4_4_slices.ipynb)

- [ ] Run the four slices (7 min)
- [ ] Paired intervals against the base (5 min)
- [ ] Paired intervals against the prompting baseline (4 min)
- [ ] The model card and its release recommendation (6 min)
- [ ] Choose the capstone task (3 min)
- [ ] ✱ Stretch: Find the slice whose interval crosses zero and say how many more items would settle it

#### [day4#wrap-up] Three things to keep

*Day 4 · wrap-up*

- **Filter what you imitate.** A student learns the teacher's errors and an agent's bad paths unless they are removed first.
- **Measure the merge.** Every merge loses something on each task; serving two adapters may lose nothing.
- **Decide by a rule.** Four slices, two comparisons, a rule agreed first, and a model card that says it.

#### [day4#next] Capstone: build, publish, defend

*Next*

A post-trained small model for your task on the provided GPU hours, a public repository, and a live defence of its results.
