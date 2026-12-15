---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.2.2"
deck: "capstone"
day: 5
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/slides/capstone.html"
---

# Post-Training Open Models on Domain Data

## Capstone: Capstone project presentations

Each participant defends a post-trained model: ten minutes of measured results, then five in which the assessor picks a regression

#### [capstone#title] Capstone project presentations

*SDAIA Academy · Post-Training Open Models on Domain Data*

Capstone: Each participant defends a post-trained model: ten minutes of measured results, then five in which the assessor picks a regression

AI Engineering Track · 4 teaching days + capstone day · 10 min talk and demo · 5 min Q&A · AE-406

#### [capstone#agenda] Finish, publish, defend

*Capstone*

- **Morning · finish**: Last training run, the four slices against base and baseline, the model card, a clean clone
- **Deadline · publish**: The public repository with data card, timestamped logs, checkpoint or adapter, and results
- **Afternoon · defend**: Ten minutes of measured results, then five on one regression the assessor picks

#### [capstone#the-brief] A post-trained small model that beats its baseline and says what it lost

*What you build*

- One permits task (a decision record, a tool plan, the dialect slice) or a public dataset you choose.
- A measured baseline that needs no training, and a target.
- A versioned data mixture with its data card and leakage report.
- A training run on the provided GPU hours: configuration, memory plan, logs.

1. **Decide** baseline, gap, method, cost
2. **Data** mixture, card, leakage
3. **Train** supervised, preferences or rewards
4. **Evaluate** four slices, model card

#### [capstone#report-table] Every slice, against base and baseline, with paired intervals

*The numbers the README reports*

| Slice | Tuned | vs base, 95% interval | vs baseline, 95% interval |
| --- | --- | --- | --- |
| Task | … | … | … |
| General ability | … | … | not compared |
| Safety: refusals and over-refusals | … | … | not compared |
| Arabic dialect | … | … | … |

#### [capstone#authenticity] Logs with timestamps, checkpoints, and a re-runnable evaluation

*What must be in the repository*

- **Training.** Configuration, memory and throughput calculation, loss curves, timestamped logs, the checkpoint or adapter.
- **Data.** Data card, mixture ratios, licences, personal-data handling, the leakage report.
- **Evaluation.** The script and the outputs of every slice, so the assessor can re-run one.

> **A preference or reward run** also commits its reward or pairs and, if one occurred, the documented fix of a reward exploit.

#### [capstone#rubric] Four criteria, 100 points

*How the repository is scored*

| Item | Value |
| --- | --- |
| Decision and data | 25% |
| Training | 25% |
| Evaluation against base and baseline | 35% |
| Model card | 15% |

> **Pass:** 70% overall and at least 60% on this rubric. The repository is 60% of the result, the live defence 20%, the supervised check 20%.

#### [capstone#format] Ten minutes of results, then five minutes on one regression

*The defence*

- **4 min · the decision.** Baseline, gap, method, data and the cost of training and serving.
- **6 min · the evidence.** Training logs, the four slices, the model card; re-run one slice live.
- **5 min · one regression.** The assessor picks it; you explain its cause and a remedy.

> **AI-full.** Assistants were allowed for the capstone; the defence is where you show the decisions are yours.

#### [capstone#running-order] Who defends when

*Running order*

| # | Participant | Repository |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final prep · 15 minutes

*Before the first defence*

Clone your public repository into a new folder and run one evaluation slice from its README.

#### [capstone#now-presenting] Results

*Now defending*

##### One regression

#### [capstone#review] What the room learned

*After the defences*

- **The most common regression.** Which slice fell in most repositories, and the best remedy anyone found.
- **The best data decision.** Which mixture, filter or leakage check changed a result most.
- **The cheapest gain.** Whose gain over the baseline cost least to train and to serve.

#### [capstone#what-next] The follow-up task, and the AE Expert badge

*After the course*

- **Follow-up task.** Within four weeks, apply one post-training method to a task at work and report its four slices against base and baseline.
- **Keep the repository.** It is the evidence the AE Expert badge looks at.
- **Further:** AE-401 for inference cost, DS-403 (Evaluating AI Systems: Statistics, Release Criteria and Evaluation Programmes) for evaluation programmes and release decisions.

#### [capstone#thanks] Thank you

*SDAIA Academy*

Post-Training Open Models on Domain Data
