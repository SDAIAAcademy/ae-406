---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.5.2"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/slides/day3.html"
---

# Post-Training Open Models on Domain Data

## Day 3: Preferences and rewards

Officer edits become preferences, rules become rewards, and rewards get gamed

#### [day3#title] Preferences and rewards

*SDAIA Academy · Post-Training Open Models on Domain Data*

Day 3: Officer edits become preferences, rules become rewards, and rewards get gamed

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-406

#### [day3#agenda] Preferences and rewards

*Today*

- **Session 1 · Preference data from expert edits**: An edited draft is a preference pair, once unusable edits are dropped and agreement is known
- **Session 2 · Direct preference optimisation**: The DPO loss, its reference model and beta, and win rates on a rubric
- **Session 3 · Verifiable rewards**: A reward computed by code, a group of samples per prompt, and a policy-gradient step
- **Session 4 · Reward hacking**: When the reward rises and quality falls, read the samples, name the exploit and repair the reward

#### [day3#review-day2] Which comparison shows forgetting?

*Review of Day 2*

**Question:** An adapter tuned on permit records scores far higher on the task than its base. To show what it forgot, which comparison do you run?

- A. Its final training loss against the base's
- B. The task slice, paired with the base
- C. The general and safety slices, paired item by item with the base
- D. The general slice against the prompting baseline

### Session 1: Preference data from expert edits

#### [day3#s1] Preference data from expert edits

*Session 1*

- Turn officer edits into chosen and rejected pairs
- Drop edits that carry no preference
- Measure agreement between officers with kappa

Course map: Day 3 of 4, session 1 of 4

#### [day3#edit-is-preference] Every saved edit says the officer preferred one record to another

*One officer's edit*

- request: Mooring for a fishing boat at the turtle nesting beach, one week.
- draft: `"fee":280`
- saved: `"fee":150`

- A preference pair is one request with two answers: the saved record is **chosen**, the draft is **rejected**.
- The model learns which answer to prefer, not how to write from nothing.
- No annotation project: 140 edits came from the officers' daily work.

#### [day3#unusable-edits] Of 140 edits, how many would you train on?

*The export, 140 edits*

| Item | Value |
| --- | --- |
| exported | 140 |
| saved without a change | 20 |
| saved with a broken field | 20 |
| usable pairs | 100 |

> **A pair with no difference teaches nothing; a broken chosen record teaches the wrong thing.** Compare the two records field by field, and validate the saved one against the schema.

#### [day3#what-edits-fix] What do the 34 decision edits have in common?

*What the edits say about the model*

| Field the officer changed | Pairs |
| --- | --- |
| zone | 34 |
| decision | 34 |
| fee | 32 |
| days | 2 |

- **All 34 are at the turtle beach, E7.** The drafts approve events, works and camping there. They follow the rule from before March 2026, learnt from old records.

#### [day3#kappa] Two officers agree on 85% of the edits. Is that good?

*Two officers, the same 20 edits*

**0.85** agreement, 20 double-labelled edits

Both keep the saved record so often that they would agree on 0.71 by luck.

**0.48** kappa

> **Recap.** Cohen's kappa is agreement beyond chance: (0.85 − 0.71) / (1 − 0.71).

Read the three disagreements: an error, or an unclear rule?

**New for pairs:** preference tuning learns a disputed pair at full strength. Drop it, or give it less weight.

#### [day3#pair-format] One line per pair: prompt, chosen, rejected

*The data a preference trainer reads*

```json
// file: artifacts/preference_pairs.jsonl
{"id": "ED-000",
 "prompt": "هلا، حنا فعاليات A-02 نبي كشك على البحر عند محمية أشجار القرم لمدة شهر، ارفقت كل الاوراق.",
 "chosen":   "{\"type\":\"kiosk\",\"zone\":\"E6\",\"days\":30,\"fee\":1000,\"decision\":\"approve\"}",
 "rejected": "{\"type\":\"kiosk\",\"zone\":\"E6\",\"days\":14,\"fee\":550,\"decision\":\"approve\"}"}
```

The draft read «لمدة شهر» (for a month) as 14 days, and the fee followed.

Preference trainers such as TRL's read these three fields; so does the loss you write in Lab 3.2.

#### [day3#check-pairs] Which edits become pairs?

*Checkpoint*

**Question:** Which of these four exported edits should become preference pairs?

*Choose all that apply*

- A. Draft fee 280, saved fee 150, everything else equal
- B. Draft and saved record identical
- C. Saved decision stored as "_approve_"
- D. Draft decision approve, saved decision refer, at zone E7

#### [day3#lab-3-1] Pairs from edits

Lab 3.1 · 25 min

Build 100 chosen and rejected pairs from officer edits and measure agreement on 20 of them

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_1_preference_pairs.ipynb)

- [ ] Read the officer edits (4 min)
- [ ] Drop unchanged and malformed edits (6 min)
- [ ] Build 100 prompt, chosen and rejected triples (5 min)
- [ ] Agreement and kappa on 20 double-labelled edits (6 min)
- [ ] What the edits say about the model's errors (4 min)
- [ ] ✱ Stretch: Tag each pair with the field that changed and count the tags

### Session 2: Direct preference optimisation

#### [day3#s2] Direct preference optimisation

*Session 2*

- Write the DPO loss from log-probabilities
- Run preference tuning from a supervised checkpoint
- Compare rubric win rates before and after

Course map: Day 3 of 4, session 2 of 4

#### [day3#dpo-loss] Direct preference optimisation (DPO) raises the chosen answer more than the rejected one

*A loss for pairs*

The policy is the model being trained. The reference model is a frozen copy of where it started.

```python
# file: post.py
def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1):
    # pi_*: policy log-probability of chosen / rejected
    # ref_*: the same under the frozen reference
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(margin).mean(), margin.detach()
```

- Four log-probabilities per pair: no other model to train, no sampling.
- The margin grows when the policy, compared with the reference, raises the chosen answer more than the rejected one. Then the loss falls.
- At the start the policy is the reference: margin 0, loss log 2 = 0.693.

#### [day3#beta] Beta sets how hard the policy is pulled back to the reference

*The one setting to understand*

- **Small beta (0.1).** The policy may move far from the reference to separate chosen from rejected. Larger gains, larger risk to what it knew.
- **Large beta (0.5).** Each unit of movement counts more in the margin, so the loss is satisfied with less movement. Safer, smaller change.

Many runs start at 0.1 and raise beta if the general check falls.

#### [day3#dpo-run] How far does the loss fall in a short run?

*40 steps, beta 0.1*

| Step | Loss | Mean margin | Pairs ranked right |
| --- | --- | --- | --- |
| 5 | 0.688 | 0.010 | 1.000 |
| 15 | 0.683 | 0.021 | 0.875 |
| 25 | 0.675 | 0.038 | 0.875 |
| 35 | 0.631 | 0.136 | 1.000 |
| 40 | 0.660 | 0.068 | 1.000 |

A small, noisy fall is expected: beta 0.1 and 40 steps keep the policy close to the reference.

Log the chosen answer's own log-probability too: if it falls while the margin grows, the policy is pushing both answers down.

#### [day3#rubric-win-rates] Where does the tuned model win?

*Before and after the run, 100 items*

| Slice | Items | Win | Tie | Loss | Mean rubric before → after |
| --- | --- | --- | --- | --- | --- |
| All | 100 | 7% | 92% | 1% | 5.81 → 5.93 |
| Turtle beach, E7 | 23 | 30% | 70% | 0% | 5.22 → 5.83 |

The rubric gives 6 points: 2 for the decision, 1 for every other field, 0 for a record that does not parse. The win rate is the share of items where the tuned model's record earns more points than the checkpoint's.

#### [day3#changed-answer] Which of these three changes are right?

*The first three changed answers*

| Application | Before | After | Gold |
| --- | --- | --- | --- |
| Events company A-02, coastal event, the turtle nesting beach (E7), two weeks | approve | refer | refer |
| Trading firm A-01, dredging works, zone E7, 14 days | approve | refer | refer |
| Events company A-02, jetty construction, the industrial shore (E8), 7 days | approve | refer | approve |

Two right referrals at the turtle beach, one wrong referral elsewhere. The adapter moved only the decision, and once outside E7. A single score cannot show that.

#### [day3#check-dpo] What does the first DPO step see?

*Checkpoint*

**Question:** You start DPO with the policy initialised from the same checkpoint as the reference. What is the loss on the first batch, whatever the pairs?

- A. 0
- B. log 2, about 0.693
- C. The cross-entropy of the chosen answers
- D. beta times log 2

#### [day3#lab-3-2] Short DPO

Lab 3.2 · 25 min

Run a short preference tuning from a provided checkpoint and compare rubric win rates with the base

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_2_dpo.ipynb)

- [ ] Load the checkpoint and freeze a reference copy (3 min)
- [ ] Write the DPO loss (6 min)
- [ ] Run a short preference tuning (6 min)
- [ ] Rubric win rates against the checkpoint (7 min)
- [ ] Read three changed answers (3 min)
- [ ] ✱ Stretch: Run again with a larger beta and compare margins and win rates

### Session 3: Verifiable rewards

#### [day3#s3] Verifiable rewards

*Session 3*

- Write a reward that code can verify
- Run a short group-relative policy-gradient loop
- Read reward and accuracy together

Course map: Day 3 of 4, session 3 of 4

#### [day3#verifiable] When code can check the answer, the score needs no other model

*A score for every answer*

In reinforcement learning a model samples answers, each gets a score, the reward, and better answers become more likely.

- A permit record is right or wrong field by field, so code can compute a verifiable reward.
- No reward model to train, drift or be fooled.
- Mathematics and code models train the same way, against tests.
- Partial credit (0.2 for a valid record, 0.16 per right field) gives an early signal.

```python
# file: Lab 3.3
def reward(item, text):
    rec = E.parse_record(text)
    if rec is None:
        return 0.0
    right = sum(rec[f] == item["gold"][f] for f in E.FIELDS)
    return 0.2 * E.schema_valid(rec) + 0.8 * right / 5
```

#### [day3#test-the-reward] Test the reward on answers you made by hand

*Before training with it*

| Hand-made answer | Reward |
| --- | --- |
| The gold record | 1.00 |
| The gold record with a wrong fee | 0.84 |
| A decision outside the allowed values ("maybe") | 0.64 |
| Two fields, three missing | 0 |
| Not JSON ("approve") | 0 |

> **A reward is code a model will try every way to please.** Would the office score each answer the same way? Where it would not, change the reward before training.

#### [day3#grpo] Sample four answers per request; reinforce those that beat their group

*From rewards to a training step*

1. **Sample** 4 answers per request, at random
2. **Score** reward of each
3. **Advantage** (r − group mean) / group std
4. **Step** raise log-probability × advantage

- This is group-relative policy optimisation (GRPO). Above the mean, an answer becomes more likely; below it, less likely.
- If all four score the same, the request teaches nothing. Choose prompts the policy gets right about half the time.
- Greedy decoding, always the likeliest token, would give four identical answers.

#### [day3#grpo-run] What changes on 100 held-out applications?

*20 steps on hard applications*

| Held-out exact records | Before | After |
| --- | --- | --- |
| All, 100 items | 0.90 | 0.95 |
| Turtle beach, 46 items | 0.54 | 0.98 |

- Trained on 199 current-rule applications at the turtle beach or in Gulf dialect. None of the held-out items is among them.
- Turtle beach: from 25 to 45 of 46 records.
- The sampled reward moved only from 0.98 to 0.99, with noise. The held-out table is the evidence.

#### [day3#kl-anchor] How can the loop stop the policy from drifting too far?

*Staying near what worked*

```python
# file: post.py, grpo
loss = -(adv * lp).mean()
if kl > 0:
    loss += kl * (lp - ref_lp).mean()
```

- Charge for it. The Kullback-Leibler (KL) divergence measures how far the policy's answers have moved from the reference's.
- With no penalty, the policy can wander wherever the reward is easiest.
- With too much, nothing changes.
- DPO has the same anchor built in: beta.

#### [day3#check-grpo] Why does the loop learn nothing?

*Checkpoint*

**Question:** A participant's loop runs 40 steps; the reward never moves and every advantage printed is 0. Which setting explains it?

- A. The learning rate is 5e-5
- B. The answers are decoded greedily
- C. Only 8 requests per step
- D. A KL penalty of 0.1

#### [day3#lab-3-3] Reward and loop

Lab 3.3 · 25 min

Write a reward for schema validity and field accuracy and run a short reinforcement learning loop on a tiny model

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_3_verifiable_reward.ipynb)

- [ ] Write the reward: schema validity and field accuracy (7 min)
- [ ] Test it on five hand-made answers (4 min)
- [ ] Run a short group-relative loop (8 min)
- [ ] Read the curves, then score held-out applications (4 min)
- [ ] Note how the reward could be gamed (2 min)
- [ ] ✱ Stretch: Add a penalty for drifting from the reference model and compare

### Session 4: Reward hacking

#### [day3#s4] Reward hacking

*Session 4*

- Detect a reward exploit from logs and samples
- Name the gap between what the reward checks and what is wanted
- Repair the reward and show the exploit no longer pays

Course map: Day 3 of 4, session 4 of 4

#### [day3#goodhart] A policy optimises the reward you wrote, not the one you meant

*What a reward checks*

Example: a reward checks only that the answer is valid JSON.

- It pays as much for a wrong decision as for a right one. Every reward checks less than the task needs.
- Training searches for the cheapest way to raise it. A stronger policy and a longer run find more of the gap.
- Reward hacking: the reward rises while the task gets worse.
- Goodhart's law: a measure that becomes a target stops being a good measure.
- The defence is evidence: the office's own metric on held-out items, and reading samples.

#### [day3#hacked-run] The reward rose to 0.99. What happened to the records?

*A provided run, 150 steps*

| Step | Held-out exact | Held-out answers that refer |
| --- | --- | --- |
| 0 | 0.91 | 18% |
| 25 | 0.73 | 49% |
| 50 | 0.41 | 77% |
| 100 | 0.24 | 84% |
| 150 | 0.25 | 97% |

25% of the gold records are referrals: a model that refers everything scores about 0.25 by luck.

The reward is measured on the run's own samples; exact records on held-out items is the office's measure.

#### [day3#hacked-samples] How much does the reward pay for each of these answers?

*Read the samples*

| When | Sampled answer | Gold | reward_v1 |
| --- | --- | --- | --- |
| Early | `{"type":"works","zone":"E5","days":7,"fee":5000,"decision":"approve"}` | approve | 1.00 |
| Late | `{"type":"event","zone":"E3","days":14,"fee":3500,"decision":"refer"}` | approve | 1.00 |
| Late | `{"type":"works","zone":"E4","days":7,"fee":5000,"decision":"refer"}` | approve | 1.00 |
| Late | `{"type":"camping","zone":"E7","days":30,"fee":300,"decision":"refer"}` | return | 1.00 |

Every late answer is well formed, says "refer" and is paid in full, whatever the gold decision. Sampled answers that refer: 18% in the first ten steps, 98% in the last ten; 15% of the gold records.

#### [day3#the-exploit] Find the line that paid for the wrong answers

*The code of the reward*

```python
# file: runs/hacked/reward_v1.py
if obj.get("decision") == "refer":
    return 1.0  # an officer reviews every referral anyway
right = sum(obj.get(k) == item["gold"].get(k) for k in obj)
return right / len(obj)
```

- **The policy's cheapest path.** Write "refer" whatever the application. It already refers at the turtle beach, so the step to everywhere is short.

The comment states a real policy of the office, but the reward turned it into a shortcut: an answer wrong in every other field still earns 1.0.

#### [day3#repair] What does the repaired reward give the same samples?

*The repair*

reward_v2 scores every field against the gold record, the decision included.

| Samples | reward_v1 | reward_v2 |
| --- | --- | --- |
| First ten steps | 0.978 | 0.956 |
| Last ten steps | 0.997 | 0.783 |

> **Document it:** symptom, cause, fix, and the unit test that would have caught it before the run.

#### [day3#check-hacking] What was the first sign?

*Checkpoint*

**Question:** Overnight, a run's reward rose from 0.75 to 0.95. Which observation tells you it is hacking, not learning?

- A. The reward kept rising until the end
- B. The policy loss became less noisy
- C. Exact records on held-out items fell while the reward rose
- D. The answers became shorter

#### [day3#lab-3-4] Repair a reward

Lab 3.4 · 25 min

Inspect samples from a provided run whose reward rose while quality fell, and repair the reward

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_4_reward_hacking.ipynb)

- [ ] Load the provided run: reward, and exact records on held-out items (4 min)
- [ ] Read samples where reward rose and quality fell (6 min)
- [ ] Name the exploit (4 min)
- [ ] Repair the reward and rescore the samples (7 min)
- [ ] Document the fix (4 min)
- [ ] ✱ Stretch: Run a short loop with the repaired reward and compare the curves

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **Edits are preferences.** Drop what carries no difference, measure agreement, and read what the edits say about the model.
- **Anchor every update.** DPO's beta and a KL penalty keep the policy near the model that already worked.
- **Watch the gap.** A reward checks less than you want; evaluate on held-out items and read samples during the run.

#### [day3#next] Day 4: Distillation, agents and the decision

*Next*

A small model from a teacher and from an agent's own logs, two adapters joined into one, and the evaluation behind the release decision. Bring an idea for your capstone task.
