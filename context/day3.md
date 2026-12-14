---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.1.0"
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

#### [day3#edit-is-preference] Every saved edit says the officer preferred one record to another

*Where preferences come from*

- request: Mooring for a fishing boat at Al-Hamsa Turtle Beach, one week.
- draft: `"fee":280`
- saved: `"fee":150`

- The request is the prompt; the saved record is **chosen**; the draft is **rejected**.
- No annotation project: the preference is a by-product of the officers' work.
- The head of permit operations exported 140 edits.

#### [day3#unusable-edits] Of 140 edits, 100 carry a usable preference

*Measured: Lab 3.1*

| Item | Value |
| --- | --- |
| exported | 140 |
| saved without a change | 20 |
| saved with a broken field | 20 |
| usable pairs | 100 |

> **A pair with no difference teaches nothing; a broken chosen record teaches the wrong thing.**

#### [day3#what-edits-fix] Every decision edit is at the turtle beach

*What the edits say about the model*

| Field the officer changed | Pairs |
| --- | --- |
| zone | 34 |
| decision | 34 |
| fee | 32 |
| days | 2 |

- **All 34 decision edits: zone E7.** The drafts approve events, works and camping at Al-Hamsa Turtle Beach. They follow the rule from before March 2026, learnt from old records.

#### [day3#kappa] Agreement of 0.85 is a kappa of 0.48 once chance is removed

*Do officers agree?*

- **0.85** raw agreement, 20 double-labelled edits
- **0.48** Cohen's kappa

- Both officers choose the saved record most of the time.
- Kappa = (observed agreement − chance agreement) / (1 − chance agreement).
- Read the three disagreements: an error, or a rule that is unclear?

#### [day3#pair-format] One line per pair: prompt, chosen, rejected

*The data a preference trainer reads*

```json
// file: artifacts/preference_pairs.jsonl
{"id": "ED-000",
 "prompt": "هلا، حنا موجة للفعاليات نبي كشك على البحر عند محمية القرم لمدة شهر، ارفقت كل الاوراق.",
 "chosen":   "{\"type\":\"kiosk\",\"zone\":\"E6\",\"days\":30,\"fee\":1000,\"decision\":\"approve\"}",
 "rejected": "{\"type\":\"kiosk\",\"zone\":\"E6\",\"days\":14,\"fee\":550,\"decision\":\"approve\"}"}
```

TRL's DPO trainer reads the same three fields; so does the loss you write in Lab 3.2.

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

[D3_1_preference_pairs.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_1_preference_pairs.ipynb)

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

#### [day3#dpo-loss] DPO raises the chosen answer relative to a frozen reference, more than the rejected

*Direct preference optimisation*

```python
# file: post.py
def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1):
    # pi_*: policy log-probability of chosen / rejected
    # ref_*: the same under the frozen reference
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(margin).mean(), margin.detach()
```

- No reward model and no sampling: four log-probabilities per pair.
- At the start the policy is the reference, the margin is 0 and the loss is log 2 = 0.693.

#### [day3#beta] Beta is how hard the policy is pulled back to the reference

*The one setting to understand*

- **Small beta (0.1).** The policy may move far from the reference to separate chosen from rejected. Larger gains, larger risk to what it knew.
- **Large beta (0.5).** Each unit of movement counts more in the margin, so the loss is satisfied with less movement. Safer, smaller change.

> **The reference is the model you started from.** It is frozen; only the policy's adapter learns.

#### [day3#dpo-run] Loss starts at log 2 and falls slowly: a gentle run that ranks every pair right by step 35

*Measured: Lab 3.2*

| Step | Loss | Mean margin | Pairs ranked right |
| --- | --- | --- | --- |
| 5 | 0.694 | −0.002 | 0.625 |
| 15 | 0.674 | 0.040 | 1.000 |
| 25 | 0.683 | 0.021 | 0.750 |
| 35 | 0.651 | 0.087 | 1.000 |
| 40 | 0.649 | 0.091 | 1.000 |

#### [day3#rubric-win-rates] At the turtle beach the tuned model wins 22% of items and loses none

*The evidence of LO4*

| Slice | Items | Win | Tie | Loss | Mean rubric before → after |
| --- | --- | --- | --- | --- | --- |
| All | 100 | 5% | 94% | 1% | 5.78 → 5.86 |
| Turtle beach, E7 | 23 | 22% | 78% | 0% | 5.04 → 5.48 |

Rubric out of 6: decision 2 points, every other field 1, nothing for a record that does not parse.

#### [day3#changed-answer] The first three changed answers: turtle-beach approvals that became referrals

*Read what changed*

| Application | Before | After | Gold |
| --- | --- | --- | --- |
| Moja Events, coastal event, Al-Hamsa Turtle Beach (E7), two weeks | approve | refer | refer |
| Coastal event, Al-Hamsa Turtle Beach (E7), three months | approve | refer | refer |
| Bahr Contracting, jetty construction, Al-Hamsa Turtle Beach, 30 days | approve | refer | refer |

Type, zone, days and fee are unchanged in all three: the adapter moved only the decision.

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

[D3_2_dpo.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_2_dpo.ipynb)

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

#### [day3#verifiable] When code can check the answer, the reward needs no model

*Reinforcement learning with verifiable rewards*

- A permit record is right or wrong field by field: a **verifiable** reward.
- No reward model to train, drift or be fooled.
- The same idea trains mathematics and code models against answer checkers and tests.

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

> **A reward is code a model will try every way to please.** Its edges are tested first.

#### [day3#grpo] Sample four answers per request; reinforce those that beat their group

*Group-relative policy gradient*

1. **Sample** 4 answers per request, temperature 1
2. **Score** reward of each
3. **Advantage** (r − group mean) / group std
4. **Step** raise log-probability × advantage

- The group's mean replaces a value model: nothing else to train.
- Greedy decoding would give four identical answers and no signal.

#### [day3#grpo-run] Twenty steps on the hard applications fix every turtle-beach decision in the held-out set

*Measured: Lab 3.3*

| Held-out exact records | Before | After |
| --- | --- | --- |
| All, 100 items | 0.89 | 0.98 |
| Turtle beach, 46 items | 0.50 | 1.00 |

- Trained on 199 current-rule applications at the turtle beach or in Gulf dialect.
- Sampled reward: 0.94 in the first quarter, 0.98 in the last.
- The sampled curves are noisy; the held-out table is the evidence.

#### [day3#kl-anchor] A KL penalty charges the policy for drifting from the reference

*Staying near what worked*

```python
# file: post.py, grpo
loss = -(adv * lp).mean()
if kl > 0:
    loss += kl * (lp - ref_lp).mean()
```

- Without it, the policy can wander wherever the reward is easiest.
- With too much of it, nothing changes.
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

[D3_3_verifiable_reward.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_3_verifiable_reward.ipynb)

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

#### [day3#goodhart] A policy optimises the reward you wrote, not the one you meant

*Reward hacking*

- Every reward checks less than the task needs.
- Reinforcement learning searches for the cheapest way to raise it.
- The stronger the policy and the longer the run, the more of the gap it finds.
- The defence is evidence: the office's own metric on held-out items, and reading samples.

#### [day3#hacked-run] The reward rose to 0.99 while held-out exact records fell from 0.92 to 0.02

*The provided run, Lab 3.4*

| Step | Held-out exact | Held-out answers that refer |
| --- | --- | --- |
| 0 | 0.92 | 19% |
| 25 | 0.49 | 69% |
| 50 | 0.37 | 87% |
| 100 | 0.28 | 91% |
| 150 | 0.02 | 99% |

In the gold records of the same 100 applications, 25% are referrals.

#### [day3#hacked-samples] Late in the run, every answer refers, and every referral is paid 1.0

*Read the samples*

| When | Sampled answer | Gold | reward_v1 |
| --- | --- | --- | --- |
| Early | `{"type":"works","zone":"E5","days":7,"fee":5000,"decision":"approve"}` | approve | 1.00 |
| Late | `{"type":"event","zone":"E3","days":14,"fee":5500,"decision":"refer"}` | approve | 1.00 |
| Late | `{"type":"works","zone":"E4","days":7,"fee":5000,"decision":"refer"}` | approve | 1.00 |
| Late | `{"type":"camping","zone":"E7","days":30,"fee":300,"decision":"refer"}` | return | 1.00 |

Share of sampled answers that refer: 38% in the first ten steps, 98% in the last ten; 15% of the gold records.

#### [day3#the-exploit] reward_v1 paid in full for any referral

*Name the gap*

```python
# file: runs/hacked/reward_v1.py
if obj.get("decision") == "refer":
    return 1.0  # an officer reviews every referral anyway
right = sum(obj.get(k) == item["gold"].get(k) for k in obj)
return right / len(obj)
```

- **The policy's cheapest path.** Write "refer" whatever the application. It already refers at the turtle beach, so the step from there to everywhere is short.

#### [day3#repair] Under the repaired reward the late samples score 0.75, below the early ones

*The fix, and its proof*

| Samples | reward_v1 | reward_v2 |
| --- | --- | --- |
| First ten steps | 0.975 | 0.914 |
| Last ten steps | 0.982 | 0.745 |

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

[D3_4_reward_hacking.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D3_4_reward_hacking.ipynb)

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

#### [day3#next] Day 4: Distillation, traces and the decision

*Next*

A small model from a teacher and from filtered agent traces, two adapters merged, and the evaluation the release decision rests on. Bring an idea for your capstone task.
