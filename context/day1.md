---
course: "Post-Training Open Models on Domain Data"
code: "AE-406"
version: "2027.1.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-406/slides/day1.html"
---

# Post-Training Open Models on Domain Data

## Day 1: Data decides the result

Measure the gap, build the data and size the hardware before any training

#### [day1#title] Data decides the result

*SDAIA Academy · Post-Training Open Models on Domain Data*

Day 1: Measure the gap, build the data and size the hardware before any training

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-406

#### [day1#agenda] Data decides the result

*Today*

- **Session 1 · When post-training beats prompting and retrieval**: The gap tuning must close, measured on 200 items, and what training and serving each option cost
- **Session 2 · Data mixtures against forgetting**: Domain pairs mixed with general instructions, screened for licence and personal data
- **Session 3 · Synthetic data and its validation**: Teacher answers are candidates: filter them, then measure duplication and leakage
- **Session 4 · Memory and compute accounting**: Weights, gradients, optimiser state and activations, before and after sharding

#### [day1#setup-check] One notebook proves your set-up

*Before the first lab*

- **On a laptop.** `cd labs`, `uv sync`, then run `00_setup_check.ipynb`. The labs use the course's small models in `labs/models`: nothing is downloaded.
- **In Colab.** Open the notebook from the course page and choose a GPU runtime. The labs then load a small open-weight model into the runtime.

- The check prints the library versions, the tier (`tiny` or `hub`) and one generated answer.
- `AE406_QUICK=1` shrinks every lab to a few minutes on a processor.
- A key for a free hosted model is optional: Lab 1.1 replays a scripted stand-in without one, and says so.

### Session 1: When post-training beats prompting and retrieval

#### [day1#s1] When post-training beats prompting and retrieval

*Session 1*

- Measure prompt-only and retrieval baselines field by field
- State the gap to a quality target as the case for tuning
- Compare the cost of training once with the cost of serving every request

#### [day1#nawras-record] Nawras turns an application into a five-field decision record

*The case: Eastern Coast Permits Authority*

**Applicant, Gulf dialect:** هلا، حنا البحر للمقاولات نبي كشك على البحر عند رأس النخيل لمدة اسبوع، الاوراق كلها كاملة.

**Nawras (good example):** `{"type":"kiosk","zone":"E2","days":7,"fee":300,"decision":"approve"}`

- Five permit types, eight coastal zones, four durations, a fee table and five decision rules.
- Applications arrive in English, Modern Standard Arabic and Gulf dialect.
- Two zones are protected; the turtle beach only since 1 March 2026.
- An officer reviews every record before it is sent.

#### [day1#four-options] Four ways to close a gap, from cheapest to own

*Recap from AE-310*

1. **Prompt**: Instructions and examples (no training)
2. **Retrieve**: Facts in the prompt (no training)
3. **Post-train**: Supervised, preferences, rewards (this course)
4. **Distil**: A small model from a large one (Day 4)

AE-310 chose between them for one adapter on one GPU. Here the question is harder: which post-training method, at what scale, and is the result worth serving?

#### [day1#prompt-only-baseline] Prompted alone, the model gets one record in ten right

*Measured: Lab 1.1, 200 items*

**0.100** exact-record accuracy, prompt only

| Field | Right |
| --- | --- |
| type | 0.88 |
| days | 0.85 |
| zone | 0.60 |
| decision | 0.59 |
| fee | 0.17 |

> **Read the fields.** What the application states is mostly right; what the regulations decide is not.

#### [day1#retrieval-baseline] Three passages of the regulations lift it to 0.685

*The best option without training*

| Field | Prompt only | + retrieval |
| --- | --- | --- |
| type | 0.880 | 0.925 |
| zone | 0.605 | 0.920 |
| days | 0.850 | 0.895 |
| fee | 0.165 | 0.755 |
| decision | 0.590 | 0.875 |
| **exact record** | 0.100 | 0.685 |

#### [day1#retrieval-coverage] Three passages cover everything an item needs for 18% of items

*Why retrieval stalls*

- Every item needs the fee table and the rules.
- Place names without a code also need the zone list.
- Gulf dialect also needs the glossary: كشتة is camping, طراد a boat.
- Top three of 24 passages: **0.175** of items get every file they need.

| Item | Value |
| --- | --- |
| English | 0.700 |
| MSA | 0.757 |
| Gulf dialect | 0.560 |

#### [day1#gap-to-target] The office wants 0.90; the best baseline leaves a gap of 0.215

*The number tuning must close*

- **0.90** target, exact records
- **0.685** best baseline
- **0.215** gap tuning must close

> **The first line of the decision memo** is a measured gap on a stated evaluation set, against the strongest baseline.

#### [day1#train-once-serve-always] Training is paid once; serving is paid on every request

*Cost, honestly*

| Option | Tokens in | SAR per month |
| --- | --- | --- |
| Hosted model, prompt only | 181 | 21.1 |
| Hosted model, prompt + retrieval | 351 | 31.3 |
| Tuned small model, one server all month | 181 | 432.0 |

> **At these prices cost does not justify tuning.** The gap does, and the rule that applications stay on the authority's own servers.

#### [day1#licences-first] Read the licence of every model, including the teacher

*Before any training*

| Model (one family, three sizes) | Licence on its model card |
| --- | --- |
| Qwen2.5-0.5B-Instruct | Apache-2.0 |
| Qwen2.5-1.5B-Instruct | Apache-2.0 |
| Qwen2.5-3B-Instruct | Qwen Research License |

- Sizes of one family can carry different terms: check each one.
- Check acceptable-use terms and whether outputs may train another model.

#### [day1#check-baseline] Which baseline does tuning have to beat?

*Checkpoint*

**Question:** Nawras scores 0.100 prompted alone and 0.685 with three retrieved passages, against a target of 0.90. A colleague's memo says tuning closes a gap of 0.80. What is wrong with the memo?

- A. Nothing: 0.80 is the gap from the prompt-only score
- B. It measures the gap from the weaker baseline; the gap is 0.215
- C. It should report the target, 0.90, as the gap
- D. The two baselines cannot be compared with a tuned model

#### [day1#lab-1-1] Baselines and the gap

Lab 1.1 · 25 min

Run prompt-only and retrieval baselines on the 200-item evaluation set and record the gap tuning must close

[D1_1_baselines.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_1_baselines.ipynb)

- [ ] Score the frozen prompt-only answers on 200 items (5 min)
- [ ] Retrieve three regulation passages per item with BM25 (6 min)
- [ ] Score the retrieval baseline by field and language (5 min)
- [ ] The gap to the target, and the cost of serving each option (6 min)
- [ ] Write the lines of the decision memo (3 min)
- [ ] ✱ Stretch: Find the field retrieval fixes least, and say what kind of knowledge it needs

### Session 2: Data mixtures against forgetting

#### [day1#s2] Data mixtures against forgetting

*Session 2*

- Screen data sources for licence terms and personal data
- Build tuning mixtures at stated ratios
- Predict and check which mixture forgets least

#### [day1#forgetting] Tuning on one task can erase what the base could already do

*Catastrophic forgetting*

- Every gradient step moves weights the general abilities also use.
- A narrow dataset pulls them toward one output format.
- The cheapest remedy is **replay**: mix general examples into the tuning data.
- The price is task data per step: measure what it costs on the task.

**General request:** ترجم إلى الإنجليزية: قهوة

**Base (good example):** coffee

**Tuned on permits only (weak example):** `coffee"type":"mooring","days":"approve"}`

#### [day1#screen-sources] Screen every source for its licence and for personal data

*Before mixing*

- **Licence.** The general set comes from three sources. One is CC-BY-NC: **426 rows** dropped, because a fee-charging public service is a commercial use.
- **Personal data.** **160 applications** carry a mobile number or a national ID. They are masked before mixing: Article 11 of the Personal Data Protection Law limits personal data to the minimum the purpose needs.

> **Masking, not dropping.** The application is still a good example once the number is replaced by a tag.

#### [day1#three-recipes] Three recipes of one size: only the ratio changes

*Lab 1.2*

**m100** 3,000 permit pairs → **m80** 2,400 permit, 600 general → **m50** 1,500 permit, 1,500 general

- Same base, same adapter (rank 16), same 500 steps, same learning rate.
- Each mixture file is hashed and versioned: the run can be traced to its data.

#### [day1#mixture-results] Permits alone loses general ability and refusals; 80/20 keeps both at the same task score

*The provided runs*

| Model | Task exact | General | Safety |
| --- | --- | --- | --- |
| base, no tuning | 0 | 0.99 | 1.00 |
| m100: permits only | 0.565 | 0.81 | 0.767 |
| m80: 80/20 | 0.545 | 1.00 | 1.00 |
| m50: 50/50 | 0.555 | 0.99 | 1.00 |

#### [day1#data-card] A data card makes a mixture reviewable

*The evidence of LO2*

| Field | Example, m80 |
| --- | --- |
| version | 2027.1.0, file hash |
| sources and licences | records; two open general sets |
| counts and ratio | 2,400 permit, 600 general |
| personal data | masked, with the count |
| leakage | checked against the evaluation set |
| known issues | labels follow the rule of their date |

> **Write the card while you build the data.** Written afterwards, it describes what you remember, not what you did.

#### [day1#stale-labels] The rules changed in March 2026; 150 old records still approve

*A planted problem*

- Al-Hamsa Turtle Beach (E7) is protected from 1 March 2026.
- Events, works and camping there are now referred.
- Of 210 complete such records in the training set, 160 were decided before the change, and **150 of them approve**.

- **Three choices.** Drop them, relabel them with today's rule, or keep the date as an input. Each changes the card.

#### [day1#check-mixtures] Why fix the mixture size?

*Checkpoint*

**Question:** You compare a 3,000-example permit-only run with a run on the same 3,000 permit examples plus 3,000 general ones, same steps. The second forgets less. What can you conclude?

- A. Mixing general data prevents forgetting
- B. Larger datasets always forget less
- C. The base model forgets easily
- D. Nothing yet: ratio and size both changed

#### [day1#lab-1-2] Three mixtures

Lab 1.2 · 25 min

Build three mixtures of permit pairs and general bilingual instructions and predict, then check on provided runs, which forgets least

[D1_2_mixtures.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_2_mixtures.ipynb)

- [ ] Screen the sources: licence and personal data (6 min)
- [ ] Build three mixtures: 100/0, 80/20 and 50/50 (6 min)
- [ ] Predict, in writing, which forgets least (3 min)
- [ ] Check on the provided runs: task, general, safety (6 min)
- [ ] Write the data card (4 min)
- [ ] ✱ Stretch: Drop the records decided before the turtle-beach rule and say what changes in the card

### Session 3: Synthetic data and its validation

#### [day1#s3] Synthetic data and its validation

*Session 3*

- Generate teacher answers under the teacher's terms of use
- Filter them with rules and a grader that each catch different faults
- Measure near-duplication and leakage against the evaluation set

#### [day1#teacher-candidates] A teacher's answer is a candidate, not a label

*Synthetic data*

1. **Generate** teacher answers
2. **Rules** schema, fee table
3. **Grader** fields against the text
4. **Duplicates** near-copies
5. **Leakage** against evaluation

The authority has 600 applications nobody labelled. A larger teacher can label them; each stage removes a different kind of fault.

#### [day1#teacher-terms] Check whether the teacher's outputs may train another model

*The teacher's terms*

- A licence can allow use of a model and still restrict training on its outputs.
- Acceptable-use terms can exclude whole domains or uses.
- Record the teacher, its version and its licence in the data card.
- SDAIA's Generative AI Guidelines for Government ask users to understand the quality and sources of a system's training data.

#### [day1#rules-and-grader] Rules check the answer; a grader checks it against the application

*Two filters, two kinds of fault*

```python
# file: Lab 1.3
def passes_rules(answer):
    rec = E.parse_record(answer)
    return (E.schema_valid(rec) and
            rec["fee"] == E.FEES[rec["type"]][rec["days"]])

def grade(text, answer):
    # longest type and duration phrase in the text,
    # the zone by code or place, a missing document,
    # then the decision the published rules give
    ...
```

- **Rules catch.** A record that does not parse, a value outside the regulations, a fee that is not the table's.
- **Only the grader catches.** A consistent record for the wrong duration: a month read as two weeks.

#### [day1#teacher-funnel] Of 200 teacher answers, 139 reach the tuning data

*Measured: Lab 1.3*

| Item | Value |
| --- | --- |
| teacher answers | 200 |
| pass the rules | 188 |
| pass the grader | 145 |
| after near-duplicates | 141 |
| after leakage | 139 |

#### [day1#teacher-dialect] 40 of 49 Gulf-dialect answers are wrong, and only 9 survive

*Where the teacher fails*

| Language | Requests | Teacher wrong | Kept by the filters |
| --- | --- | --- | --- |
| English | 76 | 7 | 67 |
| MSA | 75 | 6 | 69 |
| Gulf dialect | 49 | 40 | 9 |

- **The filters protect correctness, not coverage.** The data that survives is 9 Gulf examples in 139. A student tuned on it learns almost no Gulf dialect from the teacher.

#### [day1#duplicates-and-leaks] A duplicate doubles a weight; a leak inflates every later score

*The last two filters*

- **Near-duplicates.** The pool holds applications sent twice with a changed space or full stop. Character 5-gram Jaccard similarity of 0.9 or more finds them: **4 pairs** among the kept answers.
- **Leakage.** Some pool applications are near-copies of evaluation items. Kept, they would test memory, not skill: **2 found** and removed, each named in the leakage report.

#### [day1#check-teacher] Which filter catches this answer?

*Checkpoint*

**Question:** An applicant asks for a kiosk for شهر (a month). The teacher answers `{"type":"kiosk","zone":"E3","days":14,"fee":550,"decision":"approve"}`. Which stage removes it?

- A. The rule filter: the fee is wrong
- B. The near-duplicate check
- C. The grader: the days do not match the application
- D. The leakage check

#### [day1#lab-1-3] Teacher examples

Lab 1.3 · 25 min

Generate 200 teacher examples, filter them with rules and a grader, and measure duplication and leakage

[D1_3_teacher_data.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_3_teacher_data.ipynb)

- [ ] Generate 200 teacher answers for pool requests (5 min)
- [ ] Rule filter: schema, zone codes and the fee table (5 min)
- [ ] Grader filter: every field supported by the request (6 min)
- [ ] Near-duplicates inside the set (4 min)
- [ ] Leakage against the 200-item evaluation set (5 min)
- [ ] ✱ Stretch: Check each filter against the pool's hidden truth: what did it keep that was wrong?

### Session 4: Memory and compute accounting

#### [day1#s4] Memory and compute accounting

*Session 4*

- Compute training memory per parameter for full, adapter and quantised-adapter tuning
- Check the arithmetic against a measured optimiser
- Choose a model size and set-up that fit a memory budget

#### [day1#sixteen-bytes] Full tuning holds 16 bytes per parameter before any activation

*Memory accounting*

| Item | Value |
| --- | --- |
| weights, 16-bit | 2 |
| gradients, 16-bit | 2 |
| master weights, 32-bit | 4 |
| first moment | 4 |
| second moment | 4 |

> **Mixed precision does not halve memory.** Twelve of the sixteen bytes are optimiser state in 32-bit precision.

#### [day1#measured-optimiser] On the course model, prediction and measurement agree to the byte

*Check the arithmetic against a measurement*

| Held after one AdamW step, 32-bit | Bytes |
| --- | --- |
| weights (4 per parameter) | 1,723,008 |
| gradients (4) | 1,723,008 |
| optimiser state (8) | 3,446,016 |
| total = 430,752 × 16 | 6,892,032 |

In 32-bit training there is no separate master copy, so the same 16 bytes split 4, 4 and 8. The formula is checked before it is trusted at 1.5 billion parameters.

#### [day1#count-from-config] Count the parameters before you count the bytes

*From a configuration file*

```python
# file: Lab 1.4
kv = kv_heads * (h // heads)      # shared key-value heads
attn = h*h + h + 2*(h*kv + kv) + h*h
mlp = 3 * h * inter
per_layer = attn + mlp + 2*h      # two norms
total = vocab*h + layers*per_layer + h
```

| Candidate | Parameters |
| --- | --- |
| 0.5B | 0.49 billion |
| 1.5B | 1.54 billion |
| 3B | 3.09 billion |

#### [day1#three-methods] An adapter's frozen base costs 2 bytes a parameter; a 4-bit base half a byte

*Before sharding*

| Candidate | Adapter parameters, rank 16 | Full, GB | Adapter, GB | 4-bit adapter, GB |
| --- | --- | --- | --- | --- |
| 0.5B | 8,798,208 | 7.9 | 1.1 | 0.4 |
| 1.5B | 18,464,768 | 24.7 | 3.4 | 1.1 |
| 3B | 29,933,568 | 49.4 | 6.7 | 2.0 |

Weights, gradients and optimiser state only; activations come on top. One GPU here has 24 GB.

#### [day1#sharding-stages] Full sharding splits weights, gradients and optimiser state over the GPUs

*What sharding divides*

| Strategy | Optimiser state | Gradients | Weights |
| --- | --- | --- | --- |
| Data parallel | replicated | replicated | replicated |
| ZeRO stage 1 | sharded | replicated | replicated |
| ZeRO stage 2 | sharded | sharded | replicated |
| ZeRO stage 3, PyTorch FSDP full shard | sharded | sharded | sharded |

> **The price is communication.** Each layer's weights are gathered before it runs and its gradients scattered after.

#### [day1#sharded-fit] Sharded over four GPUs, even the 3B candidate can be fully tuned

*Four GPUs of 24 GB, 30% kept for activations*

| Full tuning, GB per GPU | None | ZeRO-1 | ZeRO-3 |
| --- | --- | --- | --- |
| 0.5B | 7.9 | 3.5 | 2.0 |
| 1.5B | 24.7 ✗ | 10.8 | 6.2 |
| 3B | 49.4 ✗ | 21.6 ✗ | 12.3 |

The limit is 16.8 GB of the 24: the rest is kept for activations, buffers and fragmentation.

#### [day1#activations] Activations grow with batch and sequence, and checkpointing trades them for compute

*What sharding does not divide*

| Item | Value |
| --- | --- |
| 0.5B, no checkpointing | 6.0 GB |
| 1.5B, no checkpointing | 12.0 GB |
| 3B, no checkpointing | 20.5 GB |
| 3B, with checkpointing | 1.2 GB |

Batch of 4 sequences of 2,048 tokens per GPU; rough figures, without attention scores.

#### [day1#pick-a-setup] The 3B candidate fits when sharded, and its licence rules it out

*Memory is not the only constraint*

- **Chosen.** The 1.5B candidate, full tuning, full sharding over four GPUs: about 6.2 GB per GPU, room for long sequences, Apache-2.0.
- **Fallback.** An adapter on the same model if Day 2 shows full tuning buys nothing the adapter does not.

> **Write the reasons next to the numbers.** A set-up chosen on memory alone can fail on its licence, its cost, or its result.

#### [day1#check-memory] How much does each GPU hold?

*Checkpoint*

**Question:** A 3-billion-parameter model is fully tuned with mixed-precision AdamW, fully sharded over four GPUs. How many gigabytes of weights, gradients and optimiser state does each GPU hold? (Use 3.0 billion, ignore activations.)

*Answer with a number, in GB*

#### [day1#lab-1-4] Memory budget

Lab 1.4 · 25 min

Compute memory for full tuning, adapters and quantised adapters at three model sizes, with and without sharding over four GPUs, and pick a set-up

[D1_4_memory.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-406/blob/main/labs/D1_4_memory.ipynb)

- [ ] Bytes per parameter: weights, gradients, optimiser state (5 min)
- [ ] Check the formula against a measured optimiser (5 min)
- [ ] Full, adapter and 4-bit adapter at three sizes (6 min)
- [ ] Shard over four GPUs and recompute (5 min)
- [ ] Pick a set-up and write why (4 min)
- [ ] ✱ Stretch: Add activation memory for 2,048-token sequences, with and without checkpointing

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **Gap first.** Measure the strongest baseline that needs no training; the gap to the target is the case for tuning.
- **Data before steps.** Screen licences and personal data, mix against forgetting, filter teacher answers, and report leakage.
- **Bytes before GPUs.** Sixteen bytes a parameter for full tuning; sharding divides them; activations and licences decide the rest.

#### [day1#next] Day 2: Supervised tuning

*Next*

Full tuning against adapters, the settings that matter, what tuning breaks, and a sharded run. Finish any Day 1 lab at home; Day 2 starts from supplied files.
