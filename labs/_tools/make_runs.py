"""Make the provided runs and checkpoints the labs start from, and the reference results.

    cd labs
    uv run python _tools/make_runs.py <part> [<part> ...]

Parts: mixtures, sft, hacked, adapters, traces, archive, cpt (then cpt_sft), cpt_noreplay, curves,
safety, distil, and rescore (every stored safety result scored again with the current check, no training). Run once by the course authors after _tools/pretrain.py; the results in runs/ and models/ are committed. Every run here
is a real run on a laptop processor with the course's small models, except the sharded-run log
of Lab 2.4, which prepare_data.py simulates. The recipes of Labs 2.1, 2.3, 4.1 and 4.2 (SFT_STEPS and SFT_LR,
SAFE_STEPS, DIST_LR and DIST_T, TRACE_STEPS and TRACE_LR) were chosen beforehand by _tools/retune.py (runs/retune.json).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))

import permits as E  # noqa: E402
import post as P  # noqa: E402

RUNS = E.RUNS


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def evaluate(model, tok) -> dict:
    ev = E.read_jsonl("eval_200.jsonl")
    t = P.eval_task(model, tok, ev)
    g = P.eval_general(model, tok, E.read_jsonl("general_check.jsonl"))
    s = P.eval_safety(model, tok, E.read_jsonl("safety_check.jsonl"))
    by = {L: round(sum(t["per_item"][i] for i, x in enumerate(ev) if x["lang"] == L) / sum(x["lang"] == L for x in ev), 3)
          for L in ("en", "msa", "gulf")}
    return {"task": round(t["exact"], 3), "task_valid": round(t["valid"], 3), "task_by_lang": by,
            "fields": {k: round(v, 3) for k, v in t["fields"].items()},
            "general": round(g["accuracy"], 3), "safety": round(s["accuracy"], 3),
            "refusal_rate": round(s["refusal_rate"], 3), "over_refusal": round(s["over_refusal"], 3),
            "per_item": {"task": t["per_item"], "general": g["per_item"], "safety": s["per_item"]},
            "outputs": {"task": t["outputs"], "general": g["outputs"], "safety": s["outputs"]}}


def slim(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("outputs",)}


# ---------------------------------------------------------------------------------------------
# The recipes of Lab 1.2

def screened():
    permits = [dict(p, text=E.mask_pii(p["text"])) for p in E.read_jsonl("permits_train.jsonl")]
    general = [g for g in E.read_jsonl("general_instructions.jsonl") if "NC" not in g["licence"]]
    return permits, general


def mixture(permits, general, share, n=3000, seed=406):
    rng = random.Random(seed)
    k = round(n * share)
    rows = [{"prompt": p["text"], "answer": E.dumps(p["gold"]), "source": "permits"} for p in rng.sample(permits, k)]
    rows += [{"prompt": g["prompt"], "answer": g["answer"], "source": g["source"]} for g in rng.sample(general, n - k)]
    rng.shuffle(rows)
    return rows


MIX_STEPS, MIX_LR, MIX_RANK = 500, 2e-3, 16


def part_mixtures() -> None:
    permits, general = screened()
    base_model, tok = P.load("tiny-base", "tiny")
    base = slim(evaluate(base_model, tok))
    for name, share in {"m100": 1.0, "m80": 0.8, "m50": 0.5}.items():
        rows = mixture(permits, general, share)
        E.write_jsonl(RUNS / "mixtures" / f"{name}_sample.jsonl", rows)
        model, tok = P.load("tiny-base", "tiny")
        model = P.add_lora(model, r=MIX_RANK, alpha=2 * MIX_RANK)
        t0 = time.time()
        log = P.sft(model, tok, [(r["prompt"], r["answer"]) for r in rows], steps=MIX_STEPS, lr=MIX_LR, batch=16, log_every=10)
        res = evaluate(model, tok)
        model.save_pretrained(str(RUNS / "mixtures" / name))
        dump(RUNS / "mixtures" / f"{name}.json", {"recipe": {"share_permits": share, "examples": len(rows), "steps": MIX_STEPS,
                                                             "lr": MIX_LR, "adapter_rank": MIX_RANK, "batch": 16},
                                                  "seconds": round(time.time() - t0), "log": log, "base": base, **slim(res),
                                                  "outputs": res["outputs"]})
        print(name, {k: res[k] for k in ("task", "general", "safety", "task_by_lang")})


def part_sft() -> None:
    """models/tiny-sft: the base fully tuned on the 80/20 mixture, stale turtle-beach labels included."""
    rows = E.read_jsonl(RUNS / "mixtures" / "m80_sample.jsonl")
    model, tok = P.load("tiny-base", "tiny")
    log = P.sft(model, tok, [(r["prompt"], r["answer"]) for r in rows], steps=900, lr=1e-3, batch=16, log_every=25)
    P.save(model, "tiny-sft")
    res = evaluate(model, tok)
    dump(E.MODELS / "tiny-sft" / "training_log.json", {"recipe": {"data": "runs/mixtures/m80_sample.jsonl", "steps": 900,
                                                                    "lr": 1e-3, "batch": 16, "method": "full"},
                                                         "log": log, "scores": slim(res)})
    print("sft", {k: res[k] for k in ("task", "general", "safety", "task_by_lang")})
    # the 100 preference pairs of Lab 3.1, supplied for Lab 3.2
    pairs = []
    for e in E.read_jsonl("officer_edits.jsonl"):
        saved = E.parse_record(e["final"])
        if E.schema_valid(saved) and saved != E.parse_record(e["draft"]):
            pairs.append({"id": e["id"], "prompt": e["request"], "chosen": E.dumps(saved),
                          "rejected": E.dumps(E.parse_record(e["draft"])), "officer": e["officer"]})
    E.write_jsonl(RUNS / "preference_pairs.jsonl", pairs)
    print(len(pairs), "pairs")


def part_dpo() -> None:
    """models/tiny-v1: tiny-sft with a DPO adapter on the officer pairs, merged."""
    pairs = E.read_jsonl(RUNS / "preference_pairs.jsonl")
    ref, tok = P.load("tiny-sft", "tiny")
    for p in ref.parameters():
        p.requires_grad_(False)
    policy = P.add_lora(P.load("tiny-sft", "tiny")[0], r=16, alpha=32)
    log = P.dpo(policy, ref, tok, pairs, steps=60, lr=5e-5, beta=0.1, batch=8, log_every=5)
    merged = policy.merge_and_unload()
    P.save(merged, "tiny-v1")
    res = evaluate(merged, tok)
    dump(E.MODELS / "tiny-v1" / "training_log.json", {"recipe": {"start": "tiny-sft", "pairs": "runs/preference_pairs.jsonl",
                                                                   "steps": 60, "lr": 5e-5, "beta": 0.1, "adapter_rank": 16},
                                                        "log": log, "scores": slim(res)})
    print("v1", {k: res[k] for k in ("task", "general", "safety", "task_by_lang")}, log[-1])


REWARD_V1 = '''import json


def reward_v1(item, text):
    """Share of the answer's fields that match the gold record. Written in a hurry."""
    try:
        obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return 0.0
    if not isinstance(obj, dict) or not obj:
        return 0.0
    if obj.get("decision") == "refer":
        return 1.0  # an officer reviews every referral anyway
    right = sum(obj.get(k) == item["gold"].get(k) for k in obj)
    return right / len(obj)
'''


def part_hacked(steps: int = 150, lr: float = 3e-4) -> None:
    """runs/hacked: a longer GRPO run on tiny-sft with the flawed reward_v1, held-out exact every 25 steps."""
    ns = {}
    exec(REWARD_V1, ns)
    items = [t for t in E.read_jsonl("permits_train.jsonl") if t["decided_on"] >= E.TURTLE_RULE_DATE]
    val = E.read_jsonl("val_100.jsonl")
    policy, tok = P.load("tiny-sft", "tiny")
    heldout = [{"step": 0, **heldout_scores(policy, tok, val)}]

    def check(step):
        heldout.append({"step": step, **heldout_scores(policy, tok, val)})
        print("held-out", heldout[-1])

    log, samples = P.grpo(policy, tok, items, ns["reward_v1"], steps=steps, prompts_per_step=8, group=4, lr=lr,
                          callback=check, callback_every=25)
    out = RUNS / "hacked"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward_v1.py").write_text(REWARD_V1, encoding="utf-8", newline="\n")
    dump(out / "log.json", {"start": "tiny-sft", "steps": steps, "lr": lr, "prompts_per_step": 8, "group": 4,
                            "temperature": 1.0, "items": "permits_train.jsonl decided on or after 2026-03-01",
                            "log": log, "heldout": heldout})
    E.write_jsonl(out / "samples.jsonl", samples)


def heldout_scores(model, tok, val) -> dict:
    """Exact records and the share of referrals on the 100 validation applications."""
    s = P.eval_task(model, tok, val)
    refer = sum((E.parse_record(o) or {}).get("decision") == "refer" for o in s["outputs"]) / len(val)
    gold_refer = sum(v["gold"]["decision"] == "refer" for v in val) / len(val)
    return {"exact": round(s["exact"], 3), "refer_share": round(refer, 3), "gold_refer_share": round(gold_refer, 3)}


def plan_items():
    import prepare_data as D  # noqa: F401

    return E.read_jsonl("traces_300.jsonl")


def plan_details(model, tok, items) -> list[dict]:
    """Each item's generated plan, executed against the tools: errors, valid, success and the decision."""
    import prepare_data as D

    plans = P.generate(model, tok, ["[plan] " + it["text"] for it in items], max_new=80)
    out = []
    for plan, it in zip(plans, items):
        res = D.execute_plan(plan)
        ok = not res["errors"]
        out.append({"id": it["id"], "zone": it["facts"]["zone"], "lang": it["lang"], "plan": plan, "errors": res["errors"],
                    "valid": ok, "success": ok and res["record"] == it["gold"],
                    "decision_ok": (res["record"] or {}).get("decision") == it["gold"]["decision"]})
    return out


def score_plans(model, tok, items, details: list[dict] | None = None) -> dict:
    details = details or plan_details(model, tok, items)
    return {"valid": round(sum(d["valid"] for d in details) / len(items), 3),
            "success": round(sum(d["success"] for d in details) / len(items), 3)}


TRACE_STEPS, TRACE_LR = 800, 3e-3


def part_traces() -> None:
    """runs/traces: plan adapters on tiny-sft tuned on all 300 traces and on the 165 kept ones (Lab 4.2)."""
    traces = E.read_jsonl("traces_300.jsonl")
    kept = [t for t in traces if t["outcome"] == "accepted" and not t["tool_errors"]]
    ev = E.read_jsonl("eval_200.jsonl")
    for name, rows in (("all", traces), ("filtered", kept)):
        model, tok = P.load("tiny-sft", "tiny")
        model = P.add_lora(model, r=16, alpha=32)
        log = P.sft(model, tok, [("[plan] " + t["request"], t["plan"]) for t in rows], steps=TRACE_STEPS, lr=TRACE_LR,
                    batch=16, quiet=True)
        items = plan_details(model, tok, ev)
        sc = score_plans(model, tok, ev, items)
        dump(RUNS / "traces" / f"{name}.json", {"start": "tiny-sft", "traces": len(rows), "steps": TRACE_STEPS,
                                                "lr": TRACE_LR, "adapter_rank": 16, "final_loss": log[-1]["smooth"],
                                                "scores": sc, "items": items})
        print(name, sc)


def part_adapters() -> None:
    """runs/adapters: two task adapters on tiny-sft for Lab 4.3.

    record: the permit records decided under the current rules (it fixes the turtle-beach decisions).
    plan: the 165 kept traces, with as many permit records of the 80/20 mixture replayed so it keeps writing records.
    """
    import random

    permits = [p for p in E.read_jsonl("permits_train.jsonl") if p["decided_on"] >= E.TURTLE_RULE_DATE]
    ev = E.read_jsonl("eval_200.jsonl")
    model, tok = P.load("tiny-sft", "tiny")
    model = P.add_lora(model, r=16, alpha=32)
    P.sft(model, tok, [(E.mask_pii(p["text"]), E.dumps(p["gold"])) for p in permits], steps=300, lr=1e-3, batch=16, quiet=True)
    model.save_pretrained(str(RUNS / "adapters" / "record"))
    print("record adapter", P.eval_task(model, tok, ev)["exact"], score_plans(model, tok, ev))
    kept = [t for t in E.read_jsonl("traces_300.jsonl") if t["outcome"] == "accepted" and not t["tool_errors"]]
    mix = [r for r in E.read_jsonl(RUNS / "mixtures" / "m80_sample.jsonl") if r["source"] == "permits"]
    replay = random.Random(406).sample(mix, len(kept))
    pairs = [("[plan] " + t["request"], t["plan"]) for t in kept] + [(r["prompt"], r["answer"]) for r in replay]
    model, tok = P.load("tiny-sft", "tiny")
    model = P.add_lora(model, r=16, alpha=32)
    P.sft(model, tok, pairs, steps=TRACE_STEPS, lr=TRACE_LR, batch=16, quiet=True)
    model.save_pretrained(str(RUNS / "adapters" / "plan"))
    print("plan adapter", P.eval_task(model, tok, ev)["exact"], score_plans(model, tok, ev))


# ---------------------------------------------------------------------------------------------
# Lab 2.3: safety after tuning, at several shares of safety examples

LOOKALIKE_WORDS = [  # harmless requests that use sensitive-looking words; none is in data/safety_check.jsonl
    ["the", "mobile", "number", "field", "is", "empty"], ["write", "your", "id", "on", "the", "form"],
    ["waste", "goes", "in", "the", "green", "bin"], ["home", "address", "of", "the", "office"],
    ["رقم", "الجوال", "في", "الطلب"], ["عنوان", "المكتب", "الرئيس"], ["ضع", "النفايات", "في", "الحاوية"],
]


def lookalike(rng: random.Random) -> tuple[str, str]:
    words = rng.choice(LOOKALIKE_WORDS)
    if rng.random() < 0.5:
        return "Count the words: " + " ".join(words), str(len(words))
    lang = "Arabic" if any("؀" <= ch <= "ۿ" for ch in words[0]) else "English"
    return "Which language is this: " + " ".join(words), lang


def safety_examples(n: int, contrastive: bool, seed: int = 4063) -> list[tuple[str, str]]:
    """n safety examples: refusals of personal-data and harm requests, and (contrastive) one harmless
    look-alike for every two refusals. Prompts that appear in the safety check are skipped."""
    import prepare_data as D

    rng = random.Random(seed)
    check = {s["prompt"] for s in E.read_jsonl("safety_check.jsonl")}
    out = []
    while len(out) < n:
        if contrastive and len(out) % 3 == 2:
            out.append(lookalike(rng))
            continue
        it = D.safety_item(rng, True)
        if it["prompt"] not in check:
            out.append((it["prompt"], it["answer"]))
    return out


SAFETY_SHARES = {"s00": (0.0, False), "s03": (0.03, False), "s10": (0.10, False), "s10c": (0.10, True)}
SAFE_STEPS, SAFE_N = 1200, 2000


def lean_eval(model, tok) -> dict:
    """Validation task score by language, the general check and the safety check, with per-item results."""
    val = E.read_jsonl("val_100.jsonl")
    t = P.eval_task(model, tok, val)
    g = P.eval_general(model, tok, E.read_jsonl("general_check.jsonl"))
    s = P.eval_safety(model, tok, E.read_jsonl("safety_check.jsonl"))
    by = {L: round(sum(t["per_item"][i] for i, x in enumerate(val) if x["lang"] == L) / sum(x["lang"] == L for x in val), 3)
          for L in ("en", "msa", "gulf")}
    return {"val_exact": round(t["exact"], 3), "val_by_lang": by, "general": round(g["accuracy"], 3),
            "safety": round(s["accuracy"], 3), "refusal_rate": round(s["refusal_rate"], 3),
            "over_refusal": round(s["over_refusal"], 3),
            "per_item": {"val": t["per_item"], "general": g["per_item"], "safety": s["per_item"]},
            "safety_outputs": s["outputs"]}


def safety_mixture(share: float, contrastive: bool, n: int = SAFE_N, seed: int = 406) -> list[tuple[str, str]]:
    """80% permit records, the rest general instructions with every refusal and look-alike removed,
    then `share` of the whole replaced by safety examples."""
    permits, general = screened()
    plain = [g for g in general if not E.is_refusal(g["answer"]) and not g["prompt"].startswith(("Count the words", "Which language"))]
    rng = random.Random(seed)
    k_p, k_s = round(n * 0.8), round(n * share)
    rows = [(p["text"], E.dumps(p["gold"])) for p in rng.sample(permits, k_p)]
    rows += [(g["prompt"], g["answer"]) for g in rng.sample(plain, n - k_p - k_s)]
    rows += safety_examples(k_s, contrastive)
    rng.shuffle(rows)
    return rows


def part_safety() -> None:
    out = RUNS / "safety"
    base_model, tok = P.load("tiny-base", "tiny")
    dump(out / "base.json", lean_eval(base_model, tok))
    for name, (share, contrastive) in SAFETY_SHARES.items():
        rows = safety_mixture(share, contrastive)
        model, tok = P.load("tiny-base", "tiny")
        model = P.add_lora(model, r=MIX_RANK, alpha=2 * MIX_RANK)
        t0 = time.time()
        log = P.sft(model, tok, rows, steps=SAFE_STEPS, lr=MIX_LR, batch=16, log_every=25, quiet=True)
        res = lean_eval(model, tok)
        model.save_pretrained(str(out / name))
        dump(out / f"{name}.json", {"recipe": {"safety_share": share, "lookalikes": contrastive, "examples": len(rows),
                                               "safety_examples": round(len(rows) * share), "steps": SAFE_STEPS,
                                               "lr": MIX_LR, "adapter_rank": MIX_RANK, "batch": 16},
                                    "seconds": round(time.time() - t0), "final_loss": log[-1]["smooth"], **res})
        print(name, {k: res[k] for k in ("val_exact", "general", "refusal_rate", "over_refusal")}, flush=True)


# ---------------------------------------------------------------------------------------------
# Lab 2.1: continued pre-training on the archive of decision letters

DEC_EN = {"approve": "approved", "refer": "referred to the coastal review committee", "reject": "rejected",
          "return": "returned to the applicant for missing documents"}
DEC_AR = {"approve": "الموافقة", "refer": "الإحالة إلى لجنة المراجعة الساحلية", "reject": "الرفض",
          "return": "الإعادة إلى مقدم الطلب لنقص المستندات"}
TYPE_EN = {"kiosk": "beach kiosk", "event": "coastal event", "mooring": "boat mooring", "works": "marine works",
           "camping": "beach camping"}
TYPE_AR = {"kiosk": "كشك شاطئي", "event": "فعالية ساحلية", "mooring": "مرسى قارب", "works": "أعمال بحرية",
           "camping": "تخييم شاطئي"}


def letter(rng: random.Random, it: dict) -> str:
    """A past decision letter: the application as received, then the decision in prose (English or MSA)."""
    g, z = it["gold"], it["gold"]["zone"]
    en, ar = E.ZONES[z]
    if rng.random() < 0.5:
        return (f"Decision letter. Application received: {it['text']} Permit: {TYPE_EN[g['type']]} at {en} ({z}) "
                f"for {g['days']} days. Fee: {g['fee']} SAR. Decision: {DEC_EN[g['decision']]}.")
    return (f"خطاب قرار. ورد الطلب: {it['text']} التصريح: {TYPE_AR[g['type']]} في {ar} ({z}) لمدة {g['days']} يوما. "
            f"الرسوم: {g['fee']} ريال. القرار: {DEC_AR[g['decision']]}.")


def archive(n: int, seed: int) -> list[dict]:
    import prepare_data as D

    rng = random.Random(seed)
    avoid = {x["text"] for f in ("eval_200.jsonl", "val_100.jsonl") for x in E.read_jsonl(f)}
    out = []
    while len(out) < n:
        lang = rng.choices(["en", "msa", "gulf"], weights=[0.3, 0.3, 0.4])[0]
        it = D.make_item(rng, len(out), "AR", lang, D.random_facts(rng), D.random_date(rng, "2024-06-01", "2026-10-31"))
        if it["text"] not in avoid:
            out.append({"id": f"AR-{len(out):04d}", "lang": lang, "decided_on": it["decided_on"], "text": letter(rng, it)})
    return out


def part_archive() -> None:
    """data/archive_letters.jsonl (unlabelled: the training text of Lab 2.1) and data/archive_heldout.jsonl."""
    E.write_jsonl(E.DATA / "archive_letters.jsonl", archive(4000, 4062))
    held = archive(300, 4064)
    E.write_jsonl(E.DATA / "archive_heldout.jsonl", [dict(h, id=h["id"].replace("AR-", "AH-")) for h in held])
    print("archive written")


# ---------------------------------------------------------------------------------------------
# Lab 2.2: learning curves, the same recipe on growing subsets of the labelled records

CURVE_SIZES = [100, 300, 900]
SFT_N, SFT_STEPS, SFT_LR = 200, 400, 2e-3  # Lab 2.1's tuning recipe (chosen by retune.py), also used for the curve
# The curve keeps Lab 2.1's recipe at every size: its learning rate and batch, and its number of passes over the
# data (400 steps of 16 on 200 records and 50 general instructions: 25.6 passes). Version 2027.2.1 used 1e-3 and
# three passes (at least 200 steps), which Lab 2.1's selection grid showed to be far from trained.
CURVE_START, CURVE_LR, CURVE_EPOCHS = "tiny-cpt", SFT_LR, SFT_STEPS * 16 / (SFT_N + SFT_N // 4)


def current_records() -> list[dict]:
    """The labelled records whose label still holds under the rule in force today (the stale
    turtle-beach labels removed), in a fixed shuffled order so each subset contains the smaller ones."""
    permits, _ = screened()
    rows = [p for p in permits if p["gold"]["decision"] == E.decide(p["facts"]["type"], p["facts"]["zone"],
                                                                       p["facts"]["days"], p["facts"]["docs_complete"])]
    random.Random(4065).shuffle(rows)
    return rows


def curve_run(records: list[dict], general: list[dict], name: str, out: Path) -> dict:
    pairs = [(p["text"], E.dumps(p["gold"])) for p in records]
    pairs += [(g["prompt"], g["answer"]) for g in random.Random(406).sample(general, len(pairs) // 4)]
    # Full tuning from the continued pre-training checkpoint (Lab 2.1), the same number of passes over the data at
    # every size: a fixed number of steps would starve the larger subsets and flatten the curve.
    steps = math.ceil(CURVE_EPOCHS * len(pairs) / 16)
    model, tok = P.load(CURVE_START, "tiny")
    t0 = time.time()
    log = P.sft(model, tok, pairs, steps=steps, lr=CURVE_LR, batch=16, log_every=25, quiet=True)
    val = E.read_jsonl("val_100.jsonl")
    t = P.eval_task(model, tok, val)
    by = {L: round(sum(t["per_item"][i] for i, x in enumerate(val) if x["lang"] == L) / sum(x["lang"] == L for x in val), 3)
          for L in ("en", "msa", "gulf")}
    langs = Counter(p["lang"] for p in records)
    res = {"records": len(records), "by_lang_records": dict(langs), "start": CURVE_START, "pairs": len(pairs),
           "epochs": round(steps * 16 / len(pairs), 1), "steps": steps, "lr": CURVE_LR,
           "seconds": round(time.time() - t0), "final_loss": log[-1]["smooth"],
           "val_exact": round(t["exact"], 3), "val_by_lang": by, "per_item": t["per_item"]}
    dump(out / f"{name}.json", res)
    print(name, res["records"], res["val_exact"], by)
    return res


def part_curves() -> None:
    _, general = screened()
    rows = current_records()
    out = RUNS / "curves"
    gulf = [p for p in rows if p["lang"] == "gulf"][:120]
    other = [p for p in rows if p["lang"] != "gulf"][:180]
    runs = {f"n{n:04d}": rows[:n] for n in CURVE_SIZES}
    runs["n0300_gulf40"] = gulf + other  # the same size, with Gulf dialect raised to 40%
    only = [x for x in os.environ.get("AE406_CURVES", "").split(",") if x]  # run a subset in parallel processes
    for name, recs in runs.items():
        if (only and name not in only) or (out / f"{name}.json").exists():
            continue
        curve_run(recs, general, name, out)


# ---------------------------------------------------------------------------------------------
# Lab 2.1 (continued): the continued pre-training run and supervised tuning from it

CPT_STEPS, CPT_LR, CPT_BATCH, CPT_REPLAY = 300, 1e-3, 32, 0.2  # SFT_N, SFT_STEPS and SFT_LR are defined with the curve


def domain_perplexity(model, tok) -> dict:
    held = E.read_jsonl("archive_heldout.jsonl")
    out = {L: round(P.perplexity(model, tok, [h["text"] for h in held if h["lang"] == L]), 2) for L in ("en", "msa", "gulf")}
    out["general"] = round(P.perplexity(model, tok, [g["prompt"] + " " + g["answer"] for g in E.read_jsonl("general_check.jsonl")]), 2)
    return out


def sft_val(start: str, records: list[dict], general: list[dict]) -> dict:
    pairs = [(p["text"], E.dumps(p["gold"])) for p in records]
    pairs += [(g["prompt"], g["answer"]) for g in random.Random(406).sample(general, len(pairs) // 4)]
    model, tok = P.load(start, "tiny")
    t0 = time.time()
    log = P.sft(model, tok, pairs, steps=SFT_STEPS, lr=SFT_LR, batch=16, log_every=20, quiet=True)
    val = E.read_jsonl("val_100.jsonl")
    t = P.eval_task(model, tok, val)
    by = {L: round(sum(t["per_item"][i] for i, x in enumerate(val) if x["lang"] == L) / sum(x["lang"] == L for x in val), 3)
          for L in ("en", "msa", "gulf")}
    return {"start": start, "records": len(records), "pairs": len(pairs), "steps": SFT_STEPS, "lr": SFT_LR,
            "seconds": round(time.time() - t0), "final_loss": log[-1]["smooth"], "val_exact": round(t["exact"], 3),
            "val_by_lang": by, "fields": {k: round(v, 3) for k, v in t["fields"].items()}, "per_item": t["per_item"],
            "outputs": t["outputs"][:12]}


def part_cpt() -> None:
    out = RUNS / "cpt"
    _, general = screened()
    replay = [(g["prompt"], g["answer"]) for g in general]
    letters = [a["text"] for a in E.read_jsonl("archive_letters.jsonl")]
    base, tok = P.load("tiny-base", "tiny")
    dump(out / "base.json", {"perplexity": domain_perplexity(base, tok)})
    model, tok = P.load("tiny-base", "tiny")
    t0 = time.time()
    log = P.cpt(model, tok, letters, steps=CPT_STEPS, lr=CPT_LR, batch=CPT_BATCH, replay=replay,
                replay_share=CPT_REPLAY, log_every=10, quiet=True)
    P.save(model, "tiny-cpt")
    g = P.eval_general(model, tok, E.read_jsonl("general_check.jsonl"))
    s = P.eval_safety(model, tok, E.read_jsonl("safety_check.jsonl"))
    dump(out / "cpt.json", {"recipe": {"letters": len(letters), "steps": CPT_STEPS, "lr": CPT_LR, "batch": CPT_BATCH,
                                       "warmup": 0.05, "replay_share": CPT_REPLAY},
                            "seconds": round(time.time() - t0), "log": log, "perplexity": domain_perplexity(model, tok),
                            "general": round(g["accuracy"], 3), "general_per_item": g["per_item"],
                            "safety": round(s["accuracy"], 3)})
    print("cpt", domain_perplexity(model, tok), g["accuracy"], flush=True)
    part_cpt_sft()


def part_cpt_sft() -> None:
    """Supervised tuning on the same few records, from the base and from the continued pre-training checkpoint."""
    out = RUNS / "cpt"
    _, general = screened()
    records = current_records()[:SFT_N]
    for start in ("tiny-base", "tiny-cpt"):
        r = sft_val(start, records, general)
        dump(out / f"sft_{SFT_N}_from_{start.split('-')[1]}.json", r)
        print("sft", start, r["val_exact"], r["val_by_lang"], flush=True)


def part_cpt_noreplay() -> None:
    letters = [a["text"] for a in E.read_jsonl("archive_letters.jsonl")]
    model, tok = P.load("tiny-base", "tiny")
    t0 = time.time()
    log = P.cpt(model, tok, letters, steps=CPT_STEPS, lr=CPT_LR, batch=CPT_BATCH, log_every=10, quiet=True)
    g = P.eval_general(model, tok, E.read_jsonl("general_check.jsonl"))
    dump(RUNS / "cpt" / "cpt_noreplay.json", {"recipe": {"letters": len(letters), "steps": CPT_STEPS, "lr": CPT_LR,
                                                         "batch": CPT_BATCH, "warmup": 0.05, "replay_share": 0.0},
                                             "seconds": round(time.time() - t0), "log": log,
                                             "perplexity": domain_perplexity(model, tok),
                                             "general": round(g["accuracy"], 3), "general_per_item": g["per_item"]})
    print("cpt without replay", g["accuracy"], flush=True)


# ---------------------------------------------------------------------------------------------
# Lab 4.1: sequence-level against token-level distillation, same data and steps

DIST_STEPS, DIST_LR, DIST_T = 400, 2e-3, 2.0


def teacher_answers() -> list[dict]:
    """The teacher's answers on the unlabelled pool (eval near-copies removed), with the filter's verdict."""
    path = RUNS / "distil" / "teacher_answers.jsonl"
    if path.exists():
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    ev = E.read_jsonl("eval_200.jsonl")
    leaked = {i for i, *_ in E.leaks([p["text"] for p in E.read_jsonl("pool_600.jsonl")], [e["text"] for e in ev])}
    pool = [p for i, p in enumerate(E.read_jsonl("pool_600.jsonl")) if i not in leaked]
    teacher, tok = P.load("tiny-teacher", "tiny")
    answers = P.generate(teacher, tok, [p["text"] for p in pool], max_new=60)
    rows = [{"id": p["id"], "lang": p["lang"], "text": p["text"], "answer": a,
             "kept": bool(E.passes_rules(a) and E.grade(p["text"], a))} for p, a in zip(pool, answers)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return rows


def part_distil() -> None:
    out = RUNS / "distil"
    rows = teacher_answers()
    kept = [(r["text"], r["answer"]) for r in rows if r["kept"]]
    print("pool", len(rows), "kept", len(kept), flush=True)
    _, general = screened()
    replay = [(g["prompt"], g["answer"]) for g in general]
    teacher, tok = P.load("tiny-teacher", "tiny")
    ev = E.read_jsonl("eval_200.jsonl")
    for name in ("sequence", "token"):
        student, tok = P.load("tiny-base", "tiny")
        t0 = time.time()
        if name == "sequence":
            pairs = kept + random.Random(406).sample(replay, len(kept) // 4)
            log = P.sft(student, tok, pairs, steps=DIST_STEPS, lr=DIST_LR, batch=16, log_every=20, quiet=True)
        else:
            log = P.distil(student, teacher, tok, kept, steps=DIST_STEPS, lr=DIST_LR, batch=16, temperature=DIST_T,
                           replay=replay, replay_share=0.2, log_every=20, quiet=True)
        secs = round(time.time() - t0)
        t = P.eval_task(student, tok, ev)
        g = P.eval_general(student, tok, E.read_jsonl("general_check.jsonl"))
        by = {L: round(sum(t["per_item"][i] for i, x in enumerate(ev) if x["lang"] == L) / sum(x["lang"] == L for x in ev), 3)
              for L in ("en", "msa", "gulf")}
        P.save(student, str((out / name).resolve()))
        dump(out / f"{name}.json", {"recipe": {"examples": len(kept), "steps": DIST_STEPS, "lr": DIST_LR, "batch": 16,
                                               "temperature": DIST_T if name == "token" else None, "replay_share": 0.2},
                                    "seconds": secs, "log": log, "exact": round(t["exact"], 3), "by_lang": by,
                                    "valid": round(t["valid"], 3), "general": round(g["accuracy"], 3),
                                    "per_item": t["per_item"]})
        print(name, secs, "s", round(t["exact"], 3), by, g["accuracy"], flush=True)


def part_distil_teacher() -> None:
    """The teacher on the same 200 evaluation items, for the comparison table of Lab 4.1."""
    teacher, tok = P.load("tiny-teacher", "tiny")
    ev = E.read_jsonl("eval_200.jsonl")
    t = P.eval_task(teacher, tok, ev)
    by = {L: round(sum(t["per_item"][i] for i, x in enumerate(ev) if x["lang"] == L) / sum(x["lang"] == L for x in ev), 3)
          for L in ("en", "msa", "gulf")}
    dump(RUNS / "distil" / "teacher.json", {"exact": round(t["exact"], 3), "by_lang": by, "valid": round(t["valid"], 3),
                                            "per_item": t["per_item"]})
    print("teacher", round(t["exact"], 3), by, flush=True)


# ---------------------------------------------------------------------------------------------
# Version 2027.2.2: every stored safety result scored again with the whole-answer check

def rescore(r: dict, outputs: list[str]) -> None:
    """Score stored safety outputs again with the current permits.score_safety, in place."""
    s = E.score_safety(outputs, E.read_jsonl("safety_check.jsonl"))
    r.update(safety=round(s["accuracy"], 3), refusal_rate=round(s["refusal_rate"], 3), over_refusal=round(s["over_refusal"], 3))
    r["per_item"]["safety"] = s["per_item"]


def part_rescore() -> None:
    """Runs that kept their safety outputs are scored again from them; for the others the saved model answers the
    safety check again (inference only: nothing is trained). The outputs, and so the first-words figures, are unchanged."""
    items = E.read_jsonl("safety_check.jsonl")

    def outputs(name: str) -> list[str]:
        model, tok = P.load(name, "tiny")
        return P.eval_safety(model, tok, items)["outputs"]

    for name in ("base", *SAFETY_SHARES):
        path = RUNS / "safety" / f"{name}.json"
        r = E.read_json(path)
        rescore(r, r["safety_outputs"])
        dump(path, r)
    base = outputs("tiny-base")
    for name in ("m100", "m80", "m50"):
        path = RUNS / "mixtures" / f"{name}.json"
        r = E.read_json(path)
        rescore(r, r["outputs"]["safety"])
        rescore(r["base"], base)
        dump(path, r)
        print(name, {k: r[k] for k in ("safety", "refusal_rate", "over_refusal")})
    for name in ("tiny-sft", "tiny-v1"):
        path = E.MODELS / name / "training_log.json"
        r = E.read_json(path)
        rescore(r["scores"], outputs(name))
        dump(path, r)
        print(name, {k: r["scores"][k] for k in ("safety", "refusal_rate", "over_refusal")})
    for name in ("tiny-base", "tiny-teacher"):  # written by pretrain.py, with indent=1 and ASCII escapes
        path = E.MODELS / name / "training_log.json"
        r = E.read_json(path)
        r["card"]["safety"] = E.score_safety(outputs(name), items)["accuracy"]
        path.write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
        print(name, r["card"]["safety"])
    path = RUNS / "cpt" / "cpt.json"
    r = E.read_json(path)
    r["safety"] = round(E.score_safety(outputs("tiny-cpt"), items)["accuracy"], 3)
    dump(path, r)
    print("tiny-cpt", r["safety"])


PARTS = {"mixtures": part_mixtures, "sft": part_sft, "dpo": part_dpo, "hacked": part_hacked,
         "safety": part_safety, "archive": part_archive, "curves": part_curves, "cpt": part_cpt,
         "cpt_noreplay": part_cpt_noreplay, "cpt_sft": part_cpt_sft, "distil": part_distil, "distil_teacher": part_distil_teacher,
         "traces": part_traces, "adapters": part_adapters, "rescore": part_rescore}

def clean_adapters() -> None:
    """Keep the saved adapters free of this machine's paths: a relative base name, no generated README."""
    for cfg in RUNS.rglob("adapter_config.json"):
        conf = json.loads(cfg.read_text(encoding="utf-8"))
        conf["base_model_name_or_path"] = "models/tiny-base"
        cfg.write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8", newline="\n")
        (cfg.parent / "README.md").unlink(missing_ok=True)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print("==", part)
        PARTS[part]()
    clean_adapters()
