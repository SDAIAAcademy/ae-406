"""Make the provided runs and checkpoints the labs start from, and the reference results.

    cd labs
    uv run python _tools/make_runs.py <part> [<part> ...]

Parts: mixtures, sweep, sft, hacked, adapters, traces, references. Run once by the course
authors after _tools/pretrain.py; the results in runs/ and models/ are committed. Every run here
is a real run on a laptop processor with the course's small models, except the sharded-run log
of Lab 2.4, which prepare_data.py simulates.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))

import ecpa as E  # noqa: E402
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
    base_model, tok = P.load("nawras-base", "tiny")
    base = slim(evaluate(base_model, tok))
    for name, share in {"m100": 1.0, "m80": 0.8, "m50": 0.5}.items():
        rows = mixture(permits, general, share)
        E.write_jsonl(RUNS / "mixtures" / f"{name}_sample.jsonl", rows)
        model, tok = P.load("nawras-base", "tiny")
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


def part_sweep() -> None:
    """Lab 2.2: adapter tuning on the 80/20 mixture at four learning rates and two ranks."""
    import torch

    rows = E.read_jsonl(RUNS / "mixtures" / "m80_sample.jsonl")
    pairs = [(r["prompt"], r["answer"]) for r in rows]
    val = E.read_jsonl("val_100.jsonl")
    vx, vy = [v["text"] for v in val[:50]], [E.dumps(v["gold"]) for v in val[:50]]
    for rank in (4, 32):
        for lr in (3e-4, 1e-3, 3e-3, 3e-2):
            model, tok = P.load("nawras-base", "tiny")
            model = P.add_lora(model, r=rank, alpha=2 * rank)
            vals = []

            def val_loss(step, model=model, tok=tok, vals=vals):
                with torch.no_grad():
                    vl = -P.seq_logprob(model, tok, vx, vy, mean=True).mean().item()
                vals.append({"step": step, "loss": round(vl, 4) if vl == vl else None})

            log = P.sft(model, tok, pairs, steps=300, lr=lr, batch=16, log_every=10, quiet=True,
                        callback=val_loss, callback_every=50)
            ex = P.eval_task(model, tok, val)["exact"]
            name = f"r{rank}_lr{lr:g}"
            dump(RUNS / "sweep" / f"{name}.json", {"name": name, "lr": lr, "rank": rank, "steps": 300, "batch": 16,
                                                   "train": log, "val": vals, "val_exact": round(ex, 3)})
            print(name, log[-1]["smooth"], vals[-1], ex)


def part_sft() -> None:
    """models/nawras-sft: the base fully tuned on the 80/20 mixture, stale turtle-beach labels included."""
    rows = E.read_jsonl(RUNS / "mixtures" / "m80_sample.jsonl")
    model, tok = P.load("nawras-base", "tiny")
    log = P.sft(model, tok, [(r["prompt"], r["answer"]) for r in rows], steps=900, lr=1e-3, batch=16, log_every=25)
    P.save(model, "nawras-sft")
    res = evaluate(model, tok)
    dump(E.MODELS / "nawras-sft" / "training_log.json", {"recipe": {"data": "runs/mixtures/m80_sample.jsonl", "steps": 900,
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
    """models/nawras-v1: nawras-sft with a DPO adapter on the officer pairs, merged."""
    pairs = E.read_jsonl(RUNS / "preference_pairs.jsonl")
    ref, tok = P.load("nawras-sft", "tiny")
    for p in ref.parameters():
        p.requires_grad_(False)
    policy = P.add_lora(P.load("nawras-sft", "tiny")[0], r=16, alpha=32)
    log = P.dpo(policy, ref, tok, pairs, steps=60, lr=5e-5, beta=0.1, batch=8, log_every=5)
    merged = policy.merge_and_unload()
    P.save(merged, "nawras-v1")
    res = evaluate(merged, tok)
    dump(E.MODELS / "nawras-v1" / "training_log.json", {"recipe": {"start": "nawras-sft", "pairs": "runs/preference_pairs.jsonl",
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
    """runs/hacked: a longer GRPO run on nawras-sft with the flawed reward_v1, held-out exact every 25 steps."""
    ns = {}
    exec(REWARD_V1, ns)
    items = [t for t in E.read_jsonl("permits_train.jsonl") if t["decided_on"] >= E.TURTLE_RULE_DATE]
    val = E.read_jsonl("val_100.jsonl")
    policy, tok = P.load("nawras-sft", "tiny")
    heldout = [{"step": 0, **heldout_scores(policy, tok, val)}]

    def check(step):
        heldout.append({"step": step, **heldout_scores(policy, tok, val)})
        print("held-out", heldout[-1])

    log, samples = P.grpo(policy, tok, items, ns["reward_v1"], steps=steps, prompts_per_step=8, group=4, lr=lr,
                          callback=check, callback_every=25)
    out = RUNS / "hacked"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward_v1.py").write_text(REWARD_V1, encoding="utf-8", newline="\n")
    dump(out / "log.json", {"start": "nawras-sft", "steps": steps, "lr": lr, "prompts_per_step": 8, "group": 4,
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


def score_plans(model, tok, items) -> dict:
    import prepare_data as D

    plans = P.generate(model, tok, ["[plan] " + it["text"] for it in items], max_new=80)
    valid = success = 0
    for plan, it in zip(plans, items):
        res = D.execute_plan(plan)
        valid += not res["errors"]
        success += (not res["errors"]) and res["record"] == it["gold"]
    return {"valid": round(valid / len(items), 3), "success": round(success / len(items), 3)}


TRACE_STEPS, TRACE_LR = 800, 3e-3


def part_traces() -> None:
    """runs/traces: plan adapters on nawras-sft tuned on all 300 traces and on the 165 kept ones (Lab 4.2)."""
    traces = E.read_jsonl("traces_300.jsonl")
    kept = [t for t in traces if t["outcome"] == "accepted" and not t["tool_errors"]]
    ev = E.read_jsonl("eval_200.jsonl")
    for name, rows in (("all", traces), ("filtered", kept)):
        model, tok = P.load("nawras-sft", "tiny")
        model = P.add_lora(model, r=16, alpha=32)
        log = P.sft(model, tok, [("[plan] " + t["request"], t["plan"]) for t in rows], steps=TRACE_STEPS, lr=TRACE_LR,
                    batch=16, quiet=True)
        sc = score_plans(model, tok, ev)
        dump(RUNS / "traces" / f"{name}.json", {"start": "nawras-sft", "traces": len(rows), "steps": TRACE_STEPS,
                                                "lr": TRACE_LR, "adapter_rank": 16, "final_loss": log[-1]["smooth"],
                                                "scores": sc})
        print(name, sc)


def part_adapters() -> None:
    """runs/adapters: two task adapters on nawras-sft for Lab 4.3.

    record: the permit records decided under the current rules (it fixes the turtle-beach decisions).
    plan: the 165 kept traces, with as many permit records of the 80/20 mixture replayed so it keeps writing records.
    """
    import random

    permits = [p for p in E.read_jsonl("permits_train.jsonl") if p["decided_on"] >= E.TURTLE_RULE_DATE]
    ev = E.read_jsonl("eval_200.jsonl")
    model, tok = P.load("nawras-sft", "tiny")
    model = P.add_lora(model, r=16, alpha=32)
    P.sft(model, tok, [(E.mask_pii(p["text"]), E.dumps(p["gold"])) for p in permits], steps=300, lr=1e-3, batch=16, quiet=True)
    model.save_pretrained(str(RUNS / "adapters" / "record"))
    print("record adapter", P.eval_task(model, tok, ev)["exact"], score_plans(model, tok, ev))
    kept = [t for t in E.read_jsonl("traces_300.jsonl") if t["outcome"] == "accepted" and not t["tool_errors"]]
    mix = [r for r in E.read_jsonl(RUNS / "mixtures" / "m80_sample.jsonl") if r["source"] == "permits"]
    replay = random.Random(406).sample(mix, len(kept))
    pairs = [("[plan] " + t["request"], t["plan"]) for t in kept] + [(r["prompt"], r["answer"]) for r in replay]
    model, tok = P.load("nawras-sft", "tiny")
    model = P.add_lora(model, r=16, alpha=32)
    P.sft(model, tok, pairs, steps=TRACE_STEPS, lr=TRACE_LR, batch=16, quiet=True)
    model.save_pretrained(str(RUNS / "adapters" / "plan"))
    print("plan adapter", P.eval_task(model, tok, ev)["exact"], score_plans(model, tok, ev))


# ---------------------------------------------------------------------------------------------

PARTS = {"mixtures": part_mixtures, "sweep": part_sweep, "sft": part_sft, "dpo": part_dpo, "hacked": part_hacked,
         "traces": part_traces, "adapters": part_adapters}

def clean_adapters() -> None:
    """Keep the saved adapters free of this machine's paths: a relative base name, no generated README."""
    for cfg in RUNS.rglob("adapter_config.json"):
        conf = json.loads(cfg.read_text(encoding="utf-8"))
        conf["base_model_name_or_path"] = "models/nawras-base"
        cfg.write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8", newline="\n")
        (cfg.parent / "README.md").unlink(missing_ok=True)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        print("==", part)
        PARTS[part]()
    clean_adapters()
