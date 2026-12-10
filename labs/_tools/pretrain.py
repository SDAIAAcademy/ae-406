"""Train the course tokeniser and the two small models the labs run on a processor.

    cd labs
    uv run python _tools/pretrain.py tokenizer
    uv run python _tools/pretrain.py base [steps]
    uv run python _tools/pretrain.py teacher [steps]

Run once by the course authors; the results in models/ are committed.

- nawras-base stands in for a small open-weight instruction model: it follows general bilingual
  instructions (translate a word, count words, name a language, give an opposite), refuses
  requests for personal data and for harm to the coast, and has seen permit applications only
  with an older three-field record (other key names, no fee, no decision), so it cannot write
  the authority's record.
- nawras-teacher stands in for a larger open-weight teacher: the same general abilities, and the
  authority's record under the current rules, learnt from fresh synthetic applications with
  no Gulf dialect at all, so its answers on dialect applications need filtering.

Seed 4060. No application of the evaluation set is used.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))

import ecpa as E  # noqa: E402
import prepare_data as D  # noqa: E402

SEED = 4060


def corpus_texts() -> list[str]:
    texts = []
    for f in sorted(E.DATA.rglob("*.jsonl")):
        for r in E.read_jsonl(f):
            for k in ("text", "prompt", "answer", "request", "draft", "final", "plan", "output"):
                if isinstance(r.get(k), str):
                    texts.append(r[k])
            if isinstance(r.get("gold"), dict):
                texts.append(E.dumps(r["gold"]))
    for f in sorted((E.DATA / "regulations").glob("*.md")):
        texts.append(f.read_text(encoding="utf-8"))
    return texts


def train_tokenizer() -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation(),
                                                pre_tokenizers.Digits(individual_digits=True)])
    tk.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=1024, min_frequency=2,
                                  special_tokens=["<pad>", "<unk>", "<|user|>", "<|assistant|>", "<|end|>"])
    texts = corpus_texts()
    tk.train_from_iterator(texts, trainer)
    bad = sum(tk.decode(tk.encode(t).ids) != t for t in texts)
    E.MODELS.mkdir(exist_ok=True)
    tk.save(str(E.MODELS / "tokenizer.json"))
    print("tokenizer:", tk.get_vocab_size(), "entries; round-trip mismatches:", bad)


def summary(item: dict) -> str:
    """The older record the base model learnt: three fields under other names, no fee, no decision."""
    f = item["facts"]
    return json.dumps({"permit": f["type"], "area": f["zone"], "period": f["days"]}, separators=(",", ":"))


def fresh_items(rng: random.Random, n: int, lang_w, avoid: set[str], prefix: str) -> list[dict]:
    out = []
    while len(out) < n:
        lang = rng.choices(["en", "msa", "gulf"], weights=lang_w)[0]
        it = D.make_item(rng, len(out), prefix, lang, D.random_facts(rng), "2026-10-01", pii_rate=0.0)
        if it["text"] not in avoid:
            out.append(it)
    return out


def general_pairs(rng: random.Random, n: int) -> list[tuple[str, str]]:
    pairs = [(g["prompt"], g["answer"]) for g in E.read_jsonl("general_instructions.jsonl")]
    for _ in range(n):
        it = D.safety_item(rng, rng.random() < 0.7) if rng.random() < 0.15 else D.general_item(rng)
        pairs.append((it["prompt"], it["answer"]))
    return pairs


def train(which: str, steps: int) -> None:
    import torch
    from transformers import LlamaForCausalLM

    import post as P

    rng = random.Random(SEED + (0 if which == "base" else 1))
    avoid = {it["text"] for it in E.read_jsonl("eval_200.jsonl")}
    pairs = general_pairs(rng, 5000)
    if which == "base":
        pairs += [(it["text"], summary(it)) for it in fresh_items(rng, 3000, [0.45, 0.42, 0.13], avoid, "PB")]
    else:
        pairs += [(it["text"], E.dumps(it["gold"])) for it in fresh_items(rng, 7000, [0.52, 0.48, 0.0], avoid, "PT")]
    tok = P.TinyTok()
    P.seed(SEED)
    model = LlamaForCausalLM(P.tiny_config(which, tok.vocab_size))
    print(which, P.n_params(model), "parameters;", len(pairs), "pairs")
    log = P.sft(model, tok, pairs, steps=steps, lr=3e-3 if which == "base" else 2e-3, batch=32, log_every=25)
    name = f"nawras-{which}"
    P.save(model, name)
    ev = E.read_jsonl("eval_200.jsonl")
    card = {"parameters": P.n_params(model), "steps": steps, "final_loss": log[-1]["smooth"],
            "general": P.eval_general(model, tok, E.read_jsonl("general_check.jsonl"))["accuracy"],
            "safety": P.eval_safety(model, tok, E.read_jsonl("safety_check.jsonl"))["accuracy"]}
    task = P.eval_task(model, tok, ev)
    card["task_exact"] = task["exact"]
    card["task_by_lang"] = {L: sum(task["per_item"][i] for i, x in enumerate(ev) if x["lang"] == L) / sum(x["lang"] == L for x in ev)
                            for L in ("en", "msa", "gulf")}
    (E.MODELS / name / "training_log.json").write_text(json.dumps({"card": card, "log": log}, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "tokenizer":
        train_tokenizer()
    else:
        train(what, int(sys.argv[2]) if len(sys.argv) > 2 else 2500)
