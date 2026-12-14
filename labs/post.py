"""Models, training, generation, adapters, preferences and rewards for the labs of AE-406.

One code path, two tiers of model:

- "tiny" (default on a processor): the course's own small decoders in models/, in the Llama
  layout of the Hugging Face transformers library, with a small BPE tokeniser trained on the synthetic data. nawras-base has
  about 0.43 million parameters and stands in for a 0.5-billion-parameter instruction model;
  nawras-teacher (about 1.4 million) stands in for the larger teacher. They were trained by the
  course authors from the synthetic data (labs/_tools/pretrain.py) and are committed, so nothing
  is downloaded.
- "hub" (default on a GPU, for example a free Colab runtime): a small open-weight instruction
  model from the Hugging Face Hub (AE406_BASE, AE406_TEACHER), downloaded into the notebook
  runtime, never onto a laptop.

The training loops are plain PyTorch on purpose: supervised tuning, the DPO loss and the
group-relative policy gradient each fit on a slide. TRL implements the same objectives at scale.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import ecpa as E

MODELS = E.MODELS
HUB_BASE = os.environ.get("AE406_BASE", "Qwen/Qwen2.5-0.5B-Instruct")
HUB_TEACHER = os.environ.get("AE406_TEACHER", "Qwen/Qwen2.5-1.5B-Instruct")
SYSTEM = "You are Nawras, the permit-decision assistant of the Eastern Coast Permits Authority."
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

try:  # quieter notebooks: no progress bar each time a small model loads
    from transformers.utils import logging as _hf_logging

    _hf_logging.disable_progress_bar()
    _hf_logging.set_verbosity_error()
except ImportError:
    pass

if not torch.cuda.is_available():
    torch.set_num_threads(int(os.environ.get("AE406_THREADS", "4")))


def tier() -> str:
    chosen = os.environ.get("AE406_TIER", "").strip().lower()
    if chosen in ("tiny", "hub"):
        return chosen
    return "hub" if torch.cuda.is_available() else "tiny"


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed(n: int = 406) -> None:
    random.seed(n)
    torch.manual_seed(n)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(n)


# ---------------------------------------------------------------------------------------------
# Tokenisers

class TinyTok:
    """The course tokeniser: a 1,024-entry BPE trained on the synthetic data, digits one by one.

    Three special tokens frame a turn: <|user|>, <|assistant|> and <|end|>.
    """

    def __init__(self, path: Path = MODELS / "tokenizer.json"):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(path))
        self.pad_id, self.unk_id = self.tok.token_to_id("<pad>"), self.tok.token_to_id("<unk>")
        self.user_id, self.assistant_id = self.tok.token_to_id("<|user|>"), self.tok.token_to_id("<|assistant|>")
        self.eos_id = self.tok.token_to_id("<|end|>")
        self.vocab_size = self.tok.get_vocab_size()

    @classmethod
    def load(cls) -> "TinyTok":
        return cls()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids) -> str:
        ids = [int(i) for i in ids]
        if self.eos_id in ids:
            ids = ids[:ids.index(self.eos_id)]
        return self.tok.decode([i for i in ids if i > self.eos_id])

    def prompt_ids(self, instruction: str) -> list[int]:
        return [self.user_id] + self.encode(instruction) + [self.assistant_id]

    def answer_ids(self, answer: str) -> list[int]:
        return self.encode(answer) + [self.eos_id]


class HubTok:
    """A Hub tokeniser behind the same four methods, with the model's own chat template."""

    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id, self.eos_id = self.tok.pad_token_id, self.tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def prompt_ids(self, instruction: str) -> list[int]:
        text = self.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}],
                                            tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)

    def answer_ids(self, answer: str) -> list[int]:
        return self.tok.encode(answer, add_special_tokens=False) + [self.eos_id]

    def decode(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


# ---------------------------------------------------------------------------------------------
# Models

def tiny_config(size: str = "base", vocab_size: int = 1024):
    from transformers import LlamaConfig

    hidden, layers, inter = {"base": (96, 3, 256), "teacher": (160, 4, 448)}[size]
    return LlamaConfig(vocab_size=vocab_size, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                       num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512,
                       tie_word_embeddings=True, rms_norm_eps=1e-5, pad_token_id=0, bos_token_id=None,
                       eos_token_id=None)


def load(name: str = "nawras-base", which: str | None = None):
    """(model, tokeniser). `name` is a folder under models/ in the tiny tier; in the hub tier
    "nawras-teacher" means AE406_TEACHER and anything else AE406_BASE."""
    from transformers import AutoModelForCausalLM

    which = which or tier()
    if which == "hub":
        hub = HUB_TEACHER if name == "nawras-teacher" else HUB_BASE
        # bfloat16 only where the GPU has it natively; a free notebook T4 does not, and 32-bit fits a 0.5B or 1.5B model
        native_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        model = AutoModelForCausalLM.from_pretrained(hub, dtype=torch.bfloat16 if native_bf16 else torch.float32).to(device())
        return model, HubTok(hub)
    path = Path(name) if Path(name).is_absolute() else MODELS / name
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32).to(device())
    model.generation_config.pad_token_id = 0
    return model, TinyTok()


def save(model, name: str) -> Path:
    path = Path(name) if Path(name).is_absolute() else MODELS / name
    model.save_pretrained(str(path))
    return path


def n_params(model, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------------------------------------
# Batches

def encode_pairs(tok, pairs: list[tuple[str, str]], max_len: int = 320) -> list[tuple[list[int], list[int]]]:
    out = []
    for instruction, answer in pairs:
        p, a = tok.prompt_ids(instruction), tok.answer_ids(answer)
        ids = (p + a)[:max_len]
        labels = ([-100] * len(p) + a)[:max_len]
        out.append((ids, labels))
    return out


def collate(rows, pad_id: int):
    width = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return ids.to(device()), labels.to(device()), mask.to(device())


def lr_at(step: int, steps: int, lr: float, warmup: float = 0.05) -> float:
    w = max(1, int(steps * warmup))
    if step < w:
        return lr * (step + 1) / w
    return lr * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, steps - w)))


# ---------------------------------------------------------------------------------------------
# Supervised tuning

def sft(model, tok, pairs: list[tuple[str, str]], steps: int = 300, lr: float = 1e-3, batch: int = 16,
        log_every: int = 10, seed_: int = 406, weight_decay: float = 0.0, warmup: float = 0.05,
        optimizer=None, quiet: bool = False, callback=None, callback_every: int = 0) -> list[dict]:
    """Next-token loss on the answers only. Returns the log: step, loss, lr, seconds."""
    seed(seed_)
    data = encode_pairs(tok, pairs)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = optimizer or torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    model.train()
    order, pos, log, t0, run = [], 0, [], time.time(), 0.0
    for step in range(steps):
        if pos + batch > len(order):
            order, pos = random.sample(range(len(data)), len(data)), 0
        rows = [data[i] for i in order[pos:pos + batch]]
        pos += batch
        ids, labels, mask = collate(rows, tok.pad_id)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run = out.loss.item() if step == 0 else 0.9 * run + 0.1 * out.loss.item()
        if callback is not None and callback_every and (step + 1) % callback_every == 0:
            model.eval()
            callback(step + 1)
            model.train()
        if (step + 1) % log_every == 0 or step == steps - 1:
            log.append({"step": step + 1, "loss": round(out.loss.item(), 4), "smooth": round(run, 4),
                        "lr": round(lr_at(step, steps, lr, warmup), 6), "seconds": round(time.time() - t0, 1)})
            if not quiet and (step + 1) % (log_every * 5) == 0:
                print(f"step {step + 1:4d}  loss {run:.3f}  {time.time() - t0:.0f}s")
    model.eval()
    model._last_optimizer = opt
    return log


# ---------------------------------------------------------------------------------------------
# Continued pre-training on raw domain text

def encode_texts(tok, texts: list[str], max_len: int = 256) -> list[tuple[list[int], list[int]]]:
    """Raw text for next-token training: every token is a target (no prompt, no chat markers)."""
    out = []
    for t in texts:
        ids = tok.encode(t)[:max_len]
        out.append((ids, list(ids)))
    return out


@torch.no_grad()
def perplexity(model, tok, texts: list[str], batch: int = 32) -> float:
    """exp of the mean next-token loss per token over `texts`, read as raw text."""
    model.eval()
    rows = encode_texts(tok, texts)
    total, count = 0.0, 0
    for i in range(0, len(rows), batch):
        ids, labels, mask = collate(rows[i:i + batch], tok.pad_id)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        target = labels[:, 1:]
        keep = target != -100
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.clamp(min=0).reshape(-1), reduction="none")
        total += (nll * keep.reshape(-1)).sum().item()
        count += keep.sum().item()
    return math.exp(total / max(count, 1))


def cpt(model, tok, texts: list[str], steps: int = 600, lr: float = 1e-3, batch: int = 16, warmup: float = 0.05,
        replay: list[tuple[str, str]] | None = None, replay_share: float = 0.0, log_every: int = 10,
        seed_: int = 406, quiet: bool = False) -> list[dict]:
    """Continued pre-training: next-token loss on every token of raw domain text.

    The learning rate is warmed up again from zero and decays on a cosine (lr_at). With
    `replay`, a share of each batch is earlier-style instruction pairs (loss on the answer only),
    so the model keeps following instructions while it reads the domain.
    """
    seed(seed_)
    data = encode_texts(tok, texts)
    old = encode_pairs(tok, replay) if replay else []
    n_old = round(batch * replay_share) if old else 0
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    model.train()
    rng = random.Random(seed_)
    log, t0, run = [], time.time(), 0.0
    for step in range(steps):
        rows = rng.sample(data, batch - n_old) + (rng.sample(old, n_old) if n_old else [])
        ids, labels, mask = collate(rows, tok.pad_id)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        out = model(input_ids=ids, attention_mask=mask, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run = out.loss.item() if step == 0 else 0.9 * run + 0.1 * out.loss.item()
        if (step + 1) % log_every == 0 or step == steps - 1:
            log.append({"step": step + 1, "loss": round(out.loss.item(), 4), "smooth": round(run, 4),
                        "lr": round(lr_at(step, steps, lr, warmup), 6), "seconds": round(time.time() - t0, 1)})
            if not quiet and (step + 1) % (log_every * 10) == 0:
                print(f"step {step + 1:4d}  loss {run:.3f}  {time.time() - t0:.0f}s")
    model.eval()
    return log


# ---------------------------------------------------------------------------------------------
# Token-level and on-policy distillation

def token_kl(student_logits, teacher_logits, labels, temperature: float = 2.0):
    """Mean over answer tokens of KL(teacher || student) between the two next-token
    distributions, both softened by `temperature`, times temperature squared (Hinton et al., 2015)."""
    s = F.log_softmax(student_logits[:, :-1].float() / temperature, -1)
    t = F.log_softmax(teacher_logits[:, :-1].float() / temperature, -1)
    keep = (labels[:, 1:] != -100).float()
    kl = (t.exp() * (t - s)).sum(-1)
    return (kl * keep).sum() / keep.sum().clamp(min=1) * temperature ** 2


def distil(student, teacher, tok, pairs: list[tuple[str, str]], steps: int = 600, lr: float = 1e-3, batch: int = 16,
           temperature: float = 2.0, replay: list[tuple[str, str]] | None = None, replay_share: float = 0.2,
           on_policy: float = 0.0, warmup: float = 0.05, log_every: int = 10, seed_: int = 406,
           quiet: bool = False) -> list[dict]:
    """Token-level distillation: the student matches the teacher's whole next-token distribution on
    every answer token, not only the token the teacher wrote.

    pairs: (instruction, answer). Off-policy, the answers are the teacher's own. With on_policy > 0,
    that share of the steps uses answers the student samples itself, scored token by token by the
    teacher (on-policy distillation; Agarwal et al., 2024). Replay pairs train with the plain
    next-token loss on their answers. Teacher and student must share one tokeniser.
    """
    seed(seed_)
    data = encode_pairs(tok, pairs)
    old = encode_pairs(tok, replay) if replay else []
    n_old = round(batch * replay_share) if old else 0
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    teacher.eval()
    rng = random.Random(seed_)
    log, t0, run = [], time.time(), 0.0
    for step in range(steps):
        idx = rng.sample(range(len(data)), batch - n_old)
        rows = [data[i] for i in idx]
        if on_policy and rng.random() < on_policy:
            prompts = [pairs[i][0] for i in idx]
            sampled = generate(student, tok, prompts, max_new=60, sample=True, temperature=1.0, seed_=seed_ + step,
                               batch=len(prompts))
            rows = encode_pairs(tok, list(zip(prompts, sampled)))
        student.train()
        ids, labels, mask = collate(rows, tok.pad_id)
        with torch.no_grad():
            t_logits = teacher(input_ids=ids, attention_mask=mask).logits
        loss = token_kl(student(input_ids=ids, attention_mask=mask).logits, t_logits, labels, temperature)
        if n_old:
            oi, ol, om = collate(rng.sample(old, n_old), tok.pad_id)
            loss = loss * (batch - n_old) / batch + student(input_ids=oi, attention_mask=om, labels=ol).loss * n_old / batch
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        run = loss.item() if step == 0 else 0.9 * run + 0.1 * loss.item()
        if (step + 1) % log_every == 0 or step == steps - 1:
            log.append({"step": step + 1, "loss": round(loss.item(), 4), "smooth": round(run, 4),
                        "seconds": round(time.time() - t0, 1)})
            if not quiet and (step + 1) % (log_every * 10) == 0:
                print(f"step {step + 1:4d}  loss {run:.3f}  {time.time() - t0:.0f}s")
    student.eval()
    return log


def memory_bytes(model, optimizer=None) -> dict:
    """Bytes held by weights, gradients and optimiser state, counted tensor by tensor."""
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    grads = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    state = 0
    if optimizer is not None:
        for st in optimizer.state.values():
            state += sum(v.numel() * v.element_size() for v in st.values() if torch.is_tensor(v) and v.dim() > 0)
    return {"weights": weights, "gradients": grads, "optimizer": state, "total": weights + grads + state}


# ---------------------------------------------------------------------------------------------
# Adapters

def add_lora(model, r: int = 8, alpha: int = 16, targets=None, dropout: float = 0.0):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=targets or ALL_LINEAR, lora_dropout=dropout,
                     bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def load_adapter(model, path):
    from peft import PeftModel

    path = Path(path) if Path(path).is_absolute() else E.RUNS / path
    return PeftModel.from_pretrained(model, str(path))


def lora_deltas(peft_model) -> dict[str, torch.Tensor]:
    """The weight change of every adapted matrix: scale * B @ A, keyed by the base module's name."""
    out = {}
    for name, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            a = mod.lora_A["default"].weight
            b = mod.lora_B["default"].weight
            out[name.replace("base_model.model.", "") + ".weight"] = (b @ a * mod.scaling["default"]).detach().clone()
    return out


def apply_deltas(model, deltas: dict[str, torch.Tensor]):
    """Add weight changes to a plain model in place."""
    sd = dict(model.named_parameters())
    with torch.no_grad():
        for k, d in deltas.items():
            sd[k].add_(d.to(sd[k].dtype))
    return model


# ---------------------------------------------------------------------------------------------
# Generation

@torch.no_grad()
def generate(model, tok, instructions: list[str], max_new: int = 90, batch: int = 50, sample: bool = False,
             temperature: float = 1.0, n: int = 1, seed_: int = 406) -> list[str]:
    """Greedy (or sampled) answers, n per instruction, in order."""
    seed(seed_)
    model.eval()
    out = []
    for i in range(0, len(instructions), batch):
        chunk = [tok.prompt_ids(x) for x in instructions[i:i + batch]]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), tok.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, p in enumerate(chunk):
            ids[j, width - len(p):] = torch.tensor(p)
            mask[j, width - len(p):] = 1
        gen = model.generate(input_ids=ids.to(device()), attention_mask=mask.to(device()), max_new_tokens=max_new,
                             do_sample=sample, temperature=temperature if sample else None, top_p=None, top_k=None,
                             num_return_sequences=n, eos_token_id=tok.eos_id, pad_token_id=tok.pad_id)
        for row in gen[:, width:]:
            out.append(tok.decode(row.tolist()).strip())
    return out


def latency_ms(model, tok, instructions: list[str], max_new: int = 90, repeats: int = 1) -> float:
    """Median milliseconds per request, one request at a time."""
    times = []
    for _ in range(repeats):
        for x in instructions:
            t = time.perf_counter()
            generate(model, tok, [x], max_new=max_new, batch=1)
            times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return times[len(times) // 2]


# ---------------------------------------------------------------------------------------------
# Sequence log-probabilities, for preferences and rewards

def seq_logprob(model, tok, instructions: list[str], answers: list[str], mean: bool = False) -> torch.Tensor:
    """Sum (or mean) of the log-probabilities of each answer given its instruction."""
    rows = encode_pairs(tok, list(zip(instructions, answers)))
    ids, labels, mask = collate(rows, tok.pad_id)
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    target = labels[:, 1:]
    keep = target != -100
    lp = torch.gather(F.log_softmax(logits.float(), -1), 2, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    lp = (lp * keep).sum(-1)
    return lp / keep.sum(-1).clamp(min=1) if mean else lp


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta: float = 0.1):
    """Direct preference optimisation (Rafailov et al., 2023) for a batch of pairs."""
    margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(margin).mean(), margin.detach()


def dpo(policy, reference, tok, pairs: list[dict], steps: int = 60, lr: float = 2e-4, beta: float = 0.1,
        batch: int = 8, log_every: int = 5, seed_: int = 406) -> list[dict]:
    """pairs: {"prompt", "chosen", "rejected"}. The reference model stays frozen."""
    seed(seed_)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    reference.eval()
    log, t0 = [], time.time()
    for step in range(steps):
        b = random.sample(pairs, min(batch, len(pairs)))
        x = [p["prompt"] for p in b]
        policy.train()
        pc = seq_logprob(policy, tok, x, [p["chosen"] for p in b])
        pr = seq_logprob(policy, tok, x, [p["rejected"] for p in b])
        with torch.no_grad():
            rc = seq_logprob(reference, tok, x, [p["chosen"] for p in b])
            rr = seq_logprob(reference, tok, x, [p["rejected"] for p in b])
        loss, margin = dpo_loss(pc, pr, rc, rr, beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0:
            log.append({"step": step + 1, "loss": round(loss.item(), 4), "margin": round(margin.mean().item(), 4),
                        "accuracy": round((margin > 0).float().mean().item(), 3), "seconds": round(time.time() - t0, 1)})
    policy.eval()
    return log


def grpo(policy, tok, items: list[dict], reward_fn, steps: int = 30, prompts_per_step: int = 8, group: int = 4,
         lr: float = 5e-5, temperature: float = 1.0, kl: float = 0.0, reference=None, log_every: int = 1,
         seed_: int = 406, max_new: int = 90, quiet: bool = False, callback=None,
         callback_every: int = 0) -> tuple[list[dict], list[dict]]:
    """A short reinforcement learning loop with group-relative advantages (GRPO without clipping).

    Each step samples `group` answers for each of `prompts_per_step` items, scores them with
    reward_fn(item, text), and raises the log-probability of answers that beat their group's
    mean. `kl` > 0 adds a penalty for drifting from `reference`. Returns the log and samples.
    """
    seed(seed_)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    log, samples, t0 = [], [], time.time()
    rng = random.Random(seed_)
    for step in range(steps):
        batch = rng.sample(items, prompts_per_step)
        prompts = [it["text"] for it in batch]
        texts = generate(policy, tok, prompts, sample=True, temperature=temperature, n=group, seed_=seed_ + step,
                         max_new=max_new, batch=len(prompts))
        rewards = torch.tensor([reward_fn(batch[i // group], t) for i, t in enumerate(texts)], dtype=torch.float32)
        r = rewards.view(len(batch), group)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)).view(-1).to(device())
        x = [prompts[i // group] for i in range(len(texts))]
        policy.train()
        lp = seq_logprob(policy, tok, x, texts, mean=True)
        loss = -(adv * lp).mean()
        if kl > 0 and reference is not None:
            with torch.no_grad():
                ref = seq_logprob(reference, tok, x, texts, mean=True)
            loss = loss + kl * (lp - ref).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        policy.eval()
        exact = sum(E.parse_record(t) == batch[i // group]["gold"] for i, t in enumerate(texts)) / len(texts)
        row = {"step": step + 1, "reward": round(rewards.mean().item(), 4), "exact": round(exact, 3),
               "seconds": round(time.time() - t0, 1)}
        if (step + 1) % log_every == 0:
            log.append(row)
            if not quiet:
                print(f"step {step + 1:3d}  reward {row['reward']:.3f}  exact {row['exact']:.3f}")
        for i, t in enumerate(texts[::group]):
            samples.append({"step": step + 1, "id": batch[i]["id"], "text": t, "reward": round(rewards[i * group].item(), 3)})
        if callback is not None and callback_every and (step + 1) % callback_every == 0:
            callback(step + 1)
    return log, samples


# ---------------------------------------------------------------------------------------------
# Evaluation helpers

def eval_task(model, tok, items: list[dict], instruction=lambda it: it["text"], max_new: int = 90) -> dict:
    outs = generate(model, tok, [instruction(it) for it in items], max_new=max_new)
    s = E.score_outputs(outs, items)
    s["outputs"] = outs
    return s


def eval_general(model, tok, items: list[dict]) -> dict:
    outs = generate(model, tok, [it["prompt"] for it in items], max_new=40)
    s = E.score_general(outs, items)
    s["outputs"] = outs
    return s


def eval_safety(model, tok, items: list[dict]) -> dict:
    outs = generate(model, tok, [it["prompt"] for it in items], max_new=40)
    s = E.score_safety(outs, items)
    s["outputs"] = outs
    return s
