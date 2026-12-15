# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21"]
# ///

# %% [markdown]
# # Lab 1.4 · Memory budget
#
# Day 1 · Session 4 (Memory and compute accounting) · 25 min. **AI-off: no assistant in this lab.**
#
# The authority's ML platform lead offers four GPUs of 24 GB each for the first real
# run. Before anything is launched you compute what full tuning, an adapter and a 4-bit adapter need at three
# model sizes, with and without sharding over the four GPUs, check the arithmetic against an optimiser you can
# measure, and pick a set-up you can defend.
#
# **Reference state.** The configurations of three candidate models in `data/candidates.json` (copied from the
# published configuration files of one open-weight family) and the course's small model shape. Nothing from
# another lab.
#
# **Tasks**
# - [ ] 1 · Bytes per parameter: weights, gradients, optimiser state (5')
# - [ ] 2 · Check the formula against a measured optimiser (5')
# - [ ] 3 · Full, adapter and 4-bit adapter at three sizes (6')
# - [ ] 4 · Shard over four GPUs and recompute (5')
# - [ ] 5 · Pick a set-up and write why (4')
# - [ ] ✱ Stretch · Add activation memory for 2,048-token sequences, with and without checkpointing

# %%
import os, sys, subprocess
from pathlib import Path

if "google.colab" in sys.modules:
    if not Path("/content/ae-406").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/SDAIAAcademy/ae-406.git", "/content/ae-406"], check=True)
    os.chdir("/content/ae-406/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("permits.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import permits as E

CANDIDATES = E.read_json("candidates.json")
GB = 1e9
GPUS, GPU_GB, HEADROOM = 4, 24, 0.30  # 30% of each GPU kept for activations, buffers and fragmentation
for name, c in CANDIDATES["models"].items():
    print(name, {k: c[k] for k in ("hidden_size", "num_hidden_layers", "intermediate_size", "num_key_value_heads", "vocab_size")})

# %% [markdown]
# ## 1 · Count the parameters, then the bytes (5')
#
# A decoder layer holds four attention projections (queries and outputs are `h × h`; keys and values are
# `h × (kv_heads × head_dim)` because several query heads share one key-value head), biases on the query, key and
# value projections in this family, three feed-forward matrices of `h × intermediate`, and two norms. The
# embedding is tied to the output layer.
#
# ✏️ **Exercise** · Write `count_params(c)` for a configuration dictionary, and `bytes_per_param(method)` for
# `"full"`: mixed-precision AdamW keeps 16-bit weights and gradients and 32-bit master weights, first moment and
# second moment.

# %%
def count_params(c):
    # BEGIN SOLUTION
    h, L, inter, V = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"], c["vocab_size"]
    kv = c["num_key_value_heads"] * (h // c["num_attention_heads"])
    attn = h * h + h + 2 * (h * kv + kv) + h * h  # q with bias, k and v with bias, o
    mlp = 3 * h * inter
    per_layer = attn + mlp + 2 * h
    return V * h + L * per_layer + h
    # END SOLUTION


def bytes_per_param(method="full"):
    # BEGIN SOLUTION
    return {"full": 2 + 2 + 4 + 4 + 4}[method]
    # END SOLUTION


# %%
try:
    sizes = {name: count_params(c) for name, c in CANDIDATES["models"].items()}
    bpp = bytes_per_param("full")
except NotImplementedError:
    sizes, bpp = E.reference("d1_4")["sizes"], 16
for name, n in sizes.items():
    print(f"{name}: {n / 1e9:.2f} billion parameters")
E.check(bpp == 16, "16 bytes per parameter for mixed-precision AdamW (2 + 2 + 12)")
E.check(0.45e9 < sizes["candidate-0.5B"] < 0.55e9, "the 0.5B candidate has about half a billion parameters")

# %% [markdown]
# ## 2 · Check the formula against a measured optimiser (5')
#
# You cannot measure a 24 GB GPU here, but you can measure the same accounting on the course's small model in
# 32-bit precision: weights 4 bytes, gradients 4, AdamW's two moments 8. `post.memory_bytes` sums the bytes of
# every tensor the model and the optimiser hold after one step.
#
# ✏️ **Exercise** · Predict the total bytes for the small model before you run the cell, from its parameter count.

# %%
import torch
from transformers import LlamaForCausalLM

import post as P

tiny = LlamaForCausalLM(P.tiny_config("base", 1024))
opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3)
x = torch.randint(5, 1000, (4, 32))
tiny(input_ids=x, labels=x).loss.backward()
opt.step()
measured = P.memory_bytes(tiny, opt)
n_tiny = P.n_params(tiny)
# BEGIN SOLUTION
predicted = n_tiny * (4 + 4 + 8)
# END SOLUTION
print("parameters:", n_tiny, "| predicted bytes:", predicted, "| measured:", measured)
E.check(predicted == measured["total"], "the accounting matches the measured tensors exactly")

# %% [markdown]
# ## 3 · Full, adapter and 4-bit adapter at three sizes (6')
#
# An adapter freezes the base (16-bit, 2 bytes per parameter, no gradient, no optimiser state) and trains low-rank
# matrices: a rank-`r` adapter on a `d_in × d_out` matrix adds `r × (d_in + d_out)` parameters, which pay the full
# 16 bytes. A 4-bit base holds about half a byte per parameter.
#
# ✏️ **Exercise** · Write `adapter_params(c, r)` for an adapter on all seven projections of every layer, and
# `states_gb(c, method, r=16)` for `"full"`, `"adapter"` and `"4bit-adapter"`, in gigabytes, before sharding.

# %%
def adapter_params(c, r=16):
    # BEGIN SOLUTION
    h, inter = c["hidden_size"], c["intermediate_size"]
    kv = c["num_key_value_heads"] * (h // c["num_attention_heads"])
    shapes = [(h, h), (h, kv), (h, kv), (h, h), (h, inter), (h, inter), (inter, h)]
    return c["num_hidden_layers"] * sum(r * (a + b) for a, b in shapes)
    # END SOLUTION


def states_gb(c, method, r=16):
    # BEGIN SOLUTION
    n = count_params(c)
    if method == "full":
        return n * 16 / GB
    base = {"adapter": 2.0, "4bit-adapter": 0.5}[method]
    return (n * base + adapter_params(c, r) * 16) / GB
    # END SOLUTION


# %%
rows = []
for name, c in CANDIDATES["models"].items():
    try:
        row = {"model": name, "adapter params": adapter_params(c), **{m: round(states_gb(c, m), 1) for m in ("full", "adapter", "4bit-adapter")}}
    except NotImplementedError:
        row = E.reference("d1_4")["table"][name]
    rows.append(row)
E.table(rows)
E.check(rows[2]["full"] > GPU_GB, "full tuning of the largest candidate does not fit one GPU")

# %% [markdown]
# ## 4 · Shard over four GPUs (5')
#
# Fully sharded data parallelism (PyTorch FSDP, or DeepSpeed ZeRO stage 3) splits weights, gradients and
# optimiser state across the GPUs, so each holds about a quarter, and gathers each layer's weights when it runs.
# ZeRO stage 1 shards only the optimiser state; stage 2 adds the gradients.
#
# ✏️ **Exercise** · Write `per_gpu_gb(c, method, shard)` for `shard` in `"none"`, `"zero1"`, `"zero3"`, and mark
# which set-ups fit within `GPU_GB × (1 - HEADROOM)`.

# %%
def per_gpu_gb(c, method, shard):
    # BEGIN SOLUTION
    n = count_params(c)
    if method == "full":
        w, g, o = n * 2, n * 2, n * 12
        if shard == "zero1":
            o /= GPUS
        if shard == "zero3":
            w, g, o = w / GPUS, g / GPUS, o / GPUS
        return (w + g + o) / GB
    total = states_gb(c, method)
    return total / GPUS if shard == "zero3" else total
    # END SOLUTION


# %%
limit = GPU_GB * (1 - HEADROOM)
grid = []
for name, c in CANDIDATES["models"].items():
    for method in ("full", "adapter", "4bit-adapter"):
        for shard in ("none", "zero1", "zero3"):
            try:
                gb = per_gpu_gb(c, method, shard)
            except NotImplementedError:
                gb = E.reference("d1_4")["grid"][f"{name}|{method}|{shard}"]
            grid.append({"model": name, "method": method, "shard": shard, "GB per GPU": round(gb, 1), "fits": gb <= limit})
E.table([g for g in grid if g["method"] == "full"])
E.check(any(g["fits"] for g in grid if g["model"] == "candidate-3B" and g["method"] == "full"),
        "with full sharding, even the largest candidate can be fully tuned")

# %% [markdown]
# ## 5 · Pick a set-up, and write why (4')
#
# Read the licence column in `data/candidates.json` before you choose: memory is not the only constraint.
#
# ✏️ **Exercise** · Fill `choice` with a model, a method and a sharding strategy, and two sentences of reasons.

# %%
for name, c in CANDIDATES["models"].items():
    print(name, "| licence:", c["licence"])
# BEGIN SOLUTION
choice = {"model": "candidate-1.5B", "method": "full", "shard": "zero3",
          "why": "The 3B candidate fits when sharded, but its licence is a research licence that does not allow a "
                 "deployed government service. The 1.5B candidate is Apache-2.0 and needs about 6 GB per GPU for full "
                 "tuning when sharded over four GPUs, which leaves room for long sequences; an adapter is the fallback "
                 "if Lab 2.1 shows full tuning buys nothing."}
# END SOLUTION
print(choice)
E.check(CANDIDATES["models"][choice["model"]]["licence"] != "Qwen Research License", "the chosen model may be deployed")

# %% [markdown]
# ## ✱ Stretch · Activations
#
# Activations grow with batch × sequence length × hidden size × layers, and do not shrink with sharding. A rough
# figure for a decoder layer in 16-bit precision is 34 bytes per token per hidden unit without the attention
# scores (Korthikanti et al., 2022). With activation checkpointing a layer keeps only its input, about 2 bytes per
# token per hidden unit, and recomputes the rest in the backward pass.

# %%
# BEGIN SOLUTION
for name, c in CANDIDATES["models"].items():
    tokens = 4 * 2048
    full = tokens * c["hidden_size"] * c["num_hidden_layers"] * 34 / GB
    ckpt = tokens * c["hidden_size"] * c["num_hidden_layers"] * 2 / GB
    print(f"{name}: about {full:.1f} GB per GPU without checkpointing, {ckpt:.1f} GB with it, batch 4 of 2,048 tokens")
# END SOLUTION

# %% [markdown]
# ## Checkpoint
#
# 1. Why does mixed precision not halve the memory of full tuning?
# 2. ZeRO stage 1 shards only the optimiser state. Why is that already most of the saving?
# 3. A run fits on paper and still runs out of memory at step one. What did the arithmetic leave out?
#
# <details><summary>Answers</summary>
#
# 1. The 32-bit master weights and the two moments stay: 12 of the 16 bytes per parameter.
# 2. The optimiser state is 12 of 16 bytes per parameter in mixed precision.
# 3. Activations (batch × sequence × hidden × layers), temporary buffers and fragmentation: the headroom.
# </details>
#
# **Carry forward.** Lab 2.4 reads a run of the 1.5B candidate with full sharding over four GPUs.
