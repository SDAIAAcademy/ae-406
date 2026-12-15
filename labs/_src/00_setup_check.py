# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "torch>=2.6", "transformers>=4.56", "tokenizers>=0.21", "peft>=0.17", "openai>=1.80"]
# ///

# %% [markdown]
# # Setup check
#
# Run this once before Day 1, on your laptop or in Colab. It imports every library the labs use, loads the case
# data and the course's small model, generates one record, and says which tier the labs will use: the course's
# small models on a processor, or a small open-weight model from the Hugging Face Hub on a GPU.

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

missing = []
for name in ("numpy", "torch", "transformers", "tokenizers", "peft", "openai", "matplotlib"):
    try:
        mod = __import__(name)
        print(f"{name:13s} {getattr(mod, '__version__', '?')}")
    except ImportError:
        missing.append(name)
print("missing:", missing or "nothing")

# %%
import permits as E
import hosted as H
import post as P

print("tier:", P.tier(), "| device:", P.device(), "| quick mode:", E.QUICK)
print("evaluation items:", len(E.read_jsonl("eval_200.jsonl")), "| hosted model:", "key set" if H.live() else "no key: stand-in")
model, tok = P.load("tiny-base", "tiny")
print("tiny-base:", P.n_params(model), "parameters")
print(P.generate(model, tok, ["Translate to Arabic: boat"], max_new=10))
E.check(not missing, "every library is installed")
