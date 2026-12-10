"""The prompting and retrieval baselines: a hosted open-weight model, or its scripted stand-in.

With AE406_API_KEY set (a free OpenRouter key works), `ask` sends the prompt to AE406_MODEL
through an OpenAI-compatible endpoint (AE406_API_BASE). Without a key, or when the call fails,
it replays the stand-in's answer for the same item and mode from data/standin/: answers written
by the course's data generator, which makes the mistakes a model without the authority's
regulations makes. Every result says which of the two produced it.
"""

from __future__ import annotations

import os

import ecpa as E

API_BASE = os.environ.get("AE406_API_BASE", "https://openrouter.ai/api/v1")
MODEL = os.environ.get("AE406_MODEL", "google/gemma-4-31b-it:free")
INSTRUCTION = ("You are Nawras, the permit-decision assistant of the Eastern Coast Permits Authority. Read the "
               "application and reply with one JSON object and nothing else, with the keys type (kiosk, event, "
               "mooring, works, camping), zone (E1 to E8), days (7, 14, 30 or 90), fee (SAR, an integer) and decision "
               "(approve, refer, reject or return).")

_cache: dict[str, dict] = {}
LAST_SOURCE = {"live": 0, "standin": 0}


def live() -> bool:
    return bool(os.environ.get("AE406_API_KEY", "").strip())


def prompt_for(text: str, passages: list[dict] | None = None) -> str:
    context = ""
    if passages:
        context = "Regulations that may apply:\n" + "\n".join(p["text"] for p in passages) + "\n\n"
    return f"{INSTRUCTION}\n\n{context}Application: {text}"


def _standin(item_id: str, mode: str) -> str:
    if mode not in _cache:
        _cache[mode] = {r["id"]: r["output"] for r in E.read_jsonl(f"standin/baseline_{mode}.jsonl")}
    return _cache[mode][item_id]


def ask(item: dict, mode: str, prompt: str) -> str:
    """The baseline's answer for one evaluation item; mode is "prompt" or "retrieval"."""
    if live():
        try:
            from openai import OpenAI

            client = OpenAI(base_url=API_BASE, api_key=os.environ["AE406_API_KEY"])
            reply = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=120,
                                                   messages=[{"role": "user", "content": prompt}])
            LAST_SOURCE["live"] += 1
            return reply.choices[0].message.content or ""
        except Exception as exc:  # a busy free model, a wrong key: fall back, and say so
            if LAST_SOURCE["standin"] == 0:
                print("hosted model unavailable, using the stand-in:", type(exc).__name__)
    LAST_SOURCE["standin"] += 1
    return _standin(item["id"], mode)
