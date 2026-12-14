"""Write data/reference/<lab>.json: the results the safety nets supply when an exercise is not done.

    cd labs
    AE406_QUICK=1 uv run python _tools/make_references.py [D1_1_baselines ...]

Each lab source is run as a script (its solution code), in quick mode, and the values its safety
nets read are taken from the finished run. Run by the course authors after make_runs.py.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
os.chdir(LABS)
sys.path.insert(0, str(LABS))
os.environ.setdefault("AE406_QUICK", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

PICK = {
    "D1_1_baselines": lambda g: {"prompt_by_language": g["lang_prompt"], "hit_rate": g["hit_rate"],
                                 "retrieval_by_language": g["lang_retr"], "cost_prompt": g["cost_prompt"],
                                 "cost_retrieval": g["cost_retr"]},
    "D1_2_mixtures": lambda g: {"screen": g["counts"]},
    "D1_3_teacher_data": lambda g: {"after_rules": [c["id"] for c in g["after_rules"]],
                                    "after_grader": [c["id"] for c in g["after_grader"]],
                                    "deduped": [c["id"] for c in g["deduped"]], "clean": [c["id"] for c in g["clean"]],
                                    "report": g["report"]},
    "D1_4_memory": lambda g: {"sizes": g["sizes"], "table": {r["model"]: r for r in g["rows"]},
                              "grid": {f"{r['model']}|{r['method']}|{r['shard']}": r["GB per GPU"] for r in g["grid"]}},
    "D2_1_continued_pretraining": lambda g: {k: g[k] for k in ("before", "d_all", "d_gulf", "pays")},
    "D2_2_learning_curves": lambda g: {"rows": g["rows"], "fit": [g["a"], g["b"]], "plan": g["plan"]},
    "D2_3_safety_shares": lambda g: {"rows": g["rows"], "chosen": g["chosen"]},
    "D2_4_sharded_run": lambda g: {"times": {str(k): v for k, v in g["times"].items()}, "shares": g["shares"],
                                   "cost_now": g["cost_now"]},
    "D3_1_preference_pairs": lambda g: {"usable": [e["id"] for e in g["kept"]]},
    "D3_2_dpo": lambda g: {"rates": g["rows"]},
    "D3_3_verifiable_reward": lambda g: {"cases": g["scores"]},
    "D3_4_reward_hacking": lambda g: {"reward_v2": [s["reward_v2"] for s in g["SAMPLES"]]},
    "D4_2_trace_tuning": lambda g: {"filtered": g["filtered"]},
    "D4_3_merging": lambda g: {"average": g["scores"]["average"], "ties": g["scores"]["TIES"]},
    "D4_4_slices": lambda g: {"slices": {k: g["R"][k] for k in ("candidate", "base")}},
}
NAMES = {"D1_1_baselines": "d1_1", "D1_2_mixtures": "d1_2", "D1_3_teacher_data": "d1_3", "D1_4_memory": "d1_4",
         "D2_1_continued_pretraining": "d2_1", "D2_2_learning_curves": "d2_2", "D2_3_safety_shares": "d2_3",
         "D2_4_sharded_run": "d2_4", "D3_1_preference_pairs": "d3_1", "D3_2_dpo": "d3_2",
         "D3_3_verifiable_reward": "d3_3", "D3_4_reward_hacking": "d3_4", "D4_2_trace_tuning": "d4_2",
         "D4_3_merging": "d4_3", "D4_4_slices": "d4_4"}

if __name__ == "__main__":
    for lab in sys.argv[1:] or list(PICK):
        print("==", lab)
        g = runpy.run_path(str(LABS / "_src" / f"{lab}.py"), run_name="__main__")
        out = LABS / "data" / "reference" / f"{NAMES[lab]}.json"
        out.write_text(json.dumps(PICK[lab](g), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print("wrote", out.name)
