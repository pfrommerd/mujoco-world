"""Tally real-world task annotations and score the task list against them.

    uv run --package mujoco-world python content/indoor/tools/provenance.py

Sources (downloaded once into build/indoor/provenance/):

* DROID (teleoperated robot demonstrations): every natural-language task annotation
  in the dataset's ``meta/tasks.jsonl``;
* BEHAVIOR (survey-derived household activities): the activity definition names in
  the BDDL repository.

For each annotation the tool extracts the leading verb and the object/fixture nouns
it mentions (from the benchmark's own vocabulary), tallies verb-noun pairs, and gives
each benchmark task a support score: the number of DROID annotations that use one of
the task's verbs together with one of its nouns, plus matching BEHAVIOR activities.
Tasks with no support are reported as replacement candidates (the per-room counts stay
fixed). Results go to build/indoor/provenance.json.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import ROOT, catalog  # noqa: E402

DROID = "https://huggingface.co/datasets/cadene/droid_1.0.1/resolve/main/meta/tasks.jsonl"
BEHAVIOR = "https://api.github.com/repositories/385717556/contents/bddl/activity_definitions"
CACHE = ROOT / "build/indoor/provenance"

# Verbs grouped by the manipulation they describe.
VERBS = {
    "place": ["put", "place", "move", "set", "transfer", "drop", "insert", "load", "store", "stack", "hang", "return", "bring", "carry", "fetch", "unload", "unpack", "pack", "file", "throw", "sort", "arrange", "restock", "clear", "organize", "organise", "serve"],
    "open": ["open", "pull", "unlock", "raise", "lift"],
    "close": ["close", "shut", "push", "lower", "lock"],
    "turn": ["turn", "switch", "press", "flip", "rotate", "set"],
    "wipe": ["wipe", "clean", "scrub", "sweep", "dust", "rinse", "wash"],
    "pour": ["pour", "fill", "empty", "ladle", "scoop"],
    "pick": ["pick", "grab", "take", "remove", "get"],
}
STOP = {"the", "a", "an", "of", "to", "in", "on", "into", "onto", "from", "and", "with", "it", "its", "them", "up", "down", "back", "out", "off", "over", "at", "by", "next"}


def fetch(url: str, path: Path) -> bytes:
    if path.exists():
        return path.read_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "mujoco-world-provenance"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    path.write_bytes(data)
    return data


def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP]


def singular(w: str) -> str:
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def vocabulary(tasks: list[dict]) -> dict[str, set[str]]:
    """Nouns per task, from its object categories, fixture kinds and name."""
    out = {}
    for t in tasks:
        nouns = set()
        for role in t["roles"].values():
            for c in role.get("cats", []) + role.get("kinds", []) + role.get("tags", []):
                if c.startswith("tag:"):
                    c = c[4:]
                nouns.update(singular(w) for w in re.split(r"[_\s]+", c) if w and w not in STOP)
        nouns.update(singular(w) for w in t["name"].split("_")[1:] if w not in STOP)
        out[t["id"]] = nouns
    return out


def verbs_of(task: dict) -> set[str]:
    first = task["name"].split("_")[0]
    groups = {g for g, vs in VERBS.items() if first in vs} or {"place"}
    return {v for g in groups for v in VERBS[g]}


def main() -> None:
    droid = [json.loads(line)["task"] for line in fetch(DROID, CACHE / "droid_tasks.jsonl").decode().splitlines() if line.strip()]
    droid = [t for t in droid if t]
    behavior = [x["name"] for x in json.loads(fetch(BEHAVIOR, CACHE / "behavior_activities.json"))]
    tasks = catalog()["tasks"]
    vocab = vocabulary(tasks)
    all_nouns = set().union(*vocab.values())
    verb_count, noun_count, pairs = Counter(), Counter(), Counter()
    by_pair = defaultdict(int)
    for text in droid:
        ws = words(text)
        if not ws:
            continue
        verb = ws[0]
        nouns = {singular(w) for w in ws[1:]} & all_nouns
        verb_count[verb] += 1
        noun_count.update(nouns)
        for n in nouns:
            pairs[(verb, n)] += 1
            by_pair[(verb, n)] += 1
    support = {}
    for t in tasks:
        vs, ns = verbs_of(t), vocab[t["id"]]
        d = sum(by_pair.get((v, n), 0) for v in vs for n in ns)
        b = [a for a in behavior if ns & {singular(w) for w in a.split("_")}]
        support[t["id"]] = {"droid": d, "behavior": len(b), "behavior_examples": b[:3]}
    unsupported = [k for k, s in support.items() if s["droid"] == 0 and s["behavior"] == 0]
    report = {
        "droid_annotations": len(droid), "behavior_activities": len(behavior),
        "top_verbs": verb_count.most_common(30), "top_nouns": noun_count.most_common(60),
        "top_pairs": [[v, n, c] for (v, n), c in pairs.most_common(60)],
        "support": support, "unsupported": unsupported,
    }
    out = ROOT / "build/indoor/provenance.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"DROID annotations: {len(droid)}; BEHAVIOR activities: {len(behavior)}")
    print("top verbs:", ", ".join(f"{v}={c}" for v, c in verb_count.most_common(15)))
    print("top nouns:", ", ".join(f"{n}={c}" for n, c in noun_count.most_common(25)))
    supported = len(tasks) - len(unsupported)
    print(f"tasks with real-world support: {supported}/{len(tasks)}")
    weakest = sorted(support.items(), key=lambda kv: kv[1]["droid"] + 50 * kv[1]["behavior"])[:15]
    print("weakest support:", ", ".join(f"{k}({v['droid']},{v['behavior']})" for k, v in weakest))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
