"""Validate generated worlds and build the benchmark manifest.

    uv run --package mujoco-world python content/indoor/tools/benchmark.py catalog
    uv run --package mujoco-world python content/indoor/tools/benchmark.py validate \\
        --tasks all --robots panda,mobile_panda --seeds 0:20 --out build/indoor/results.jsonl
    uv run --package mujoco-world python content/indoor/tools/benchmark.py manifest \\
        --results build/indoor/results.jsonl --out build/indoor/benchmark.json
    uv run --package mujoco-world python content/indoor/tools/benchmark.py report \\
        --results build/indoor/results.jsonl

Every (task, robot, seed) world is checked before it enters the manifest:

1. compile: the scene can host the task (roles bind) and the robot fits the task
   (arms, base);
2. static: after the reset settle, free objects stay put when the robot holds still
   (no interpenetration or unsupported objects), and nothing is flung;
3. init/goal sanity: success is false at reset; for goals whose predicates have targets,
   teleporting to the goal state makes success true and it stays true after settling;
4. reach: every goal region, operated handle and task object is inside the robot's
   envelope from its station (fixed arms; the generator itself refuses a home where it
   is not, reported as `unreachable` rather than as an invalid world);
5. determinism (sampled): compiling twice yields identical MJCF.

Solvability is established by the goal-teleport and reach checks, not by running a
policy; the suite is evaluation-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ENTRY = "@indoor/indoor"


def _plugins() -> None:
    import mujoco

    path = os.environ.get("MUJOCO_WORLD_PLUGIN_LIBRARY") or str(ROOT / "build/plugins/libmujoco_world_plugins.so")
    if Path(path).exists():
        mujoco.mj_loadPluginLibrary(path)
    else:
        raise SystemExit(f"Controller plugin library not found at {path}; build crates/mujoco-core/plugins "
                         "or set MUJOCO_WORLD_PLUGIN_LIBRARY")


def catalog() -> dict:
    import mujoco
    from mujoco_world import AssetRepository

    model = AssetRepository.discover(ROOT).load("@indoor/catalog").compile().model
    return json.loads(_text(model, "indoor.catalog"))


def _text(model, name: str) -> str:
    import mujoco

    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, name)
    adr, size = int(model.text_adr[i]), int(model.text_size[i])
    return bytes(model.text_data[adr:adr + size - 1]).decode()


_bundle = None


def _world(task: str, robot: str, seed: int, extra: dict):
    global _bundle
    from mujoco_world import AssetRepository

    if _bundle is None:
        _bundle = AssetRepository.discover(ROOT).load(ENTRY)
    return _bundle.compile(seed=seed, parameters={"task": task, "robot": robot, **extra})


def check(job: tuple) -> dict:
    """Run every check on one (task, robot, seed) world."""
    task_id, robot, seed, extra, determinism = job
    import mujoco
    import numpy as np

    _plugins()
    result = {"task": task_id, "robot": robot, "seed": seed, "params": extra, "ok": False}
    t0 = time.time()
    try:
        world = _world(task_id, robot, seed, extra)
        model = world.model
        task = world.task
    except BaseException as error:  # noqa: BLE001 - every failure (including Rust panics) is a result
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        message = (str(error).splitlines() or [type(error).__name__])[-1][-400:]
        # Pairs that cannot work (two-arm task on one arm, room-scale task on a fixed base)
        # and homes where a fixed arm cannot reach the task are reported, not invalid worlds.
        result.update(stage="compile", error=message, incompatible="is incompatible with" in message,
                      unreachable="is out of reach for" in message)
        return result
    result["compile_s"] = round(time.time() - t0, 2)
    meta = task.metadata
    scene = json.loads(_text(model, "indoor.scene"))
    result["meta"] = {k: meta.get(k) for k in ("tier", "reach", "family", "reachable", "reach_excess", "reach_limit", "bind_attempt", "bind_failures", "teleportable", "archetype", "style", "rooms", "objects", "fixtures")}
    result["scene"] = {
        "archetype": scene["archetype"], "style": scene["style"]["style"], "rooms": [r["type"] for r in scene["rooms"]],
        "fixtures": Counter(f["kind"] for f in scene["fixtures"]),
        "objects": Counter(o["category"] for o in scene["objects"]),
        "sources": Counter(o["source"] for o in scene["objects"]),
        "variants": sorted({f"{f['kind']}:{f['params'].get('variant', '')}" for f in scene["fixtures"] if f["params"].get("variant")}),
    }
    result["instruction"] = task.instructions[0] if task.instructions else ""
    checks = {}
    try:
        data = task.reset(seed=0)
        info = task.evaluate(data)[4]
        checks["reset_valid"] = bool(info["reset_valid"])
        checks["not_done_at_reset"] = not info["success"]
        # Static: hold still and watch free objects.
        free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        adr = [model.jnt_qposadr[j] for j in free]
        start = np.array([data.qpos[a:a + 3] for a in adr]) if adr else np.zeros((0, 3))
        action = data.ctrl[task._action_indices].copy()
        for _ in range(300):
            task.step(data, action)
        end = np.array([data.qpos[a:a + 3] for a in adr]) if adr else np.zeros((0, 3))
        moved = np.linalg.norm(end - start, axis=1) if len(adr) else np.zeros(0)
        names = [model.joint(j).name for j in free]
        drift = sorted(((float(d), n) for d, n in zip(moved, names) if d > 0.05), reverse=True)
        # Task objects and furniture must stay put; clutter may settle (fruit rolls).
        checks["static"] = not any(not n.startswith("clutter") for _, n in drift)
        result["drift"] = [[n, round(d, 3)] for d, n in drift[:5]]
        checks["stable"] = bool(np.all(np.isfinite(data.qpos))) and float(np.max(np.abs(data.qvel))) < 50 if model.nv else True
        # Goal teleport.
        if meta.get("teleportable"):
            goal = task.reset(seed=0)
            goal.qpos[:] = task.target_qpos(goal.qpos)
            goal.qvel[:] = 0
            mujoco.mj_forward(model, goal)
            action = goal.ctrl[task._action_indices].copy()
            info = None
            for _ in range(300):
                info = task.step(goal, action)[4]
            checks["goal_reachable"] = bool(info["success"])
            result["subgoals"] = info.get("subgoals")
        checks["reachable"] = bool(meta.get("reachable", True))
        if determinism:
            again = _world(task_id, robot, seed, extra)
            checks["deterministic"] = hashlib.sha256(again.xml.encode()).digest() == hashlib.sha256(world.xml.encode()).digest()
    except BaseException as error:  # noqa: BLE001
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        result.update(stage="run", error=f"{type(error).__name__}: {error}"[-400:])
        result["checks"] = checks
        return result
    result["checks"] = checks
    result["ok"] = all(checks.values())
    result["stage"] = "ok" if result["ok"] else "check"
    result["seconds"] = round(time.time() - t0, 2)
    return result


def _seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if ":" in part:
            a, b = part.split(":")
            out.extend(range(int(a), int(b)))
        else:
            out.append(int(part))
    return out


def validate(args) -> None:
    cat = catalog()
    ids = [t["id"] for t in cat["tasks"]] if args.tasks == "all" else [
        t["id"] for t in cat["tasks"] if any(t["id"] == k or t["id"].startswith(k) or t["family"].startswith(k) for k in args.tasks.split(","))]
    robots = args.robots.split(",")
    extra = json.loads(args.params)
    jobs = [(i, r, s, extra, s % args.determinism_every == 0) for i in ids for r in robots for s in _seeds(args.seeds)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and args.resume:
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["robot"], r["seed"]))
    jobs = [j for j in jobs if (j[0], j[1], j[2]) not in done]
    print(f"validating {len(jobs)} worlds ({len(ids)} tasks x {len(robots)} robots) with {args.workers} workers", file=sys.stderr)
    counts = Counter()
    # Workers are recycled by running batches in fresh pools: memory held by MuJoCo models
    # and the bundle's file cache grows with the number of distinct worlds a process has
    # built. (ProcessPoolExecutor's max_tasks_per_child can deadlock.)
    batch = max(1, args.workers * args.recycle)
    n = 0
    with out.open("a") as stream:
        for start in range(0, len(jobs), batch):
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for result in pool.map(check, jobs[start:start + batch], chunksize=1):
                    stream.write(json.dumps(result, default=dict) + "\n")
                    stream.flush()
                    counts[result["stage"]] += 1
                    n += 1
                    if n % 25 == 0:
                        print(f"  {n}/{len(jobs)} {dict(counts)}", file=sys.stderr)
    print(dict(counts))
    if args.min_valid is not None:
        results = _results(args.out)
        relevant = [r for r in results if not r.get("incompatible") and not r.get("unreachable")]
        valid = sum(r["ok"] for r in relevant) / max(1, len(relevant))
        print(f"valid fraction {valid:.2f} (minimum {args.min_valid})")
        if valid < args.min_valid:
            raise SystemExit(1)


def _results(paths: str) -> list[dict]:
    """Results from one or more comma-separated JSONL files."""
    out = []
    for path in paths.split(","):
        out += [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return out


def manifest(args) -> None:
    """Valid worlds, compatibility, and splits."""
    results = _results(args.results)
    cat = catalog()
    tasks = {t["id"]: t for t in cat["tasks"]}
    entries = [r for r in results if r["ok"]]
    # Held-out axes: a fixed subset of styles and archetypes is test-only.
    held_styles = set(args.test_styles.split(","))
    held_archetypes = set(args.test_archetypes.split(","))
    test_seed = args.test_seed

    def split(r):
        if r["seed"] >= test_seed:
            return "test"
        if r["scene"]["style"] in held_styles:
            return "test_unseen_style"
        if r["scene"]["archetype"] in held_archetypes:
            return "test_unseen_layout"
        return "train"

    worlds = [{"task": r["task"], "robot": r["robot"], "seed": r["seed"], "params": r.get("params", {}),
               "split": split(r), "tier": r["meta"]["tier"], "family": r["meta"]["family"],
               "archetype": r["scene"]["archetype"], "style": r["scene"]["style"],
               "instruction": r["instruction"]} for r in entries]
    by = defaultdict(lambda: {"tried": 0, "valid": 0, "incompatible": 0, "unreachable": 0})
    for r in results:
        key = f"{r['task']}|{r['robot']}"
        by[key]["tried"] += 1
        by[key]["valid"] += int(r["ok"])
        by[key]["incompatible"] += int(bool(r.get("incompatible")))
        by[key]["unreachable"] += int(bool(r.get("unreachable")))
    compat = {}
    for key, v in by.items():
        task, robot = key.split("|")
        # "incompatible", or the fraction of homes where the pair gets a (valid) world.
        compat.setdefault(task, {})[robot] = "incompatible" if v["incompatible"] == v["tried"] else round(v["valid"] / v["tried"], 3)
    data = {
        "version": 1, "entry": ENTRY, "tasks": len(tasks), "worlds": len(worlds),
        "splits": Counter(w["split"] for w in worlds),
        "task_info": {k: {f: t[f] for f in ("name", "family", "tier", "reach", "arms", "tags", "provenance", "instructions")} for k, t in tasks.items()},
        "compatibility": compat, "entries": worlds,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(data, indent=1, default=dict))
    print(f"wrote {args.out}: {len(worlds)} valid worlds over {len({w['task'] for w in worlds})} tasks; splits {dict(data['splits'])}")


def report(args) -> None:
    """Failure reasons per task and scene diversity."""
    results = _results(args.results)
    stage = Counter(r["stage"] for r in results)
    print("stages:", dict(stage))
    failed = Counter()
    per_task = defaultdict(lambda: Counter())
    for r in results:
        per_task[r["task"]]["n"] += 1
        per_task[r["task"]]["ok"] += int(r["ok"])
        for k, v in (r.get("checks") or {}).items():
            if not v:
                failed[k] += 1
                per_task[r["task"]][k] += 1
        if r.get("unreachable"):
            failed["out_of_reach_refused"] += 1
            per_task[r["task"]]["refused"] += 1
        elif r["stage"] in ("compile", "run") and not r.get("incompatible"):
            failed[r["stage"]] += 1
            per_task[r["task"]][r["stage"]] += 1
    print("failed checks:", dict(failed))
    worst = sorted(per_task.items(), key=lambda kv: kv[1]["ok"] / max(1, kv[1]["n"]))
    print("lowest validity tasks:")
    for task, c in worst[: args.top]:
        print(f"  {task}: {c['ok']}/{c['n']} " + " ".join(f"{k}={v}" for k, v in c.items() if k not in ("n", "ok")))
    ok = [r for r in results if r.get("scene")]
    print("diversity over", len(ok), "worlds:")
    for key in ("archetype", "style"):
        print(f"  {key}:", dict(Counter(r["scene"][key] for r in ok).most_common()))
    rooms = Counter(len(r["scene"]["rooms"]) for r in ok)
    print("  rooms per world:", dict(sorted(rooms.items())))
    fixtures, objects, sources, variants = Counter(), Counter(), Counter(), Counter()
    for r in ok:
        fixtures.update(r["scene"]["fixtures"].keys())
        objects.update(r["scene"]["objects"].keys())
        sources.update(r["scene"]["sources"])
        variants.update(r["scene"]["variants"])
    print(f"  fixture kinds seen: {len(fixtures)}; object categories seen: {len(objects)}")
    print("  object sources:", dict(sources))
    print("  fixture variants:", dict(variants.most_common(12)))
    unique = len({hashlib.sha256(json.dumps(r["scene"], sort_keys=True, default=dict).encode()).hexdigest() for r in ok})
    print(f"  distinct scene summaries: {unique}/{len(ok)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("catalog", help="print the task catalog")
    v = sub.add_parser("validate", help="validate (task, robot, seed) worlds")
    v.add_argument("--tasks", default="all", help="all, or comma-separated ids, id prefixes or families")
    v.add_argument("--robots", default="panda")
    v.add_argument("--seeds", default="0:5", help="e.g. 0:20 or 0,3,7")
    v.add_argument("--params", default="{}", help="extra world parameters as JSON")
    v.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)), help="about 2 GB each")
    v.add_argument("--recycle", type=int, default=20, help="jobs per worker process before it is replaced")
    v.add_argument("--determinism-every", type=int, default=10)
    v.add_argument("--out", default=str(ROOT / "build/indoor/results.jsonl"))
    v.add_argument("--resume", action="store_true", help="skip worlds already in --out")
    v.add_argument("--min-valid", type=float, default=None, help="exit non-zero below this valid fraction")
    m = sub.add_parser("manifest", help="write benchmark.json from validation results")
    m.add_argument("--results", default=str(ROOT / "build/indoor/results.jsonl"))
    m.add_argument("--out", default=str(ROOT / "build/indoor/benchmark.json"))
    m.add_argument("--test-seed", type=int, default=1_000_000, help="seeds at or above this are test")
    m.add_argument("--test-styles", default="bold,coastal")
    m.add_argument("--test-archetypes", default="loft")
    r = sub.add_parser("report", help="failure and diversity report")
    r.add_argument("--results", default=str(ROOT / "build/indoor/results.jsonl"))
    r.add_argument("--top", type=int, default=25)
    args = parser.parse_args()
    if args.command == "catalog":
        cat = catalog()
        for t in cat["tasks"]:
            print(f"{t['id']} {t['name']:40s} {t['family']:26s} {t['tier']:9s} {t['reach']:7s} arms={t['arms']} {','.join(t['tags'])}")
        print(f"{len(cat['tasks'])} tasks; robots: {', '.join(cat['robots'])}")
    elif args.command == "validate":
        validate(args)
    elif args.command == "manifest":
        manifest(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
