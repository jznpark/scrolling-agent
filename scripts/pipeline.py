"""Condition pipeline (P0-4): condition name -> PPO training (seeds in parallel) -> evaluation -> table.

Run (PowerShell, venv active):
    python scripts\\pipeline.py list
    python scripts\\pipeline.py train base topk --seeds 0 1 2 --timesteps 5000000
    python scripts\\pipeline.py evaluate base topk --episodes 100
    python scripts\\pipeline.py table base topk

A condition is a set of model overrides (`--set` syntax) plus training overrides
(`--train` syntax), defined in CONDITIONS below. Runs go to runs/<condition>/s<seed>/.

Evaluation plays the same unseen lists (seeds 10000, ...) with
    ppo-det / ppo-sto   every trained seed's best model, deterministic / sampled actions
    greedy-fixed        GreedyKnown with rho tuned once on the base condition
    greedy-rechosen     GreedyKnown with rho tuned on this condition (seeds 20000, ...)
and writes runs/<condition>/eval.csv (one row per policy x training seed x episode).
`table` prints mean +- sd per policy and writes runs/<condition>/summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
EVAL_SEED = 10_000
TUNE_SEED = 20_000
RHO_GRID = [round(r, 1) for r in np.arange(0.1, 1.51, 0.1)]

# shared by the A tests of 2026-11: best setting so far; best model chosen on lists that are not test lists
_TOPK = ["obs.memory=topk"]
_TWO = ["screen.speeds=(0.5,1.5)"]
_K5 = ["decision_steps=5", "lr_schedule='linear'", "eval_seed=30000"]
_1M = [*_K5, "total_timesteps=1000000"]
_2M = [*_K5, "total_timesteps=2000000"]
_5M30 = [*_K5, "total_timesteps=5000000", "n_eval_episodes=30", "eval_freq=100000"]  # B6

# name -> model overrides ("section.field=value") and training overrides ("field=value")
CONDITIONS: dict[str, dict[str, list[str]]] = {
    "base": {"set": [], "train": []},                                   # draft model, full-memory observation
    "topk": {"set": ["obs.memory=topk"], "train": []},                  # draft model, top-10 known items
    "pilot-settings": {"set": [], "train": ["ent_coef=0.01", "n_steps=1024"]},  # 10-15 pilot hyperparameters
    "topk-k5": {"set": ["obs.memory=topk"], "train": ["decision_steps=5"]},  # decide every 0.5 s (learning side)
    "topk-k5-lr1m": {"set": ["obs.memory=topk"],                          # + learning rate 3e-4 -> 0 over 1M decisions
                     "train": ["decision_steps=5", "lr_schedule='linear'", "total_timesteps=1000000"]},
    "topk-k5-lr3m": {"set": ["obs.memory=topk"],                          # + learning rate 3e-4 -> 0 over 3M decisions
                     "train": ["decision_steps=5", "lr_schedule='linear'", "total_timesteps=3000000"]},
    "topk-k5-lr1m-ev30": {"set": ["obs.memory=topk"],                     # + best model chosen on 30 separate lists
                          "train": ["decision_steps=5", "lr_schedule='linear'", "total_timesteps=1000000",
                                    "n_eval_episodes=30", "eval_seed=30000"]},
    # A1 off-screen residual processing + PPO; control is a-base
    "resid-0.5": {"set": [*_TOPK, "ddm.tau_residual=0.5"], "train": _1M},
    "resid-2": {"set": [*_TOPK, "ddm.tau_residual=2.0"], "train": _1M},
    # A2 one speed, same code as the two-speed runs
    "a-base": {"set": _TOPK, "train": _1M},
    "a-base-k0.9": {"set": [*_TOPK, "feed.kappa=0.9"], "train": _1M},
    # two speeds (draft: "later (0.5, 1.5)"); A3 = speed2-2m, A5 analyses speed2 and speed2-k0.9
    "speed2": {"set": [*_TOPK, *_TWO], "train": _1M},
    "speed2-k0.9": {"set": [*_TOPK, *_TWO, "feed.kappa=0.9"], "train": _1M},
    "speed2-2m": {"set": [*_TOPK, *_TWO], "train": _2M},
    # A4 same item set per seed, only the order differs
    "reorder-k0": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.0"], "train": _1M},
    "reorder-k0.9": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.9"], "train": _1M},
    # B6 clustered feeds, long training, best model chosen on 30 separate lists
    "b6-k0.9-5m": {"set": [*_TOPK, *_TWO, "feed.kappa=0.9"], "train": _5M30},
    "b6-reorder-k0.9-5m": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.9"], "train": _5M30},
    # B7 recent context in the observation; controls are reorder-k0 / reorder-k0.9
    "b7-recent-k0": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.0", "obs.recent=True"], "train": _1M},
    "b7-recent-k0.9": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.9", "obs.recent=True"], "train": _1M},
    # B8 perception: v0 and the fast speed, same items clustered; control (v0 1, fast 1.5) is reorder-k0.9
    **{f"b8-v{v0:g}-f{fast:g}": {"set": [*_TOPK, f"screen.speeds=(0.5,{fast})", "feed.reorder_kappa=0.9",
                                          f"ddm.v0={v0}"], "train": _1M}
       for v0, fast in [(0.5, 1.5), (2.0, 1.5), (0.5, 1.0), (1.0, 1.0), (2.0, 1.0)]},
    # C9 promising items are harder to read (d_nu < 0), two speeds
    "c9-dnu-k0": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.0", "feed.d_nu=-0.5"], "train": _1M},
    "c9-dnu-k0.9": {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.9", "feed.d_nu=-0.5"], "train": _1M},
    # C10 value-estimation error and attention split with PPO; control is a-base
    "c10-est0.6": {"set": [*_TOPK, "estimate.sigma_est=0.6"], "train": _1M},
    "c10-attn-log": {"set": [*_TOPK, "ddm.attention='log'"], "train": _1M},
    "kappa0.9": {"set": ["obs.memory=topk", "feed.kappa=0.9"], "train": []},     # clustered feed
    "dnu-neg": {"set": ["obs.memory=topk", "feed.d_nu=-0.5"], "train": []},      # good items are harder to read
}
# B9 (2026-11-26) the clustered B/C conditions again with B6's training: 5M decisions, best model on 30 lists
B9_LONG = ["b7-recent-k0.9", "b8-v0.5-f1.5", "b8-v2-f1.5", "b8-v0.5-f1", "b8-v1-f1", "b8-v2-f1", "c9-dnu-k0.9"]
CONDITIONS.update({f"{name}-5m": {"set": list(CONDITIONS[name]["set"]), "train": _5M30} for name in B9_LONG})
# E1 (2026-12-01) the three main clustered conditions with 20M decisions: does PPO still improve after 5M?
_20M30 = [*_K5, "total_timesteps=20000000", "n_eval_episodes=30", "eval_freq=200000"]
E_LONG = {"e1-k0.9-20m": "b6-k0.9-5m", "e1-reorder-k0.9-20m": "b6-reorder-k0.9-5m", "e1-c9-dnu-k0.9-20m": "c9-dnu-k0.9"}
CONDITIONS.update({name: {"set": list(CONDITIONS[src]["set"]), "train": _20M30} for name, src in E_LONG.items()})
# D (2026-11-30) one parameter-conditional PPO over kappa (same items reordered), v0, fast speed and d_nu.
# Training draws theta per episode (Sobol, FiLM, PopArt); "dc@<condition>" plays that one model in a condition.
D_THETA = ("kappa", "v0", "fast", "d_nu")
D_TARGETS = ["reorder-k0", "reorder-k0.9", "b8-v0.5-f1.5", "b8-v2-f1.5", "b8-v0.5-f1", "b8-v1-f1", "b8-v2-f1",
             "c9-dnu-k0", "c9-dnu-k0.9"]
D_KAPPA_SWEEP = [0.3, 0.5, 0.7, 0.8]  # with reorder-k0 / reorder-k0.9: kappa 0 ... 0.9 at the draft perception
CONDITIONS["dc-train"] = {"set": [*_TOPK, *_TWO, "feed.reorder_kappa=0.0"],
                          "train": [*_K5, "total_timesteps=20000000", "n_eval_episodes=30", "eval_freq=200000",
                                    f"theta={D_THETA!r}"]}
CONDITIONS.update({f"dc@{name}": {"set": list(CONDITIONS[name]["set"]), "train": [], "model": "dc-train"}
                   for name in D_TARGETS})
CONDITIONS.update({f"dc@k{k:g}": {"set": [*_TOPK, *_TWO, f"feed.reorder_kappa={k}"], "train": [], "model": "dc-train"}
                   for k in D_KAPPA_SWEEP})


def model_dir(name: str) -> Path:
    """Folder with the s*/ PPO runs played in condition `name` (its own, or the conditional model's)."""
    return RUNS / CONDITIONS[name].get("model", name)
TABLE_COLUMNS = ["pct_of_ref", "return", "n_understood", "n_clicks", "revisit_clicks", "rewatch_clicks", "n_short_bouts",
                 "time_watch", "time_transition", "time_stay", "max_item_seen"]


def condition_config(name: str):
    from scrolling_agent.cli import apply_overrides
    from scrolling_agent.config import Config

    return apply_overrides(Config(), list(CONDITIONS[name]["set"]))


# --- train ------------------------------------------------------------------------------------


def train(names: list[str], seeds: list[int], timesteps: int | None, resume: bool = False) -> None:
    # one math thread per process: several runs x 8 env workers oversubscribe the CPU otherwise
    env = {**os.environ, **{k: os.environ.get(k, "1") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                                 "OPENBLAS_NUM_THREADS")}}
    procs = []
    for name in names:
        cond = CONDITIONS[name]
        if "model" in cond:
            print(f"skip {name}: evaluation-only condition, train {cond['model']}")
            continue
        for seed in seeds:
            run = f"{name}/s{seed}"
            cmd = [sys.executable, str(ROOT / "scripts" / "train_ppo.py"), "--name", run]
            if resume and (RUNS / run / "config.json").exists():
                if (RUNS / run / "final_model.zip").exists():
                    print(f"skip {run}: already finished")
                    continue
                cmd += ["--resume"]  # settings come from the run's config.json
            else:
                cmd += ["--seed", str(seed)]
                if timesteps:
                    cmd += ["--timesteps", str(timesteps)]
                if cond["set"]:
                    cmd += ["--set", *cond["set"]]
                if cond["train"]:
                    cmd += ["--train", *cond["train"]]
            log = RUNS / name / f"s{seed}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            fh = log.open("a" if resume else "w", encoding="utf-8")
            procs.append((run, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT), fh))
            print(f"started {run}: {' '.join(cmd[2:])}")
    failed = []
    for run, proc, fh in procs:
        proc.wait()
        fh.close()
        print(f"finished {run} (exit {proc.returncode})")
        if proc.returncode:
            failed.append(run)
    if failed:
        raise SystemExit(f"training failed: {failed}")


# --- evaluate --------------------------------------------------------------------------------


def _episodes(job: tuple) -> list[dict]:
    """Worker: play `seeds` of one condition with one policy spec."""
    name, spec, seeds = job
    from scrolling_agent import ScrollingEnv
    from scrolling_agent.evaluation import run_episode
    from scrolling_agent.policies import GreedyKnown, PPOPolicy

    cfg = condition_config(name)
    kind = spec[0]
    if kind == "greedy":
        policy = GreedyKnown(spec[1])
    else:
        policy = PPOPolicy.load(spec[1], "best", deterministic=(kind == "ppo-det"))
    env = ScrollingEnv(cfg)
    return [{"seed": s, **run_episode(env, policy, seed=s, reference=True)[0]} for s in seeds]


def tune_rho(pool: ProcessPoolExecutor, name: str, n: int) -> float:
    seeds = list(range(TUNE_SEED, TUNE_SEED + n))
    jobs = [(name, ("greedy", rho), seeds) for rho in RHO_GRID]
    scores = {rho: float(np.mean([r["return"] for r in rows])) for rho, rows in zip(RHO_GRID, pool.map(_episodes, jobs))}
    return max(scores, key=scores.get)


def evaluate(names: list[str], episodes: int, tune_episodes: int, workers: int) -> None:
    seeds = list(range(EVAL_SEED, EVAL_SEED + episodes))
    chunks = [seeds[i:i + 10] for i in range(0, len(seeds), 10)]
    with ProcessPoolExecutor(workers) as pool:
        rho_fixed = tune_rho(pool, "base", tune_episodes)
        for name in names:
            t0 = time.perf_counter()
            rho_own = rho_fixed if name == "base" else tune_rho(pool, name, tune_episodes)
            specs = [("greedy-fixed", "", ("greedy", rho_fixed)), ("greedy-rechosen", "", ("greedy", rho_own))]
            for run in sorted(model_dir(name).glob("s*/best_model.zip")):
                for kind in ("ppo-det", "ppo-sto"):
                    specs.append((kind, run.parent.name, (kind, str(run.parent))))
            jobs = [(name, spec, chunk) for _, _, spec in specs for chunk in chunks]
            results = list(pool.map(_episodes, jobs))
            rows = []
            for k, (label, train_seed, spec) in enumerate(specs):
                for part in results[k * len(chunks):(k + 1) * len(chunks)]:
                    for r in part:
                        rho = spec[1] if spec[0] == "greedy" else ""
                        rows.append({"policy": label, "train_seed": train_seed, "rho": rho, **r})
            out = RUNS / name / "eval.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                writer.writerows(rows)
            meta = {"episodes": episodes, "rho_fixed": rho_fixed, "rho_rechosen": rho_own,
                    "overrides": CONDITIONS[name]}
            (RUNS / name / "eval_meta.json").write_text(json.dumps(meta, indent=2))
            print(f"{name}: {len(rows)} episodes in {time.perf_counter() - t0:.0f}s -> {out}")


# --- table -------------------------------------------------------------------------------------


def table(names: list[str]) -> None:
    for name in names:
        path = RUNS / name / "eval.csv"
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        meta = json.loads((RUNS / name / "eval_meta.json").read_text())
        lines = [f"## {name}", "",
                 f"overrides: `{' '.join(CONDITIONS[name]['set']) or '(none)'}`"
                 f" · train: `{' '.join(CONDITIONS[name]['train']) or '(defaults)'}`"
                 f" · rho fixed {meta['rho_fixed']} / re-chosen {meta['rho_rechosen']}"
                 f" · {meta['episodes']} unseen lists", "",
                 "| policy | " + " | ".join(TABLE_COLUMNS) + " |",
                 "|---|" + "---:|" * len(TABLE_COLUMNS)]
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(r["policy"], []).append(r)
            if r["train_seed"]:
                groups.setdefault(f"{r['policy']} [{r['train_seed']}]", []).append(r)
        for label, group in groups.items():
            cells = []
            for c in TABLE_COLUMNS:
                v = np.array([float(r[c]) for r in group])
                cells.append(f"{v.mean():.1f} ± {v.std():.1f}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        text = "\n".join(lines) + "\n"
        (RUNS / name / "summary.md").write_text(text, encoding="utf-8")
        print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("train")
    p.add_argument("conditions", nargs="+", choices=list(CONDITIONS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=None, help="default: TrainConfig.total_timesteps")
    p.add_argument("--resume", action="store_true",
                   help="continue interrupted runs from their last checkpoint (finished runs are skipped)")
    p = sub.add_parser("evaluate")
    p.add_argument("conditions", nargs="+", choices=list(CONDITIONS))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--tune-episodes", type=int, default=30)
    p.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    p = sub.add_parser("table")
    p.add_argument("conditions", nargs="+", choices=list(CONDITIONS))
    args = parser.parse_args()

    if args.cmd == "list":
        for name, cond in CONDITIONS.items():
            print(f"{name:<16} set: {' '.join(cond['set']) or '-'}   train: {' '.join(cond['train']) or '-'}")
    elif args.cmd == "train":
        train(args.conditions, args.seeds, args.timesteps, args.resume)
    elif args.cmd == "evaluate":
        evaluate(args.conditions, args.episodes, args.tune_episodes, args.workers)
    else:
        table(args.conditions)


if __name__ == "__main__":
    main()
