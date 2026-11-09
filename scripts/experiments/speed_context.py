"""Two-speed PPO evaluation: pre-action context, raw traces and seed-level estimates.

PYTHONPATH=src:. python scripts/experiments/speed_context.py --workers 4
Use --rules-only for the controls before trained checkpoints are available.
No held-out feed is used to tune a threshold or choose a checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scrolling_agent import ScrollingEnv
from scrolling_agent.env import LIST
from scrolling_agent.evaluation import run_episode
from scrolling_agent.policies import GreedyKnown, PPOPolicy
from scripts.pipeline import CONDITIONS, condition_config

CONDITIONS_SPEED = ("speed2", "speed2-kappa0.9")
EVAL_CONDITIONS = (*CONDITIONS_SPEED, "speed2-kappa0.9-2m")


class LastUnderstood:
    """Track only revealed A, before acting; ties within one dt use largest item id.

    The environment exposes crossings only at dt resolution. Unknown initial
    context is not treated as bad; the adaptive rule defaults to slow until known.
    """
    def __init__(self):
        self.seen = None
        self.item = None
        self.A = None
        self.step = None
        self.ties = 0

    def update(self, env):
        if self.seen is None or env.step_count == 0:
            self.seen = np.zeros(env.n_items, dtype=bool)
            self.item = self.A = self.step = None
            self.ties = 0
        new = np.flatnonzero(env.understood & ~self.seen)
        if new.size:
            self.item = int(new[-1])
            self.A = float(env.revealed_profile()[0][self.item])
            self.step = env.step_count
            self.ties = int(new.size)
        self.seen = env.understood.copy()


class SlowAfterGood:
    """GreedyKnown(rho), using slow after A >= rho, fast after A < rho.

    Both scrolling directions use that speed; click/leave decisions are unchanged.
    Like the original greedy baseline, decisions are made each dt (not PPO's k=5).
    """
    def __init__(self, rho=0.6):
        self.rho = rho
        self.context = LastUnderstood()
        self.greedy = GreedyKnown(rho)

    def __call__(self, env):
        self.context.update(env)
        self.greedy.speed = 0 if self.context.A is None or self.context.A >= self.rho else 1
        return self.greedy(env)


def local_good_share(env):
    """Analysis only: physically intersecting viewport items plus next 3 items."""
    first = max(int(np.floor(env.scroll)), 0) * env.columns
    end = min(int(np.ceil(env.scroll + env.screen_h)) * env.columns, env.n_items)
    return float(env.feed.z[first:min(end + 3, env.n_items)].mean())


class SpeedRecorder:
    def __init__(self, policy, rho=0.6):
        self.policy, self.rho = policy, rho
        self.context = LastUnderstood()
        self.rows = []

    def __call__(self, env):
        self.context.update(env)
        requested = int(self.policy(env))
        action = env.resolve_action(requested)
        # Exclude blocked down presses at the bottom; record before env.step.
        if (env.mode == LIST and action in env.down_actions
                and env.action_masks()[action] and env.scroll < env.max_scroll - 1e-9):
            speed = env.cfg.screen.speeds[env.down_actions.index(action)]
            c = self.context
            self.rows.append({
                "step": env.step_count, "scroll": float(env.scroll), "speed": speed,
                "slow": int(np.isclose(speed, 0.5)),
                "last_item": c.item, "last_A": c.A,
                "good": None if c.A is None else int(c.A >= self.rho),
                "context_age_s": None if c.step is None else (env.step_count - c.step) * env.cfg.time.dt,
                "simultaneous_crossings": c.ties,
                "local_good_share": local_good_share(env),
            })
        return requested


def speed_stats(rows):
    out = {"n_down": len(rows), "n_unknown": sum(r["good"] is None for r in rows)}
    for label, good in (("good", 1), ("bad", 0)):
        part = [r for r in rows if r["good"] == good]
        out[f"n_{label}"] = len(part)
        out[f"n_slow_{label}"] = sum(r["slow"] for r in part)
        out[f"p_slow_{label}"] = np.mean([r["slow"] for r in part]) if part else float("nan")
    out["slowing_index"] = out["p_slow_good"] - out["p_slow_bad"]
    out["fast_fraction"] = np.mean([1 - r["slow"] for r in rows]) if rows else float("nan")
    out["mean_speed"] = np.mean([r["speed"] for r in rows]) if rows else float("nan")
    return out


def mean_se(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return (float(v.mean()) if v.size else float("nan"),
            float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def play(job):
    condition, kind, train_seed, seeds, out_dir = job
    cfg = condition_config(condition)
    model_meta = None
    if kind.startswith("ppo"):
        import torch
        torch.set_num_threads(1)
        run = Path("runs") / condition / f"s{train_seed}"
        stored = json.loads((run / "config.json").read_text())
        # Fail rather than silently evaluate a stale/different training configuration.
        if stored["config"] != json.loads(json.dumps(asdict(cfg))):
            raise ValueError(f"configuration mismatch: {run}")
        if set(seeds) & set(range(stored["train"]["eval_seed"],
                                  stored["train"]["eval_seed"] + stored["train"]["n_eval_episodes"])):
            raise ValueError("test feeds overlap checkpoint-selection feeds")
        policy = PPOPolicy.load(run, deterministic=(kind == "ppo-det"))
        model_meta = {"run": str(run), "best_model_sha256": sha256(run / "best_model.zip"),
                      "vecnormalize_sha256": sha256(run / "best_vecnormalize.pkl")}
    else:
        policy = SlowAfterGood() if kind == "greedy-adaptive" else GreedyKnown(0.6, speed=int(kind == "greedy-fast"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{condition}_{kind}_s{train_seed}"
    episodes, all_rows = [], []
    with gzip.open(out / f"{name}_steps.csv.gz", "wt", newline="") as fh:
        writer = None
        for seed in seeds:
            action_seed = 1_000_000 + max(train_seed, 0) * 100_000 + seed
            if kind.startswith("ppo"):
                # Per-episode RNG is independent of job order / worker count.
                torch.manual_seed(action_seed)
            rec = SpeedRecorder(policy)
            env = ScrollingEnv(cfg)
            metrics, _ = run_episode(env, rec, seed=seed, reference=True)
            ep = {"condition": condition, "policy": kind, "train_seed": train_seed,
                  "feed_seed": seed, "action_seed": action_seed if kind.startswith("ppo") else "",
                  **metrics, **speed_stats(rec.rows), "feed_good_share": float(env.feed.z.mean())}
            episodes.append(ep)
            for row in rec.rows:
                raw = {"condition": condition, "policy": kind, "train_seed": train_seed, "feed_seed": seed, **row}
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(raw))
                    writer.writeheader()
                writer.writerow(raw)
            all_rows.extend(rec.rows)
            env.close()
    # Primary slowing index pools dt steps within each training seed, then averages seeds.
    summary = {"condition": condition, "policy": kind, "train_seed": train_seed,
               "episodes": len(episodes), **speed_stats(all_rows)}
    for label, subset in (
        ("recent1s", [r for r in all_rows if r["context_age_s"] is not None and r["context_age_s"] <= 1.0 + 1e-9]),
        ("single_crossing", [r for r in all_rows if r["simultaneous_crossings"] == 1]),
    ):
        sensitivity = speed_stats(subset)
        for metric in ("slowing_index", "n_good", "n_bad"):
            summary[f"{metric}_{label}"] = sensitivity[metric]
    for metric in ("pct_of_ref", "return", "n_understood", "max_item_seen", "time_down", "invalid_actions"):
        summary[metric], summary[f"{metric}_episode_se"] = mean_se([r[metric] for r in episodes])
    regions = []
    for b in range(4):
        part = [r for r in all_rows if min(int(r["local_good_share"] * 4), 3) == b]
        regions.append({"condition": condition, "policy": kind, "train_seed": train_seed,
                        "bin_lo": b / 4, "bin_hi": (b + 1) / 4,
                        "n_steps": len(part), "mean_speed": mean_se([r["speed"] for r in part])[0]})
    if kind.startswith("ppo") and policy.vecnormalize is not None:
        policy.vecnormalize.close()
    write_csv(out / f"{name}_episodes.csv", episodes)
    return episodes, summary, regions, model_meta


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(summaries, episodes):
    lines = ["# Speed-context evaluation", "",
             "PPO: mean ± SE across training seeds (n=3); controls: episode SE for score, descriptive index.",
             "Index pools down-moving dt steps within each seed. Missing conditional denominators are NaN.", "",
             "| condition | policy | % reference | slowing index | fast fraction | understood | max item |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for condition in dict.fromkeys(r["condition"] for r in summaries):
        for kind in dict.fromkeys(r["policy"] for r in summaries if r["condition"] == condition):
            group = [r for r in summaries if r["condition"] == condition and r["policy"] == kind]
            cells = []
            for metric in ("pct_of_ref", "slowing_index", "fast_fraction", "n_understood", "max_item_seen"):
                mean, se = mean_se([r[metric] for r in group])
                if len(group) == 1 and f"{metric}_episode_se" in group[0]:
                    se = group[0][f"{metric}_episode_se"]
                cells.append(f"{mean:.4f} ± {se:.4f}" if np.isfinite(se) else f"{mean:.4f}")
            lines.append(f"| {condition} | {kind} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired training-seed criterion (stochastic PPO)", "",
              "| seed | κ=0 | κ=0.9 | difference |", "|---:|---:|---:|---:|"]
    diffs = []
    for s in (0, 1, 2):
        pair = {r["condition"]: r["slowing_index"] for r in summaries
                if r["policy"] == "ppo-sto" and r["train_seed"] == s}
        if all(c in pair for c in CONDITIONS_SPEED):
            d = pair[CONDITIONS_SPEED[1]] - pair[CONDITIONS_SPEED[0]]
            diffs.append(d)
            lines.append(f"| {s} | {pair[CONDITIONS_SPEED[0]]:.6f} | {pair[CONDITIONS_SPEED[1]]:.6f} | {d:.6f} |")
    criterion = ("not evaluable (need 3 finite paired indices)" if len(diffs) != 3 or not np.isfinite(diffs).all()
                 else str(all(d > 0 for d in diffs)))
    lines += ["", f"All three seeds κ=0.9 > κ=0: {criterion}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", choices=EVAL_CONDITIONS, default=list(CONDITIONS_SPEED))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/speed-context"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    feeds = list(range(10_000, 10_000 + args.episodes))
    jobs = []
    for condition in args.conditions:
        for kind in ("greedy-slow", "greedy-fast", "greedy-adaptive"):
            jobs.append((condition, kind, -1, feeds, str(args.out)))
        if not args.rules_only:
            for s in args.seeds:
                for kind in ("ppo-sto", "ppo-det"):
                    if not (Path("runs") / condition / f"s{s}" / "final_model.zip").exists():
                        raise FileNotFoundError(f"unfinished training: {condition}/s{s}")
                    jobs.append((condition, kind, s, feeds, str(args.out)))
    episodes, summaries, regions, models = [], [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for ep, summary, region, model in pool.map(play, jobs):
            episodes.extend(ep)
            summaries.append(summary)
            regions.extend(region)
            if model:
                models.append(model)
            print(f"finished {summary['condition']} {summary['policy']} s{summary['train_seed']}", flush=True)
    for name, rows in (("episodes", episodes), ("seed_summary", summaries), ("regions", regions)):
        write_csv(args.out / f"{name}.csv", rows)
    import importlib.metadata
    meta = {"conditions": {c: CONDITIONS[c] for c in args.conditions}, "feed_seeds": feeds,
            "train_seeds": args.seeds, "rules_only": args.rules_only, "models": models,
            "platform": platform.platform(), "python": platform.python_version(),
            "packages": {p: importlib.metadata.version(p) for p in ("numpy", "torch", "stable-baselines3", "sb3-contrib")},
            "rho": 0.6, "context_tie": "largest item id within dt", "unknown_context": "excluded from index",
            "raw_steps": "pre-action moving-down dt steps; boundary blocked presses excluded"}
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    text = report(summaries, episodes)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
