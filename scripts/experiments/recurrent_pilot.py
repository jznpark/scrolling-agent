"""E2 feasibility pilot: masked LSTM PPO (scrolling_agent.recurrent) vs the MLP MaskablePPO.

Trains with the condition's settings from scripts/pipeline.py (same budget, learning rate, model
selection on lists 30000+), plays the 100 test lists (10000+) like `pipeline.py evaluate`, and compares
with the MLP runs of the same condition (runs/<mlp>/eval.csv).

    python scripts/experiments/recurrent_pilot.py train reorder-k0.9 --seeds 0 1 2
    python scripts/experiments/recurrent_pilot.py evaluate reorder-k0.9 --mlp reorder-k0.9

Runs go to runs/e2-lstm-<condition>/s<seed>/.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
EVAL_SEED = 10_000


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_dir(cond: str) -> Path:
    return RUNS / f"e2-lstm-{cond}"


# --- train ------------------------------------------------------------------------------------


def train_one(cond: str, seed: int, lstm: int, timesteps: int | None) -> None:
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    from scrolling_agent import ScrollingEnv, TrainConfig
    from scrolling_agent.cli import apply_overrides, train_overrides
    from scrolling_agent.config import Config
    from scrolling_agent.recurrent import MaskedLstmPolicy, MaskInObs

    pipeline, tp = _load("pipeline"), _load("train_ppo")
    spec = pipeline.CONDITIONS[cond]
    cfg = apply_overrides(Config(), list(spec["set"]))
    train = train_overrides(TrainConfig(), list(spec["train"]))
    if timesteps:
        train = replace(train, total_timesteps=timesteps)
    out = run_dir(cond) / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"seed": seed, "config": asdict(cfg), "train": asdict(train), "lstm_hidden_size": lstm}, indent=2))

    def wrap(env, k):
        return MaskInObs(tp.wrap_env(env, k, ()))

    venv = make_vec_env(ScrollingEnv, n_envs=train.n_envs, seed=seed * 1000, env_kwargs={"config": cfg},
                        vec_env_cls=SubprocVecEnv, wrapper_class=wrap, wrapper_kwargs={"k": train.decision_steps})
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=train.gamma, norm_obs_keys=["obs"])
    eval_seeds = list(range(train.eval_seed, train.eval_seed + train.n_eval_episodes))
    eval_env = DummyVecEnv([lambda: Monitor(wrap(tp.CycleSeeds(ScrollingEnv(cfg), eval_seeds), train.decision_steps))])
    eval_env = VecNormalize(eval_env, training=False, norm_reward=False, norm_obs_keys=["obs"])

    class SaveVecNormalize(BaseCallback):
        def _on_step(self) -> bool:
            self.model.get_vec_normalize_env().save(str(out / "best_vecnormalize.pkl"))
            return True

    eval_cb = EvalCallback(eval_env, n_eval_episodes=train.n_eval_episodes,
                           eval_freq=max(train.eval_freq // train.n_envs, 1), best_model_save_path=str(out),
                           log_path=str(out), deterministic=True, callback_on_new_best=SaveVecNormalize())
    model = RecurrentPPO(
        MaskedLstmPolicy, venv, n_steps=train.n_steps, batch_size=train.batch_size, n_epochs=train.n_epochs,
        learning_rate=tp.learning_rate(train), gamma=train.gamma, gae_lambda=train.gae_lambda,
        ent_coef=train.ent_coef, target_kl=train.target_kl,
        policy_kwargs={"lstm_hidden_size": lstm, "net_arch": list(train.net_arch)},
        tensorboard_log=str(out / "tb"), seed=seed, device="cpu", verbose=1,
    )
    t0 = time.time()
    model.learn(total_timesteps=train.total_timesteps, callback=eval_cb, tb_log_name="ppo")
    model.save(out / "final_model.zip")
    venv.save(str(out / "final_vecnormalize.pkl"))
    venv.close()
    print(f"Saved to {out} after {(time.time() - t0) / 60:.1f} min")


def train(cond: str, seeds: list[int], lstm: int, timesteps: int | None) -> None:
    env = {**os.environ, **{k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    procs = []
    for seed in seeds:
        cmd = [sys.executable, __file__, "train-one", cond, "--seed", str(seed), "--lstm", str(lstm)]
        if timesteps:
            cmd += ["--timesteps", str(timesteps)]
        log = run_dir(cond) / f"s{seed}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = log.open("w", encoding="utf-8")
        procs.append((seed, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT), fh))
        print(f"started {cond} s{seed}")
    failed = []
    for seed, proc, fh in procs:
        proc.wait()
        fh.close()
        print(f"finished {cond} s{seed} (exit {proc.returncode})")
        failed += [seed] if proc.returncode else []
    if failed:
        raise SystemExit(f"training failed: seeds {failed}")


# --- evaluate ---------------------------------------------------------------------------------


def _episodes(job: tuple) -> list[dict]:
    cond, folder, deterministic, seeds = job
    from scrolling_agent import ScrollingEnv
    from scrolling_agent.evaluation import run_episode
    from scrolling_agent.recurrent import RecurrentPPOPolicy

    pipeline = _load("pipeline")
    policy = RecurrentPPOPolicy.load(folder, "best", deterministic=deterministic)
    env = ScrollingEnv(pipeline.condition_config(cond))
    return [{"seed": s, **run_episode(env, policy, seed=s, reference=True)[0]} for s in seeds]


def _mean_sd(values: list[float]) -> str:
    return f"{np.mean(values):.1f} ± {np.std(values):.1f}"


def evaluate(cond: str, mlp: str, episodes: int, workers: int) -> None:
    seeds = list(range(EVAL_SEED, EVAL_SEED + episodes))
    folders = sorted(p for p in run_dir(cond).glob("s*") if (p / "best_model.zip").exists())
    jobs, keys = [], []
    for folder in folders:
        for kind, det in (("lstm-det", True), ("lstm-sto", False)):
            for chunk in np.array_split(seeds, max(workers // (2 * len(folders)), 1)):
                jobs.append((cond, str(folder), det, [int(s) for s in chunk]))
                keys.append((kind, folder.name[1:]))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for (kind, train_seed), result in zip(keys, pool.map(_episodes, jobs)):
            rows += [{"policy": kind, "train_seed": train_seed, **r} for r in result]
    out = run_dir(cond) / "eval.csv"
    fields = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # comparison with the MLP PPO of the same condition (same test lists)
    table: dict[str, list[dict]] = {}
    for r in rows:
        table.setdefault(r["policy"], []).append(r)
    mlp_csv = RUNS / mlp / "eval.csv"
    if mlp_csv.exists():
        with mlp_csv.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["policy"] in ("ppo-det", "ppo-sto") and int(r["seed"]) in set(seeds):
                    table.setdefault(f"mlp-{r['policy'][4:]}", []).append(r)
    cols = ["pct_of_ref", "n_understood", "n_clicks", "revisit_clicks", "time_stay", "time_watch"]
    lines = [f"# E2 LSTM pilot: {cond} (MLP: {mlp}), {episodes} test lists\n",
             "| policy | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for kind in sorted(table):
        rs = table[kind]
        per_seed = {}
        for r in rs:
            per_seed.setdefault(r["train_seed"], []).append(float(r["pct_of_ref"]))
        cells = [_mean_sd([float(r[c]) for r in rs]) for c in cols]
        seed_means = ", ".join(f"{np.mean(v):.1f}" for _, v in sorted(per_seed.items()))
        lines.append(f"| {kind} | {len(rs)} | " + " | ".join(cells) + f" |  seeds: {seed_means}")
    text = "\n".join(lines) + "\n"
    (run_dir(cond) / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("condition")
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--lstm", type=int, default=128, help="LSTM hidden size")
    t.add_argument("--timesteps", type=int, default=None)
    o = sub.add_parser("train-one")
    o.add_argument("condition")
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--lstm", type=int, default=128)
    o.add_argument("--timesteps", type=int, default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("condition")
    e.add_argument("--mlp", default=None, help="MLP condition to compare with (default: the same name)")
    e.add_argument("--episodes", type=int, default=100)
    e.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.cmd == "train":
        train(args.condition, args.seeds, args.lstm, args.timesteps)
    elif args.cmd == "train-one":
        train_one(args.condition, args.seed, args.lstm, args.timesteps)
    else:
        evaluate(args.condition, args.mlp or args.condition, args.episodes, args.workers)


if __name__ == "__main__":
    main()
