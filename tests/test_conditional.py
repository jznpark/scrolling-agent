"""Test D: parameter-conditional PPO (Sobol theta per episode, FiLM, PopArt)."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scrolling_agent import ScrollingEnv, TrainConfig
from scrolling_agent.cli import apply_overrides, train_overrides
from scrolling_agent.conditional import FiLMMLP, PopArtHead
from scrolling_agent.config import Config
from scrolling_agent.theta import THETA_SPACE, ConditionalEnv, apply_theta, sobol_points, theta_features

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("kappa", "v0", "fast", "d_nu")


def load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


pipeline = load_script(ROOT / "scripts" / "pipeline.py")


def base_cfg() -> Config:
    return apply_overrides(Config(), ["obs.memory=topk", "screen.speeds=(0.5,1.5)", "feed.reorder_kappa=0.0"])


def test_unknown_theta_name_is_rejected():
    with pytest.raises(ValueError):
        TrainConfig(theta=("kappa", "nope"))


def test_theta_features_round_trip_and_v0_is_log_scaled():
    u = np.array([0.25, 0.5, 0.0, 1.0])
    theta = {n: THETA_SPACE[n].from_unit(x) for n, x in zip(NAMES, u)}
    assert theta["v0"] == pytest.approx(1.0)  # geometric middle of 0.5 .. 2
    assert theta["fast"] == pytest.approx(1.0) and theta["d_nu"] == pytest.approx(0.0)
    cfg = apply_theta(base_cfg(), theta)
    assert cfg.screen.speeds == (0.5, 1.0) and cfg.feed.reorder_kappa == pytest.approx(0.225)
    assert np.allclose(theta_features(NAMES, cfg), 2 * u - 1)


def test_apply_theta_leaves_the_base_config_unchanged():
    cfg = base_cfg()
    apply_theta(cfg, {"kappa": 0.9, "v0": 2.0, "fast": 1.0, "d_nu": -0.5})
    assert cfg.feed.reorder_kappa == 0.0 and cfg.ddm.v0 == Config().ddm.v0 and cfg.screen.speeds == (0.5, 1.5)


@pytest.mark.parametrize("name", pipeline.D_TARGETS)
def test_every_d_target_lies_in_the_training_range(name):
    f = theta_features(pipeline.D_THETA, pipeline.condition_config(f"dc@{name}"))
    assert np.all(np.abs(f) <= 1 + 1e-9)


def test_sobol_draws_cover_the_range_and_repeat_with_the_seed():
    env = ConditionalEnv(ScrollingEnv(base_cfg()), NAMES)
    first = [env.reset(seed=3)[1]["theta"]] + [env.reset()[1]["theta"] for _ in range(63)]
    again = [env.reset(seed=3)[1]["theta"]] + [env.reset()[1]["theta"] for _ in range(63)]
    other = env.reset(seed=4)[1]["theta"]
    assert first == again and other != first[0]
    u = np.array([[THETA_SPACE[n].to_unit(t[n]) for n in NAMES] for t in first])
    assert u.min() >= 0 and u.max() <= 1
    # 64 Sobol points: every half of every dimension holds exactly half of them
    assert np.all((u < 0.5).sum(axis=0) == 32)


def test_conditional_env_applies_theta_before_the_feed_is_drawn():
    theta = {"kappa": 0.9, "v0": 2.0, "fast": 1.0, "d_nu": -0.5}
    cond = ConditionalEnv(ScrollingEnv(base_cfg()), NAMES)
    plain = ScrollingEnv(apply_theta(base_cfg(), theta))
    a, info = cond.reset(seed=11, options={"theta": theta})
    b, _ = plain.reset(seed=11)
    assert info["theta"] == theta
    assert a.shape[0] == b.shape[0] + 4 and cond.observation_space.shape == a.shape
    assert np.allclose(a[:-4], b) and np.allclose(a[-4:], theta_features(NAMES, plain.cfg))
    assert np.array_equal(cond.unwrapped.feed.A, plain.feed.A)
    for action in [plain.down_actions[1]] * 30 + [plain.stay_action] * 10:
        a = cond.step(action)[0]
        b = plain.step(action)[0]
    assert np.allclose(a[:-4], b)


def test_fixed_theta_list_cycles():
    points = sobol_points(NAMES, 3)
    env = ConditionalEnv(ScrollingEnv(base_cfg()), NAMES, points)
    got = [env.reset(seed=1)[1]["theta"] for _ in range(4)]
    assert got == [*points, points[0]]
    assert sobol_points(NAMES, 3) == points  # the plain sequence is deterministic


def test_film_starts_as_a_plain_mlp_and_then_responds_to_theta():
    torch.manual_seed(0)
    net = FiLMMLP(6, 2, [8, 8], torch.nn.Tanh, film=True)
    net.zero_film_outputs()
    x = torch.randn(5, 6)
    plain = x
    for layer in net.layers:
        plain = torch.tanh(layer(plain))
    assert torch.allclose(net(x), plain)
    torch.nn.init.normal_(net.films[0][-1].weight)  # a trained generator: theta now scales the first layer
    assert not torch.allclose(net(x), plain)
    x2 = x.clone()
    x2[:, -2:] += 1.0
    gamma = net.films[0](x[:, -2:]).chunk(2, dim=-1)[0]
    gamma2 = net.films[0](x2[:, -2:]).chunk(2, dim=-1)[0]
    assert not torch.allclose(gamma, gamma2)


def test_popart_update_preserves_outputs_and_tracks_return_statistics():
    torch.manual_seed(0)
    head = PopArtHead(4)
    h = torch.randn(10, 4)
    before = head(h).detach().clone()
    targets = 50 + 10 * torch.randn(4000)
    head.update(targets, beta=0.1)  # first update takes the batch statistics
    assert torch.allclose(head(h), before, atol=1e-4)
    assert float(head.mu) == pytest.approx(float(targets.mean()), rel=1e-4)
    assert float(head.sigma) == pytest.approx(float(targets.std()), rel=1e-2)
    head.update(targets + 20, beta=0.1)
    assert torch.allclose(head(h), before, atol=1e-3)
    assert float(head.mu) == pytest.approx(float(targets.mean()) + 2, rel=1e-3)


def test_d_training_condition_parses_to_the_four_parameters():
    train = train_overrides(TrainConfig(), pipeline.CONDITIONS["dc-train"]["train"])
    assert train.theta == pipeline.D_THETA and train.total_timesteps == 20_000_000 and train.decision_steps == 5
    assert pipeline.model_dir("dc@reorder-k0.9") == pipeline.RUNS / "dc-train"
    assert pipeline.CONDITIONS["dc@reorder-k0.9"]["set"] == pipeline.CONDITIONS["reorder-k0.9"]["set"]
    assert pipeline.condition_config("dc@k0.5").feed.reorder_kappa == 0.5


def test_pipeline_does_not_train_evaluation_only_conditions(capsys):
    pipeline.train(["dc@reorder-k0"], [0], None)
    assert "skip dc@reorder-k0" in capsys.readouterr().out


def test_short_conditional_training_saves_a_model_that_plays_any_condition(tmp_path):
    from scrolling_agent.evaluation import run_episode
    from scrolling_agent.policies import PPOPolicy

    cmd = [sys.executable, str(ROOT / "scripts" / "train_ppo.py"), "--name", "dc/s0", "--seed", "0",
           "--timesteps", "512", "--n-envs", "2",
           "--set", "obs.memory=topk", "screen.speeds=(0.5,1.5)", "feed.reorder_kappa=0.0",
           "--train", "n_steps=128", "batch_size=64", "n_epochs=2", "eval_freq=256", "n_eval_episodes=2",
           "decision_steps=5", f"theta={NAMES!r}"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    run = tmp_path / "runs" / "dc" / "s0"
    (run / "final_model.zip").unlink()  # pretend it was interrupted; --resume continues from last_model.zip
    resume = [sys.executable, str(ROOT / "scripts" / "train_ppo.py"), "--name", "dc/s0", "--resume",
              "--timesteps", "1024"]
    out = subprocess.run(resume, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and "resuming" in out.stdout, out.stdout[-2000:] + out.stderr[-2000:]
    assert tuple(json.loads((run / "config.json").read_text())["train"]["theta"]) == NAMES
    policy = PPOPolicy.load(run, "final", deterministic=False)  # "best" may predate the first update here
    assert policy.theta == NAMES
    head = policy.model.policy.value_net
    assert isinstance(head, PopArtHead) and float(head.count) >= 1 and float(head.sigma) != 1.0
    for name in ["dc@reorder-k0.9", "dc@b8-v2-f1"]:
        metrics, _ = run_episode(ScrollingEnv(pipeline.condition_config(name)), policy, seed=10000)
        assert np.isfinite(metrics["return"])
