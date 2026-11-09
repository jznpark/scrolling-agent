"""CLI timestep overrides must win over a named condition's training budget."""
from scripts import pipeline
import pytest


@pytest.mark.parametrize('condition', ['base', 'speed2', 'speed2-kappa0.9'])
def test_explicit_timesteps_win(monkeypatch, tmp_path, condition):
    calls = []
    class Process:
        returncode = 0
        def __init__(self, cmd, **kwargs):
            calls.append(cmd)
        def wait(self):
            return 0
    monkeypatch.setattr(pipeline, 'RUNS', tmp_path)
    monkeypatch.setattr(pipeline.subprocess, 'Popen', Process)
    pipeline.train([condition], [0], 1024)
    cmd = calls[0]
    assert cmd[-1] == 'total_timesteps=1024'
    assert cmd.index('--train') < len(cmd) - 1


def test_parallel_limit_and_all_seeds_are_run(monkeypatch, tmp_path):
    active, peak, calls = [], [], []
    class Process:
        returncode = 0
        def __init__(self, cmd, **kwargs):
            active.append(self)
            peak.append(len(active))
            calls.append(cmd)
        def wait(self):
            active.remove(self)
    monkeypatch.setattr(pipeline, 'RUNS', tmp_path)
    monkeypatch.setattr(pipeline.subprocess, 'Popen', Process)
    pipeline.train(['speed2', 'speed2-kappa0.9'], [0, 1, 2], None, max_parallel=2)
    assert len(calls) == 6 and max(peak) == 2 and not active


def test_two_million_followup_keeps_environment_and_primary_budget():
    from dataclasses import asdict
    from scrolling_agent.config import TrainConfig
    from scrolling_agent.cli import train_overrides
    a, b = 'speed2-kappa0.9', 'speed2-kappa0.9-2m'
    assert asdict(pipeline.condition_config(a)) == asdict(pipeline.condition_config(b))
    assert train_overrides(TrainConfig(), pipeline.CONDITIONS[a]['train']).total_timesteps == 1_000_000
    assert train_overrides(TrainConfig(), pipeline.CONDITIONS[b]['train']).total_timesteps == 2_000_000
