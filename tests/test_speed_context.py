"""Check context timing, missing denominators, controls and trajectory preservation."""
import math
import numpy as np
import pytest
from scrolling_agent import ScrollingEnv
from scrolling_agent.evaluation import run_episode
from scrolling_agent.feed import Feed
from scrolling_agent.policies import GreedyKnown
from scripts.experiments.speed_context import LastUnderstood, SlowAfterGood, SpeedRecorder, local_good_share, mean_se, speed_stats
from scripts.pipeline import condition_config


def make_env():
    cfg = condition_config('speed2')
    cfg.ddm.noise = 0
    A = np.full(100, 0.3)
    A[1] = 1.2
    env = ScrollingEnv(cfg, Feed(np.arange(100) % 2, A, np.ones(100), np.ones(100)))
    env.reset(seed=1)
    return env


def test_last_revealed_ties_and_reset():
    e = make_env()
    c = LastUnderstood()
    c.update(e)
    assert c.A is None
    e.step_count = 1
    e.understood[[0, 1]] = True
    c.update(e)
    assert (c.item, c.A, c.ties) == (1, 1.2, 2)
    e.step_count = 2
    e.w[1] = 10
    c.update(e)
    assert c.A == 1.2 and c.step == 1
    e.reset(seed=2)
    c.update(e)
    assert c.A is None


def test_recorder_is_pre_action_and_excludes_blocked():
    e = make_env()
    e.x[:] = .99
    rec = SpeedRecorder(lambda env: env.down_actions[0])
    a = rec(e)
    assert rec.rows[-1]['good'] is None
    e.step(a)
    assert e.understood.any()
    rec(e)
    assert rec.rows[-1]['last_item'] is not None
    n = len(rec.rows)
    e.scroll = e.max_scroll
    rec(e)
    assert len(rec.rows) == n


def test_adaptive_uses_initial_A_not_decayed_rate():
    e = make_env()
    p = SlowAfterGood()
    assert p(e) == e.down_actions[0]
    e.step_count = 1
    e.understood[0] = True
    assert p(e) == e.down_actions[1]
    e.step_count = 2
    e.understood[1] = True
    e.w[1] = 10
    assert p(e) == e.down_actions[0]


def test_recording_preserves_return_and_counts_moving_steps():
    cfg = condition_config('speed2')
    a, _ = run_episode(ScrollingEnv(cfg), GreedyKnown(.6), seed=10000)
    rec = SpeedRecorder(GreedyKnown(.6))
    b, _ = run_episode(ScrollingEnv(cfg), rec, seed=10000)
    assert a['return'] == b['return']
    assert len(rec.rows) * cfg.time.dt == pytest.approx(b['time_down'])
    assert b['invalid_actions'] == 0


def test_denominators_and_seed_SE():
    rows = [dict(good=g, slow=s, speed=.5 if s else 1.5) for g,s in [(1,1),(1,0),(0,0),(None,1)]]
    m = speed_stats(rows)
    assert m['slowing_index'] == .5 and m['fast_fraction'] == .5
    assert (m['n_good'],m['n_bad'],m['n_unknown']) == (2,1,1)
    assert math.isnan(speed_stats([])['slowing_index'])
    assert math.isnan(speed_stats(rows[:2])['slowing_index'])
    assert mean_se([1,2,3]) == pytest.approx((2,1 / np.sqrt(3)))
    assert math.isnan(mean_se([1])[1])


def test_local_viewport_and_next_three():
    e = make_env()
    assert local_good_share(e) == .5
    e.scroll = .25
    assert local_good_share(e) == pytest.approx(3 / 7)
    e.scroll = e.max_scroll
    assert local_good_share(e) == pytest.approx(2 / 3)


def test_conditions_preserve_model_defaults():
    for name,k in [('speed2',0),('speed2-kappa0.9',.9)]:
        cfg=condition_config(name)
        assert cfg.screen.speeds == (.5,1.5) and cfg.feed.kappa == k
        assert cfg.ddm.v0 == 1 and cfg.ddm.pv == 2
        e=ScrollingEnv(cfg)
        e.reset(seed=0)
        assert e.action_space.n == 10
        assert all(e.action_masks()[a] for a in e.down_actions)
