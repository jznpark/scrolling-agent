"""Masked recurrent PPO (scrolling_agent.recurrent)."""

from __future__ import annotations

import numpy as np
import pytest
import torch as th

pytest.importorskip("sb3_contrib")

from sb3_contrib import RecurrentPPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from scrolling_agent import ScrollingEnv  # noqa: E402
from scrolling_agent.decision import DecisionInterval  # noqa: E402
from scrolling_agent.evaluation import run_episode  # noqa: E402
from scrolling_agent.recurrent import (  # noqa: E402
    MASK_LOGIT,
    MaskedLstmPolicy,
    MaskInObs,
    RecurrentPPOPolicy,
    apply_mask,
)


def test_mask_in_obs_matches_env_mask():
    env = MaskInObs(DecisionInterval(ScrollingEnv(), 5))
    obs, _ = env.reset(seed=1)
    for _ in range(30):
        assert np.array_equal(obs["mask"] > 0.5, env.unwrapped.action_masks())
        assert env.observation_space.contains(obs)
        action = int(np.flatnonzero(env.action_masks())[0])
        obs, *_ = env.step(action)


def test_apply_mask_blocks_invalid_and_leaves_padding_rows():
    logits = th.zeros(2, 3)
    mask = th.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    out = apply_mask(logits, mask)
    assert out[0, 1] == MASK_LOGIT and out[0, 0] == 0 and out[0, 2] == 0
    assert th.all(out[1] == 0)  # zero padding row: unmasked, no NaN in the distribution


def _model(env):
    venv = VecNormalize(DummyVecEnv([lambda: env]), norm_obs_keys=["obs"])
    return RecurrentPPO(MaskedLstmPolicy, venv, n_steps=32, batch_size=16, n_epochs=1,
                        policy_kwargs={"lstm_hidden_size": 8, "net_arch": [16]}, seed=0, device="cpu"), venv


def test_masked_policy_only_samples_valid_actions_and_learns():
    model, venv = _model(MaskInObs(ScrollingEnv()))
    model.learn(64)  # one PPO update runs with the masked distribution (padding included)
    obs = venv.reset()
    state, start = None, np.array([True])
    for _ in range(200):
        action, state = model.predict(obs, state=state, episode_start=start, deterministic=False)
        mask = venv.envs[0].action_masks()
        assert mask[int(action[0])], "sampled an invalid action"
        obs, _, done, _ = venv.step(action)
        start = done


def test_recurrent_policy_plays_an_episode_and_resets_state(tmp_path):
    model, venv = _model(MaskInObs(ScrollingEnv()))
    policy = RecurrentPPOPolicy(model, venv, deterministic=False, decision_steps=5)
    env = ScrollingEnv()
    m1, _ = run_episode(env, policy, seed=3, reference=True)
    assert m1["invalid_actions"] == 0
    m2, _ = run_episode(env, policy, seed=3, reference=True)
    assert m2["invalid_actions"] == 0
    assert policy._start is False and policy._state is not None
