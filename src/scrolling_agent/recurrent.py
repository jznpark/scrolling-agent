"""Recurrent (LSTM) PPO with action masks — feasibility pilot (test E2).

sb3-contrib's RecurrentPPO has no action masks, while every other PPO here is a MaskablePPO.
Instead of patching the algorithm, the mask travels inside the observation:

- `MaskInObs` turns the observation into {"obs": observation, "mask": action mask (0/1)};
- `ObsOnly` feeds only "obs" to the LSTM (the network sees the same input as the MLP PPO);
- `MaskedLstmPolicy` sets the logits of invalid actions to -1e8 before sampling, exactly as
  MaskablePPO does. Because the mask is part of the observation, the rollout buffer stores it
  with each step and the PPO update sees the same masked distribution as the rollout.

VecNormalize must normalise only "obs" (`norm_obs_keys=["obs"]`). `RecurrentPPOPolicy` plays a
trained model in `run_episode`, carrying the LSTM state between decisions.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib.common.recurrent.policies import RecurrentMultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .config import config_from_dict
from .env import ScrollingEnv

MASK_LOGIT = -1e8


class MaskInObs(gym.ObservationWrapper):
    """Observation -> {"obs": observation, "mask": current action mask as float32 0/1}."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        n = env.action_space.n
        self.observation_space = spaces.Dict({
            "obs": env.observation_space,
            "mask": spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float32),
        })

    def observation(self, observation):
        mask = self.env.unwrapped.action_masks().astype(np.float32)
        return {"obs": np.asarray(observation, dtype=np.float32), "mask": mask}

    def action_masks(self) -> np.ndarray:
        return self.env.unwrapped.action_masks()


class ObsOnly(BaseFeaturesExtractor):
    """Pass "obs" through unchanged; the mask is used only for the logits."""

    def __init__(self, observation_space: spaces.Dict):
        super().__init__(observation_space, features_dim=int(observation_space["obs"].shape[0]))

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return observations["obs"]


def apply_mask(logits: th.Tensor, mask: th.Tensor) -> th.Tensor:
    """Invalid actions get MASK_LOGIT. A row with no valid action (zero padding in the recurrent
    rollout buffer) is left unmasked: those rows are excluded from the loss anyway."""
    valid = mask > 0.5
    valid = valid | ~valid.any(dim=-1, keepdim=True)
    return th.where(valid, logits, th.full_like(logits, MASK_LOGIT))


class MaskedLstmPolicy(RecurrentMultiInputActorCriticPolicy):
    """Recurrent actor-critic whose action distribution respects obs["mask"]."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", ObsOnly)
        super().__init__(*args, **kwargs)
        self._mask: th.Tensor | None = None

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):
        logits = self.action_net(latent_pi)
        if self._mask is not None:
            logits = apply_mask(logits, self._mask.reshape(logits.shape))
        return self.action_dist.proba_distribution(action_logits=logits)

    def forward(self, obs, lstm_states, episode_starts, deterministic=False):
        self._mask = obs["mask"]
        return super().forward(obs, lstm_states, episode_starts, deterministic)

    def get_distribution(self, obs, lstm_states, episode_starts):
        self._mask = obs["mask"]
        return super().get_distribution(obs, lstm_states, episode_starts)

    def evaluate_actions(self, obs, actions, lstm_states, episode_starts):
        self._mask = obs["mask"]
        return super().evaluate_actions(obs, actions, lstm_states, episode_starts)


class RecurrentPPOPolicy:
    """A trained masked RecurrentPPO model for `run_episode`: keeps the LSTM state across decisions
    and starts it afresh at each episode (same decision-interval rule as PPOPolicy)."""

    def __init__(self, model, vecnormalize=None, deterministic: bool = True, decision_steps: int = 1):
        self.model, self.vecnormalize, self.deterministic = model, vecnormalize, deterministic
        self._state = None
        self._start = True
        self._last_step = -1
        self._hold = None
        if decision_steps > 1:
            from .decision import DecisionHold

            self._hold = DecisionHold(self._decide, decision_steps)

    @classmethod
    def load(cls, run_dir: str | Path, which: str = "best", deterministic: bool = True) -> RecurrentPPOPolicy:
        from sb3_contrib import RecurrentPPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        run_dir = Path(run_dir)
        model = RecurrentPPO.load(run_dir / f"{which}_model.zip", device="cpu",
                                  custom_objects={"policy_class": MaskedLstmPolicy})
        stored = json.loads((run_dir / "config.json").read_text())
        cfg = config_from_dict(stored["config"])
        vecnormalize = None
        stats = run_dir / f"{which}_vecnormalize.pkl"
        if stats.exists():
            vecnormalize = VecNormalize.load(str(stats), DummyVecEnv([lambda: MaskInObs(ScrollingEnv(cfg))]))
            vecnormalize.training = False
        return cls(model, vecnormalize, deterministic, int(stored["train"].get("decision_steps", 1)))

    def __call__(self, env: ScrollingEnv) -> int:
        if env.step_count == 0 or env.step_count < self._last_step:
            self._state, self._start = None, True  # new episode
        self._last_step = env.step_count
        return self._hold(env) if self._hold is not None else self._decide(env)

    def _decide(self, env: ScrollingEnv) -> int:
        obs = {"obs": env.observe().astype(np.float32), "mask": env.action_masks().astype(np.float32)}
        if self.vecnormalize is not None:
            obs = self.vecnormalize.normalize_obs(obs)
        batch = {k: v[None] for k, v in obs.items()}
        action, self._state = self.model.predict(batch, state=self._state, episode_start=np.array([self._start]),
                                                 deterministic=self.deterministic)
        self._start = False
        return int(action[0])
