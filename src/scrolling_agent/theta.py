"""Model parameters theta that vary per episode, for one parameter-conditional policy (test D).

The professor's required methods for computational-rationality training (2026-10-06): theta is drawn with a
Sobol sequence so the parameter range is covered evenly, the policy is conditioned on theta (FiLM, see
`conditional.py`), value targets are normalised across theta (PopArt) and PPO updates are KL-limited.

This module has no torch dependency except the Sobol engine, imported when first needed.

- `THETA_SPACE`: the parameters that can vary, their ranges and how they map onto a `Config`
- `apply_theta(cfg, theta)`: a copy of `cfg` with those values
- `theta_features(names, cfg)`: the values read back from a config, scaled to [-1, 1] (what the policy sees)
- `ConditionalEnv`: sets a theta on every reset and appends its features to the observation
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import Config


@dataclass(frozen=True)
class ThetaDim:
    low: float
    high: float
    log: bool
    get: Callable[[Config], float]
    set: Callable[[Config, float], Config]

    def to_unit(self, value: float) -> float:
        lo, hi, v = (np.log(self.low), np.log(self.high), np.log(value)) if self.log else (self.low, self.high, value)
        return float((v - lo) / (hi - lo))

    def from_unit(self, u: float) -> float:
        if self.log:
            return float(np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low))))
        return float(self.low + u * (self.high - self.low))


def _with(cfg: Config, section: str, **values: Any) -> Config:
    out = replace(cfg)
    setattr(out, section, replace(getattr(cfg, section), **values))
    return out


def _kappa(cfg: Config) -> float:
    if cfg.feed.reorder_kappa is None:
        raise ValueError("theta 'kappa' needs feed.reorder_kappa (same items, reordered)")
    return cfg.feed.reorder_kappa


# ranges cover the B/C test conditions; draft values (v0 1, fast 1.5, d_nu 0) lie inside
THETA_SPACE: dict[str, ThetaDim] = {
    "kappa": ThetaDim(0.0, 0.9, False, _kappa, lambda c, x: _with(c, "feed", reorder_kappa=x)),
    "v0": ThetaDim(0.5, 2.0, True, lambda c: c.ddm.v0, lambda c, x: _with(c, "ddm", v0=x)),
    "fast": ThetaDim(1.0, 1.5, False, lambda c: c.screen.speeds[-1],
                     lambda c, x: _with(c, "screen", speeds=(*c.screen.speeds[:-1], x))),
    "d_nu": ThetaDim(-0.5, 0.0, False, lambda c: c.feed.d_nu, lambda c, x: _with(c, "feed", d_nu=x)),
}


def apply_theta(cfg: Config, theta: dict[str, float]) -> Config:
    for name, value in theta.items():
        cfg = THETA_SPACE[name].set(cfg, value)
    return cfg


def theta_features(names: tuple[str, ...], cfg: Config) -> np.ndarray:
    """Theta of `cfg` scaled to [-1, 1] per dimension (outside the training range gives values beyond +-1)."""
    return np.array([2.0 * THETA_SPACE[n].to_unit(THETA_SPACE[n].get(cfg)) - 1.0 for n in names], dtype=np.float32)


def theta_from_unit(names: tuple[str, ...], u: np.ndarray) -> dict[str, float]:
    return {n: THETA_SPACE[n].from_unit(float(x)) for n, x in zip(names, u)}


def sobol_points(names: tuple[str, ...], n: int, seed: int | None = None) -> list[dict[str, float]]:
    """First `n` points of a Sobol sequence (scrambled with `seed`, or the plain sequence when None)."""
    from torch.quasirandom import SobolEngine

    engine = SobolEngine(len(names), scramble=seed is not None, seed=seed)
    return [theta_from_unit(names, u) for u in engine.draw(n).double().numpy()]


class ConditionalEnv(gym.Wrapper):
    """Set theta on every reset and append `theta_features` to each observation.

    theta comes from `reset(options={"theta": {...}})`, else from the fixed list `thetas` (cycled), else from a
    scrambled Sobol sequence seeded by the reset seed (each vector env gets its own sequence).
    Wrap outside DecisionInterval / CycleSeeds: theta is set on the base env before its reset draws the feed.
    """

    def __init__(self, env: gym.Env, names: tuple[str, ...], thetas: list[dict[str, float]] | None = None):
        super().__init__(env)
        unknown = [n for n in names if n not in THETA_SPACE]
        if unknown or not names:
            raise ValueError(f"bad theta names {names!r}; choose from {', '.join(THETA_SPACE)}")
        self.names = tuple(names)
        self.base_cfg = env.unwrapped.cfg
        self._fixed = list(thetas) if thetas else None
        self._next = 0
        self._sobol = None
        self.theta: dict[str, float] | None = None
        n = env.observation_space.shape[0] + len(self.names)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)

    def _draw(self, seed: int | None) -> dict[str, float]:
        if self._fixed:
            theta = self._fixed[self._next % len(self._fixed)]
            self._next += 1
            return dict(theta)
        if seed is not None or self._sobol is None:
            from torch.quasirandom import SobolEngine

            self._sobol = SobolEngine(len(self.names), scramble=True, seed=0 if seed is None else int(seed))
        return theta_from_unit(self.names, self._sobol.draw(1)[0].double().numpy())

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        theta = (options or {}).get("theta") or self._draw(seed)
        self.theta = {n: float(theta[n]) for n in self.names}
        self.env.unwrapped.cfg = apply_theta(self.base_cfg, self.theta)
        obs, info = self.env.reset(seed=seed, options=options)
        return self._augment(obs), {**info, "theta": self.theta}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs), reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self.env.unwrapped.action_masks()

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, theta_features(self.names, self.env.unwrapped.cfg)]).astype(np.float32)
