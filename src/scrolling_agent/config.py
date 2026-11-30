"""Configuration for the scrolling agent.

Values marked [draft] come from the professor's design draft v0.1 (2026-10-14),
section 10 "초기 구현과 검증 기준" — they are starting values, not fixed choices.
Values marked [TBD] are not given in the draft; they are temporary team choices
and should be revisited once the environment runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace


ATTENTION_MODES = ("none", "log", "power")


@dataclass
class TimeConfig:
    session_seconds: float = 120.0      # [draft] T
    dt: float = 0.1                     # [draft] step length (s)
    step_cost: float = 0.01             # [draft] c per step
    transition_seconds: float = 0.2     # [draft] click / back each take 0.2 s (2 steps)

    @property
    def n_steps(self) -> int:
        """N = T / dt."""
        return int(round(self.session_seconds / self.dt))

    @property
    def cost_per_second(self) -> float:
        """c / dt — keep this equal when comparing different dt."""
        return self.step_cost / self.dt

    @property
    def transition_steps(self) -> int:
        """Steps taken by one click or back transition."""
        return int(round(self.transition_seconds / self.dt))


@dataclass
class ScreenConfig:
    n_items: int = 100                  # [draft] finite list length
    cards_per_screen: float = 3.0       # [draft] screen height ≈ 3 cards
    visible_fraction: float = 0.5       # [draft] DDM active when ≥ 50% of a thumbnail is visible
    speeds: tuple[float, ...] = (0.5,)  # [draft] screen heights / s; later (0.5, 1.5)
    columns: int = 1                    # [ext] shopping grid: cards side by side per row; 1 = draft single column

    def __post_init__(self) -> None:
        if self.columns < 1:
            raise ValueError(f"columns must be >= 1, got {self.columns}")

    @property
    def n_rows(self) -> int:
        """Rows of the list; item i sits in row i // columns (the last row may be partly empty)."""
        return math.ceil(self.n_items / self.columns)

    @property
    def max_visible_slots(self) -> int:
        """Most items that can pass the visibility rule at once (two half rows at the edges)."""
        return (math.ceil(self.cards_per_screen) + 1) * self.columns


@dataclass
class DDMConfig:
    threshold: float = 1.0              # [draft] B (single upper threshold)
    noise: float = 0.25                 # [draft] σ, evidence / sqrt(s)
    v0: float = 1.0                     # [draft] speed at which drift halves (screen heights / s)
    pv: float = 2.0                     # [draft] shape of speed attenuation
    dt_internal: float = 0.01           # [TBD] inner integration step for exposure while moving
    # Off-screen residual processing (extension, team hypothesis). Off by default (draft:
    # evidence frozen off screen). After an item stops being visible, its evidence keeps
    # accumulating with weight exp(-s / tau_residual), s = time since it was last visible:
    # in expectation tau_residual extra seconds of processing at the drift it had on screen.
    tau_residual: float = 0.0           # [ext] s; 0 = frozen (MVP)
    residual_in_watch: bool = False     # [ext] also while watching / in transitions (list hidden)
    # Attention split (extension; draft "주의 자원의 경쟁", cf. Kim 2025 v0 / log2 N). Off by
    # default. Drift of each visible, not yet understood item is multiplied by h(N), N = the
    # number of such items on screen at that moment.
    attention: str = "none"             # [ext] "none" | "log": 1/log2(N+1) | "power": N^-attention_beta
    attention_beta: float = 1.0         # [ext] exponent of "power" (1 = attention shared equally)

    def __post_init__(self) -> None:
        if self.attention not in ATTENTION_MODES:
            raise ValueError(f"ddm.attention must be one of {ATTENTION_MODES}, got {self.attention!r}")

    def speed_gain(self, speed: float) -> float:
        """g(|v|) = 1 / (1 + (|v|/v0)^pv); g(0) = 1."""
        return 1.0 / (1.0 + (abs(speed) / self.v0) ** self.pv)

    def attention_gain(self, n_unread: int) -> float:
        """h(N) for N visible unread items; h(1) = 1 in every mode, h(0) = 1."""
        if self.attention == "none" or n_unread <= 1:
            return 1.0
        if self.attention == "log":
            return 1.0 / math.log2(n_unread + 1)
        return float(n_unread) ** -self.attention_beta


@dataclass
class FeedConfig:
    """Stochastic feed generator (draft section 06). Numbers are [TBD] unless noted."""

    p: float = 0.3                      # share of promising type z=1
    kappa: float = 0.0                  # persistence of neighbouring types, 0 <= kappa < 1
    a0: float = math.log(0.5)           # log A intercept
    a1: float = math.log(3.0)           # log A boost for z=1 (must be > 0)
    sigma_A: float = 0.3
    m_nu: float = 0.0                   # log nu mean  -> nu ~ 1 evidence/s
    d_nu: float = 0.0                   # negative: promising items are harder to understand
    sigma_nu: float = 0.3
    m_lambda: float = math.log(0.3)     # log lambda mean (1/s)
    sigma_lambda: float = 0.3
    reorder_kappa: float | None = None  # [exp] keep the generated items, reorder them with this persistence; None = off


@dataclass
class EstimateConfig:
    """Value estimation error (extension; draft "이해 후 보상 추정 오차"). Off by default.

    On understanding, the agent sees log-noisy values
        log A_hat = log A + sigma_est * eps_A * f(w),   (same for lambda if noise_lambda)
    where f(w) = exp(-w / tau_learn) fades the error while the item is watched;
    tau_learn = 0 means the true values are known after the first watched step.
    """

    sigma_est: float = 0.0              # [ext] log-scale error at understanding; 0 = exact (MVP)
    noise_lambda: bool = True           # [ext] also perturb lambda
    tau_learn: float = 0.0              # [ext] s of watching over which the error fades


@dataclass
class PreviewConfig:
    enabled: bool = False               # [ext] auto-preview understood, unwatched cards
    seconds: float = 1.0                # [ext] actual watch time, excluding open / close

    def __post_init__(self) -> None:
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("preview.seconds must be finite and greater than zero")


@dataclass
class AdsConfig:
    """Sponsored cards in the feed (extension). Off by default (`every = 0`).

    Every `every`-th card of a generated feed is replaced by an ad: it gives no
    watch reward (A = 0) and carries no latent type. The agent still has to
    understand it from the thumbnail (drift exp(m_nu_ad)) unless `disclosed`
    marks ads as known from the first sight, like a visible "sponsored" label.
    """

    every: int = 0                      # [ext] every k-th card is an ad; 0 = no ads (MVP)
    disclosed: bool = False             # [ext] ads are labelled: known as ads at first sight
    m_nu_ad: float = 0.0                # [ext] log drift of ads ("it's an ad" realisation speed)


@dataclass
class ObsConfig:
    """What the observation vector holds about the items in memory (learning design, not the model).

    "full" lists every item of the feed (draft default, 6 features x n_items). "topk" keeps only
    the `top_k` understood items with the highest known current rate, sorted, so the network
    sees a short, position-free shortlist. Both use only what the agent may know.
    """

    memory: str = "full"                # [TBD] "full" | "topk"
    top_k: int = 10                     # [TBD] shortlist length for "topk"
    recent: bool = False                # [exp] add recent context: A of the last understood item, seconds since,
                                        #       mean A of the last `recent_n` understood items
    recent_n: int = 5                   # [exp] window of that mean

    def __post_init__(self) -> None:
        if self.memory not in ("full", "topk"):
            raise ValueError(f"obs.memory must be 'full' or 'topk', got {self.memory!r}")
        if self.top_k < 1:
            raise ValueError("obs.top_k must be >= 1")
        if self.recent_n < 1:
            raise ValueError("obs.recent_n must be >= 1")


@dataclass
class Config:
    time: TimeConfig = field(default_factory=TimeConfig)
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    ddm: DDMConfig = field(default_factory=DDMConfig)
    feed: FeedConfig = field(default_factory=FeedConfig)
    estimate: EstimateConfig = field(default_factory=EstimateConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    ads: AdsConfig = field(default_factory=AdsConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)


def config_from_dict(data: dict) -> Config:
    """Rebuild a Config from `dataclasses.asdict` output (e.g. a run's config.json)."""
    cfg = Config()
    for section, values in data.items():
        current = getattr(cfg, section)
        fixed = {k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
        setattr(cfg, section, replace(current, **fixed))
    return cfg


@dataclass
class TrainConfig:
    """MaskablePPO training (step 5). All values are [TBD] starting points."""

    total_timesteps: int = 1_000_000
    n_envs: int = 8
    n_steps: int = 2048                 # rollout steps per env per update (1024 in the pilot)
    batch_size: int = 512
    n_epochs: int = 10
    learning_rate: float = 3e-4
    lr_schedule: str = "constant"       # [TBD] "constant" | "linear" (learning_rate -> 0 at the end of training)
    gamma: float = 0.999                # training discount; evaluation uses the undiscounted return
    gae_lambda: float = 0.95
    ent_coef: float = 0.001             # 0.01 in the 10-15 pilot (too random: click-back loops)
    target_kl: float = 0.02
    net_arch: tuple[int, ...] = (256, 256)
    eval_freq: int = 50_000             # total env steps between evaluations
    checkpoint_freq: int = 100_000      # total env steps between last_model.zip saves (for --resume)
    decision_steps: int = 1             # [TBD] hold each PPO decision up to k env steps (scrolling_agent.decision)
    n_eval_episodes: int = 10
    eval_seed: int = 10_000             # evaluation lists / DDM seeds start here (never used in training)
    # parameter-conditional training (scrolling_agent.theta / .conditional): one policy over a parameter range
    theta: tuple[str, ...] = ()         # [exp] parameters drawn per episode (Sobol) and given to the policy; () = off
    film: bool = True                   # [exp] with theta: condition the hidden layers on theta (FiLM)
    popart: bool = True                 # [exp] with theta: adaptive value normalisation (PopArt) instead of
                                        #       VecNormalize reward scaling
    popart_beta: float = 0.1            # [exp] PopArt statistics step per rollout

    def __post_init__(self) -> None:
        from .theta import THETA_SPACE  # local import: theta imports this module

        unknown = [name for name in self.theta if name not in THETA_SPACE]
        if unknown:
            raise ValueError(f"unknown theta {unknown}; choose from {', '.join(THETA_SPACE)}")
        if not 0 < self.popart_beta <= 1:
            raise ValueError("popart_beta must be in (0, 1]")
