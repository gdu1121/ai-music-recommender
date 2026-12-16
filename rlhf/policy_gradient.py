"""Policy-gradient RLHF stage for the hybrid recommender (REINFORCE and PPO-clip).

This replaces the hand-written re-ranking rule `hybrid + beta * reward` with a policy that is
actually *trained* by reinforcement learning against the learned reward model.

MDP (contextual bandit, one step per recommendation list)
---------------------------------------------------------
- State: the user, summarised by their candidate pool (hybrid top-N) and per-song features phi.
- Action: an ordered slate of K songs, sampled from a Plackett-Luce policy
      pi_theta(slate) = prod_k softmax_{remaining}(z)[slate_k],     z_i = base_i / T + phi_i . theta
  Sampling is exact via the Gumbel-top-k trick.
- Reference policy pi_ref: theta = 0, i.e. the hybrid's own (softened) ranking.
- Reward: R(slate) = sum_k disc_k * rhat_i(slate_k) with disc_k = 1/log2(k+1) (the DCG weighting of
  NDCG) and rhat = z-scored learned reward model w . phi from the user's feedback. The true
  utility is never seen by the policy.
- Objective (the RLHF one):   J(theta) = E_pi[ R(slate) ] - lam * KL(pi_theta || pi_ref).
  The KL term is folded into the per-sample reward: R' = R - lam * (log pi_theta - log pi_ref).

Algorithms
----------
- "reinforce": grad J ~ mean_b A_b * grad log pi(slate_b), with a leave-one-out baseline
  A_b = R'_b - mean_{c != b} R'_c.
- "ppo": same advantages, but several optimisation epochs per batch on the clipped surrogate
  min(rho A, clip(rho, 1-eps, 1+eps) A),  rho = pi_theta / pi_old  (sequence-level ratio).
Both use Adam. Evaluation is deterministic: rank the pool by z (the policy's mode per position).

With theta = 0 the policy's ranking is exactly the hybrid's, so zero feedback gives zero change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K = 10
_DISC = 1 / np.log2(np.arange(2, K + 2))


@dataclass(frozen=True)
class PGConfig:
    algo: str = "ppo"            # "reinforce" | "ppo"
    kl_coef: float = 1.0         # lambda: strength of the pull back towards the hybrid
    temp: float = 1.0            # T: softness of the reference policy (base is z-scored in the pool)
    lr: float = 0.05
    steps: int = 6               # policy iterations per feedback round
    batch: int = 32              # slates sampled per iteration
    epochs: int = 4              # PPO epochs per batch (ignored by REINFORCE)
    clip: float = 0.2            # PPO epsilon
    slate: int = K

    def make(self, base: np.ndarray, phi: np.ndarray) -> "PolicyGradient":
        return PolicyGradient(base, phi, self)


def slate_logp(logits: np.ndarray, slates: np.ndarray, phi: np.ndarray | None = None):
    """Plackett-Luce log-prob of each slate (B, K), and d logp / d theta (B, d) if `phi` is given.

    d log pi / d theta = sum_k ( phi_{i_k} - E_{j ~ softmax over remaining}[phi_j] ).
    """
    B, k_len = slates.shape
    rows = np.arange(B)
    mask = np.ones((B, len(logits)), dtype=bool)
    logp = np.zeros(B)
    grad = np.zeros((B, phi.shape[1])) if phi is not None else None
    for k in range(k_len):
        z = np.where(mask, logits[None, :], -np.inf)
        zmax = z.max(axis=1, keepdims=True)
        e = np.exp(z - zmax)
        s = e.sum(axis=1, keepdims=True)
        logp += z[rows, slates[:, k]] - (zmax[:, 0] + np.log(s[:, 0]))
        if grad is not None:
            grad += phi[slates[:, k]] - (e / s) @ phi
        mask[rows, slates[:, k]] = False
    return logp, grad


def sample_slates(logits: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """n exact Plackett-Luce samples of k items (Gumbel-top-k)."""
    g = logits[None, :] + rng.gumbel(size=(n, len(logits)))
    return np.argsort(-g, axis=1)[:, :k]


class PolicyGradient:
    """Per-user softmax slate policy whose parameters theta are trained with REINFORCE / PPO."""

    def __init__(self, base: np.ndarray, phi: np.ndarray, cfg: PGConfig):
        self.cfg = cfg
        self.phi = phi
        self.ref_logits = (base - base.mean()) / (base.std() + 1e-8) / cfg.temp
        self.theta = np.zeros(phi.shape[1])
        self._m = np.zeros_like(self.theta)
        self._v = np.zeros_like(self.theta)
        self._t = 0
        self.last_kl = 0.0

    # ---- policy
    def logits(self, theta: np.ndarray | None = None) -> np.ndarray:
        return self.ref_logits + self.phi @ (self.theta if theta is None else theta)

    def score(self) -> np.ndarray:
        """Deterministic ranking score (higher = earlier). Equals the hybrid's order when theta = 0."""
        return self.logits()

    # ---- learning
    def _adam(self, g: np.ndarray) -> None:
        self._t += 1
        self._m = 0.9 * self._m + 0.1 * g
        self._v = 0.999 * self._v + 0.001 * g ** 2
        step = (self._m / (1 - 0.9 ** self._t)) / (np.sqrt(self._v / (1 - 0.999 ** self._t)) + 1e-8)
        self.theta = self.theta + self.cfg.lr * step         # ascent on J

    def improve(self, w: np.ndarray, rng: np.random.Generator) -> None:
        """Run `steps` policy-gradient iterations against the reward model `w . phi`."""
        if not np.any(w):
            return
        c = self.cfg
        rhat = self.phi @ w
        rhat = (rhat - rhat.mean()) / (rhat.std() + 1e-8)
        disc = _DISC[: c.slate]
        for _ in range(c.steps):
            old = self.logits()
            slates = sample_slates(old, c.batch, c.slate, rng)
            logp_old, grad = slate_logp(old, slates, self.phi)
            logp_ref, _ = slate_logp(self.ref_logits, slates)
            shaped = (rhat[slates] * disc).sum(axis=1) - c.kl_coef * (logp_old - logp_ref)
            adv = shaped - (shaped.sum() - shaped) / (c.batch - 1)           # leave-one-out baseline
            self.last_kl = float((logp_old - logp_ref).mean())               # sample estimate of KL
            if c.algo == "reinforce":
                self._adam((adv[:, None] * grad).mean(axis=0))
            elif c.algo == "ppo":
                for _ in range(c.epochs):
                    logp_new, grad_new = slate_logp(self.logits(), slates, self.phi)
                    rho = np.exp(np.clip(logp_new - logp_old, -20, 20))
                    live = ~(((adv > 0) & (rho > 1 + c.clip)) | ((adv < 0) & (rho < 1 - c.clip)))
                    self._adam(((live * rho * adv)[:, None] * grad_new).mean(axis=0))
            else:
                raise ValueError(f"unknown algo {c.algo!r}")
