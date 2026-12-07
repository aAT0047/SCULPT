"""Active-locus sparse Beta-Binomial likelihood and analytical quasi-Fisher observability."""
from __future__ import annotations

import hashlib
import math
import torch

_CONST_LGAMMA_CACHE: dict[float, float] = {}


def lanczos_lgamma(z: torch.Tensor) -> torch.Tensor:
    """Pure tensor 9-term Lanczos log-gamma approximation (avoids NPU->CPU fallback)."""
    x = (
        0.99999999999980993
        + 676.5203681218851 / z
        - 1259.1392167224028 / (z + 1.0)
        + 771.32342877765313 / (z + 2.0)
        - 176.61502916214059 / (z + 3.0)
        + 12.507343278686905 / (z + 4.0)
        - 0.13857109526572012 / (z + 5.0)
        + 9.9843695780195716e-6 / (z + 6.0)
        + 1.5056327351493116e-7 / (z + 7.0)
    )
    t = z + 6.5
    return (z - 0.5) * torch.log(t) - t + 0.9189385332046727 + torch.log(x)


def beta_binomial_log_prob(
    alt: torch.Tensor,
    total: torch.Tensor,
    probability: torch.Tensor,
    concentration: float = 40.0,
    sparse_active: bool = True,
) -> torch.Tensor:
    """Overdispersed Beta-Binomial log-likelihood.

    When `sparse_active=True` (default), evaluates log-gamma strictly over the active
    nonzero capture set Omega_+ = {(s, m) : T_{s,m} > 0}. Because BetaBinomial(0 | 0, a, b) = 1
    (log p = 0), summing over Omega_+ is algebraically identical to dense (N x M) summation
    while cutting redundant log-gamma evaluations by 8x-40x on sparse spatial matrices.
    """
    if not sparse_active:
        p = probability.clamp(1e-5, 1.0 - 1e-5)
        a, b = p * concentration, (1.0 - p) * concentration
        v, n = alt, total
        log_c = torch.lgamma(n + 1.0) - torch.lgamma(v + 1.0) - torch.lgamma(n - v + 1.0)
        lp = log_c + torch.lgamma(v + a) + torch.lgamma(n - v + b) - torch.lgamma(n + a + b)
        lp = lp - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
        return torch.where(n > 0, lp, torch.zeros_like(lp))

    n2 = total[0] if total.ndim == 3 else total
    a2 = alt[0] if alt.ndim == 3 else alt
    nz = torch.nonzero(n2 > 0, as_tuple=False)
    lead = probability.shape[:-2]
    if nz.numel() == 0:
        return probability.new_zeros((*lead, 1, 1))
    lg = lanczos_lgamma if probability.device.type == "npu" else torch.lgamma
    in_idx, im_idx = nz[:, 0], nz[:, 1]
    v = a2[in_idx, im_idx]
    n = n2[in_idx, im_idx]
    p = probability[..., in_idx, im_idx].clamp(1e-5, 1.0 - 1e-5)
    k = float(concentration)
    if k not in _CONST_LGAMMA_CACHE:
        _CONST_LGAMMA_CACHE[k] = math.lgamma(k)
    a = p * k
    b = (1.0 - p) * k
    log_c = lg(n + 1.0) - lg(v + 1.0) - lg(n - v + 1.0)
    lp_nz = log_c + lg(v + a) + lg(n - v + b) - lg(n + k) - lg(a) - lg(b) + _CONST_LGAMMA_CACHE[k]
    return lp_nz.unsqueeze(-1)


def binomial_log_prob(alt: torch.Tensor, total: torch.Tensor, probability: torch.Tensor) -> torch.Tensor:
    p = probability.clamp(1e-6, 1.0 - 1e-6)
    lp = torch.lgamma(total + 1.0) - torch.lgamma(alt + 1.0) - torch.lgamma(total - alt + 1.0)
    return lp + alt * p.log() + (total - alt) * torch.log1p(-p)


def local_genetic_log_prob(
    alt: torch.Tensor,
    total: torch.Tensor,
    probability: torch.Tensor,
    observation_model: str = "beta_binomial",
    concentration: float = 40.0,
) -> torch.Tensor:
    if observation_model == "beta_binomial":
        return beta_binomial_log_prob(alt, total, probability, concentration, sparse_active=True)
    if observation_model == "binomial":
        return binomial_log_prob(alt, total, probability)
    raise ValueError(f"Unsupported genetic observation model: {observation_model}")


def fixed_alr_noise(mu: torch.Tensor, clone_ids: list[str], samples: int, seed: int) -> torch.Tensor:
    """Common random numbers (CRN) indexed deterministically by clone ID."""
    columns = []
    for clone_id in clone_ids[1:]:
        key = int.from_bytes(hashlib.sha256(str(clone_id).encode()).digest()[:8], "little")
        generator = torch.Generator(device="cpu").manual_seed((int(seed) + key) % (2**63 - 1))
        columns.append(torch.randn((int(samples), len(mu)), generator=generator, dtype=mu.dtype))
    return torch.stack(columns, -1).to(mu.device)


def independent_alr_samples(
    mu: torch.Tensor, logstd: torch.Tensor, clone_ids: list[str], samples: int, seed: int
) -> torch.Tensor:
    """Draw logistic-normal simplex samples with diploid normal anchored at index 0."""
    noise = fixed_alr_noise(mu, clone_ids, samples, seed)
    logits = mu[None] + logstd.exp()[None] * noise
    return torch.cat([logits.new_zeros((*logits.shape[:-1], 1)), logits], -1).softmax(-1)


def genetic_elbo(
    mu: torch.Tensor,
    logstd: torch.Tensor,
    alt: torch.Tensor,
    total: torch.Tensor,
    rates: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: float = 1.5,
    observation_model: str = "beta_binomial",
    concentration: float = 40.0,
    *,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = mu[None] + logstd.exp()[None] * noise
    draws = torch.cat([logits.new_zeros((*logits.shape[:-1], 1)), logits], -1).softmax(-1)
    probability = draws @ rates
    lp = local_genetic_log_prob(alt[None], total[None], probability, observation_model, concentration)
    likelihood = lp.sum((-1, -2)).mean()
    kl = 0.5 * (
        (logstd.exp().square() + (mu - prior_mean[None]).square()) / (prior_std**2)
        - 1.0
        + 2.0 * (math.log(prior_std) - logstd)
    ).sum()
    return likelihood - kl, likelihood, kl


def information_diagnostics(
    total: torch.Tensor, rates: torch.Tensor, pi: torch.Tensor | None = None, concentration: float = 40.0
) -> dict[str, torch.Tensor]:
    """Analytical per-spot Beta-Binomial quasi-Fisher information matrix."""
    k = rates.shape[0] - 1
    if pi is None:
        pi = total.new_full((total.shape[0], k + 1), 1.0 / (k + 1))
    p = (pi @ rates).clamp(1e-4, 1.0 - 1e-4)
    effective_n = total * (1.0 + concentration) / (total + concentration)
    w = effective_n / (p * (1.0 - p) + 1e-6)
    b = rates[1:] - rates[:1]
    j = torch.einsum("nm,km,lm->nkl", w, b, b)
    eig = torch.linalg.eigvalsh(j).clamp_min(0.0)
    threshold = eig.amax(-1, keepdim=True).clamp_min(1.0) * 1e-5
    rank = (eig > threshold).sum(-1)
    pair = torch.einsum("nm,klm->nkl", effective_n, (rates[:, None] - rates[None, :]).square())
    return {
        "matrix": j,
        "eigenvalues": eig,
        "rank": rank,
        "min_eigenvalue": eig[:, 0],
        "score": eig[:, 0] / (1.0 + eig[:, 0]),
        "pair_information": pair,
        "structurally_identifiable": rank == k,
    }
