"""SCULPT closed-loop equilibrium solver and observation-only biophysical ASE refinement."""
from __future__ import annotations

import hashlib
import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .data import SpatialObserved, compute_universal_expression_features
from .layers import (
    GenotypeCrossAttention,
    GraphAttention,
    StructureCrossAttention,
    UniversalTreeSetEncoder,
    candidate_graph,
    edge_softmax,
    row_stochastic_with_self,
)
from .likelihood import (
    fixed_alr_noise,
    genetic_elbo,
    independent_alr_samples,
    information_diagnostics,
    local_genetic_log_prob,
)


class SCULPTModel(nn.Module):
    """Spatial Clonal Unmixing via Likelihood- and Phylogeny-guided Territories (SCULPT).

    Jointly resolves spot-level clonal mixtures Pi^{(t)}, boundary-preserving spatial affinity
    weights W^{(t)}, and candidate phylogeny posteriors omega^{(t)} via Fisher-guided attention
    and common-random-number ELBO-gradient fixed-point iteration.
    """

    TRACE_KEYS = (
        "iteration",
        "sampling_seed",
        "mean",
        "candidate_weights",
        "spatial_updates_consumed",
        "tree_updates_consumed",
        "graph_delta",
        "tree_delta",
        "omega_max",
        "omega_entropy",
        "residual_composition",
        "residual_graph",
        "residual_tree",
    )

    def __init__(
        self,
        pca_dim: int = 32,
        max_hvg: int = 500,
        hidden: int = 128,
        heads: int = 4,
        dropout: float = 0.1,
        neighbors: int = 24,
        concentration: float = 40.0,
        error_rate: float = 1e-3,
        prior_std: float = 1.5,
        observation_model: str = "beta_binomial",
        expression_dropout: float = 0.15,
        gradient_samples: int = 8,
    ):
        super().__init__()
        if hidden % heads or pca_dim < 4 or not 0 <= error_rate < 0.5:
            raise ValueError("Invalid hidden/heads/pca_dim/error_rate configuration")
        if concentration <= 0 or prior_std <= 0 or observation_model not in ("beta_binomial", "binomial"):
            raise ValueError("Invalid genetic observation configuration")
        self.pca_dim = int(pca_dim)
        self.max_hvg = int(max_hvg)
        self.hidden = int(hidden)
        self.heads = int(heads)
        self.neighbors = int(neighbors)
        self.concentration = float(concentration)
        self.error_rate = float(error_rate)
        self.prior_std = float(prior_std)
        self.observation_model = observation_model
        self.expression_dropout = float(expression_dropout)
        self.gradient_samples = int(gradient_samples)

        self.expression = nn.Sequential(
            nn.Linear(self.pca_dim + 4, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.pca_decoder = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.pca_dim),
        )
        self.spatial = nn.ModuleList([GraphAttention(hidden, heads, dropout) for _ in range(2)])
        self.structure_attention = StructureCrossAttention(hidden, heads, dropout)
        self.tree = UniversalTreeSetEncoder(hidden, dropout)
        self.genotype_attention = GenotypeCrossAttention(hidden, heads, dropout)
        self.unmixing = nn.Sequential(
            nn.Linear(4 * hidden + 6, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )
        self.compatibility_scale = nn.Parameter(torch.tensor(-1.0))
        self.neighbor_scale = nn.Parameter(torch.zeros(()))
        self.spatial_controller = nn.Sequential(
            nn.Linear(2 * hidden + 13, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # out_features=2 (channel 0 active) avoids aarch64 CPU oneDNN GEMM out_features=1 bug
        self.refine = nn.Sequential(nn.Linear(4 * hidden + 9, hidden), nn.GELU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.refine[2].weight)
        nn.init.zeros_(self.refine[2].bias)
        self.register_buffer("_anchor", torch.zeros(1), persistent=False)

    @staticmethod
    def _candidate_prior(observed: SpatialObserved, use_dna_frequency_prior: bool) -> torch.Tensor:
        l, c, _ = observed.rates.shape
        device, dtype = observed.rates.device, observed.rates.dtype
        if not use_dna_frequency_prior:
            return torch.zeros((l, c - 1), device=device, dtype=dtype)
        means = []
        for tree in observed.candidate_trees:
            freq = tree.get("frequency_prior")
            if freq is None:
                means.append(torch.zeros(c - 1, device=device, dtype=dtype))
            else:
                values = torch.as_tensor(freq, device=device, dtype=dtype).clamp_min(1e-3)
                values = values / values.sum()
                means.append((values[1:] / values[0]).log().clamp(-6.0, 6.0))
        return torch.stack(means)

    @staticmethod
    def _equivalent_prior_groups(rates: torch.Tensor, total: torch.Tensor, prior_mean: torch.Tensor) -> list[list[int]]:
        covered = total.detach().cpu().gt(0).any(0)
        rate_values = rates.detach().cpu()[:, :, covered]
        prior_values = prior_mean.detach().cpu()
        groups: dict[bytes, list[int]] = {}
        for index in range(len(rates)):
            key = hashlib.sha256(
                rate_values[index].contiguous().numpy().tobytes()
                + prior_values[index].contiguous().numpy().tobytes()
            ).digest()
            groups.setdefault(key, []).append(index)
        return list(groups.values())

    @staticmethod
    def _shared_equivalent_scores(scores: torch.Tensor, groups: list[list[int]], weights: torch.Tensor) -> torch.Tensor:
        result = scores.clone()
        for group in groups:
            if len(group) > 1:
                idx = torch.as_tensor(group, device=scores.device, dtype=torch.long)
                w = weights[idx]
                denom = w.sum()
                avg = (w * scores[idx]).sum() / denom if float(denom) > 0 else scores[idx].mean()
                result[idx] = avg
        return result

    def _genetic_features(
        self, alt: torch.Tensor, total: torch.Tensor, rate: torch.Tensor, pi: torch.Tensor
    ) -> tuple[torch.Tensor, dict, torch.Tensor]:
        p = (pi @ rate).clamp(1e-5, 1.0 - 1e-5)
        design = (1.0 + self.concentration) / (total + self.concentration)
        if self.observation_model == "binomial":
            design = torch.ones_like(total)
        score = (alt - total * p) * design / (p * (1.0 - p) + 1e-6)
        contrast = rate - rate[:1]
        effective_n = total * design
        diagonal = (effective_n / (p * (1.0 - p) + 1e-6)) @ contrast.square().T
        compatibility = (score @ contrast.T) / (1.0 + diagonal).sqrt()
        compatibility = compatibility - compatibility.mean(-1, keepdim=True)
        compatibility = 3.0 * torch.tanh(compatibility / 3.0)
        kappa = self.concentration if self.observation_model == "beta_binomial" else 1e12
        with torch.no_grad():
            diagnostics = information_diagnostics(total.detach().cpu(), rate.detach().cpu(), pi.detach().cpu(), kappa)
            diagnostics = {k: v.to(device=pi.device) for k, v in diagnostics.items()}
            trace = diagnostics["matrix"].diagonal(dim1=-2, dim2=-1).sum(-1)
            diagnostics["observable_reliability"] = trace / (1.0 + trace)
            eigenvalue, eigenvector = torch.linalg.eigh(diagnostics["matrix"].detach().cpu())
            weak = (eigenvector * (1.0 / (1.0 + eigenvalue.clamp_min(0.0)))[:, None]) @ eigenvector.transpose(-1, -2)
            diagnostics["weak_projector"] = weak.to(device=pi.device, dtype=pi.dtype)
        variance = total * p * (1.0 - p) / design.clamp_min(1e-12)
        signed_residual = (alt - total * p) / (variance + 1e-6).sqrt()
        mask = total.gt(0)
        residual = (signed_residual.abs() * mask).sum(-1) / mask.sum(-1).clamp_min(1.0)
        return compatibility, diagnostics, residual

    @staticmethod
    def neighbor_genetic_message(
        compatibility: torch.Tensor, reliability: torch.Tensor, edge: torch.Tensor, weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, c = compatibility.shape
        destination, source = edge
        nonself = (destination != source).to(weights)
        weighted = weights * nonself
        gate = weighted * reliability[source]
        denominator = compatibility.new_zeros(n).index_add(0, destination, gate)
        message = compatibility.new_zeros(n, c).index_add(0, destination, gate[:, None] * compatibility[source])
        message = message / denominator.clamp_min(1e-6)[:, None]
        support = weighted.new_zeros(n).index_add(0, destination, weighted)
        neighbor_reliability = (
            weighted.new_zeros(n).index_add(0, destination, weighted * reliability[source]) / support.clamp_min(1e-6)
        )
        return message, neighbor_reliability

    @staticmethod
    def evidence_weight_proposal(dna_weights: torch.Tensor, evidence: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("Evidence temperature must be positive")
        positive = dna_weights > 0
        logits = (dna_weights.clamp_min(1e-30).log() + evidence.detach() / temperature).masked_fill(~positive, -torch.inf)
        return logits.softmax(0)

    def candidate_evidence(
        self,
        mu: torch.Tensor,
        logstd: torch.Tensor,
        alt: torch.Tensor,
        total: torch.Tensor,
        rates: torch.Tensor,
        prior_mean: torch.Tensor,
        clone_ids: list[str],
        samples: int,
        seed: int,
    ) -> torch.Tensor:
        noise = fixed_alr_noise(mu, clone_ids, samples, seed)
        with torch.no_grad():
            evidence = genetic_elbo(
                mu, logstd, alt, total, rates, prior_mean, self.prior_std,
                self.observation_model, self.concentration, noise=noise,
            )[0]
        return evidence.detach()

    def _elbo_gradient(self, alt, total, rate, mu, logstd, prior_mean, clone_ids, seed) -> torch.Tensor:
        with torch.enable_grad():
            m = mu.detach().clone().requires_grad_(True)
            noise = fixed_alr_noise(m.detach(), clone_ids, self.gradient_samples, seed)
            z = m[None] + logstd.detach().exp()[None] * noise
            pi = torch.cat([z.new_zeros(*z.shape[:-1], 1), z], -1).softmax(-1)
            ll = local_genetic_log_prob(alt[None], total[None], pi @ rate, self.observation_model, self.concentration).mean(0).sum()
            kl = 0.5 * ((m - prior_mean[None]).square() / (self.prior_std**2)).sum()
            (g,) = torch.autograd.grad(ll - kl, m)
        g = g.detach()
        return torch.sign(g) * torch.log1p(g.abs())

    def _spatial_update(
        self,
        h: torch.Tensor,
        edge: torch.Tensor,
        distance: torch.Tensor,
        current: torch.Tensor,
        pi: torch.Tensor,
        diagnostics: dict,
        residual: torch.Tensor,
        raw_expr_cos: torch.Tensor,
        raw_expr_dist: torch.Tensor,
        has_expr_edge: torch.Tensor,
        step: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        destination, source = edge
        matrix = diagnostics["matrix"].detach()
        weak = diagnostics["weak_projector"].detach()
        reliability = diagnostics["observable_reliability"].detach()
        contrast = pi.detach()[destination, 1:] - pi.detach()[source, 1:]
        left = torch.einsum("ek,ekl,el->e", contrast, matrix[destination], contrast).clamp_min(0.0)
        right = torch.einsum("ek,ekl,el->e", contrast, matrix[source], contrast).clamp_min(0.0)
        signal = (left * right).sqrt()
        confidence = signal / (1.0 + signal)
        difference = (pi.detach()[destination] - pi.detach()[source]).abs().sum(-1) / 2.0
        boundary = difference * confidence
        complement = torch.einsum("ekl,elk->e", weak[destination], matrix[source]).clamp_min(0.0)
        complement = complement / (1.0 + complement)
        expr_distance = (h[destination] - h[source]).square().mean(-1)
        residual = residual.detach().clamp(0.0, 10.0)
        scalar = torch.stack(
            [
                distance,
                reliability[destination],
                reliability[source],
                complement,
                residual[destination],
                residual[source],
                (residual[destination] - residual[source]).abs(),
                boundary,
                difference,
                expr_distance,
                raw_expr_cos,
                raw_expr_dist,
                has_expr_edge,
            ],
            dim=-1,
        )
        features = torch.cat([h[destination], h[source], scalar], dim=-1)
        hidden = F.gelu(self.spatial_controller[0](features))
        delta = (hidden * self.spatial_controller[2].weight).sum(-1) + self.spatial_controller[2].bias.squeeze(0)
        logits = -distance.square() + delta - 1.5 * boundary + 0.5 * complement
        target = row_stochastic_with_self(edge_softmax(logits, destination, len(h)), edge, len(h))
        updated = row_stochastic_with_self((1.0 - step) * current + step * target, edge, len(h))
        return updated, boundary, complement

    def _prepare_expression(
        self,
        obs: SpatialObserved,
        edge: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        seed: int,
        force_drop_expression: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        n = int(obs.coords.shape[0])
        m = int(obs.allele_total.shape[1])
        if obs.cached_expr_pca is not None and obs.cached_expr_scalars is not None and obs.cached_locus_expr is not None:
            expr_pca = obs.cached_expr_pca.to(device=device, dtype=dtype)
            expr_scalars = obs.cached_expr_scalars.to(device=device, dtype=dtype)
            locus_expr = obs.cached_locus_expr.to(device=device, dtype=dtype)
        else:
            p_cpu, s_cpu, l_cpu = compute_universal_expression_features(
                obs.X_counts, obs.variant_gene_index, n, m, pca_dim=self.pca_dim, max_hvg=self.max_hvg
            )
            expr_pca = p_cpu.to(device=device, dtype=dtype)
            expr_scalars = s_cpu.to(device=device, dtype=dtype)
            locus_expr = l_cpu.to(device=device, dtype=dtype)

        has_expr = float(expr_scalars[:, 3].max().item()) if n > 0 else 0.0
        drop = bool(force_drop_expression)
        if self.training and has_expr > 0.5:
            gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1315423911 + 17) % (2**63 - 1))
            if self.expression_dropout > 0.0 and float(torch.rand((), generator=gen).item()) < self.expression_dropout:
                drop = True
            else:
                signs = (torch.randint(0, 2, (self.pca_dim,), generator=gen, dtype=torch.int64) * 2 - 1).to(
                    device=device, dtype=dtype
                )
                expr_pca = expr_pca * signs[None, :]

        if drop or has_expr <= 0.5:
            expr_pca = torch.zeros_like(expr_pca)
            expr_scalars = torch.zeros_like(expr_scalars)
            locus_expr = torch.zeros_like(locus_expr)
            has_expr = 0.0

        dest, src = edge
        if has_expr > 0.5:
            normed = F.normalize(expr_pca, p=2, dim=-1, eps=1e-6)
            raw_cos = (normed[dest] * normed[src]).sum(-1).clamp(-1.0, 1.0)
            raw_dist = (expr_pca[dest] - expr_pca[src]).square().mean(-1).clamp(0.0, 10.0)
            has_edge = torch.ones_like(raw_cos)
        else:
            raw_cos = expr_pca.new_zeros(len(dest))
            raw_dist = expr_pca.new_zeros(len(dest))
            has_edge = expr_pca.new_zeros(len(dest))

        expr_input = torch.cat([expr_pca, expr_scalars], dim=-1)
        return expr_input, expr_pca, locus_expr, raw_cos, raw_dist, has_edge, has_expr

    def forward(
        self,
        observed: SpatialObserved,
        rounds: int = 24,
        samples: int = 8,
        seed: int = 42,
        spatial_feedback: bool = True,
        tree_feedback: bool = True,
        spatial_enabled: bool = True,
        guided: bool = True,
        identifiability_enabled: bool = True,
        spatial_step: float = 0.3,
        tree_step: float = 0.5,
        spatial_update_limit: Optional[int] = None,
        use_dna_frequency_prior: bool = True,
        attention_guided: Optional[bool] = None,
        neighbor_genetic: bool = True,
        deterministic_feedback: bool = True,
        evidence_samples: int = 32,
        evidence_seed_offset: int = 7000003,
        evidence_temperature: float = 1.0,
        prevalidated: bool = False,
        spatial_support=None,
        convergence_tolerance=None,
        min_rounds: int = 2,
        composition_step: float = 0.3,
        grad_rounds: int = 2,
        force_drop_expression: bool = False,
        **ignored_kwargs,
    ) -> dict:
        obs = observed if prevalidated else observed.validate()
        common = dict(
            prevalidated=True,
            spatial_support=spatial_support,
            composition_step=composition_step,
            spatial_feedback=spatial_feedback,
            tree_feedback=tree_feedback,
            spatial_enabled=spatial_enabled,
            guided=guided,
            identifiability_enabled=identifiability_enabled,
            spatial_step=spatial_step,
            tree_step=tree_step,
            spatial_update_limit=spatial_update_limit,
            use_dna_frequency_prior=use_dna_frequency_prior,
            attention_guided=attention_guided,
            neighbor_genetic=neighbor_genetic,
            deterministic_feedback=deterministic_feedback,
            evidence_samples=evidence_samples,
            evidence_seed_offset=evidence_seed_offset,
            evidence_temperature=evidence_temperature,
            force_drop_expression=force_drop_expression,
        )
        if convergence_tolerance is None:
            return self._loop(obs, rounds, samples, seed, **common)
        if not isinstance(convergence_tolerance, dict):
            convergence_tolerance = {k: float(convergence_tolerance) for k in ("composition", "graph", "tree")}
        slim = lambda rows: [{k: v for k, v in row.items() if k in self.TRACE_KEYS} for row in rows]
        if not (self.training and torch.is_grad_enabled()):
            out = self._loop(
                obs, rounds, samples, seed, convergence_tolerance=convergence_tolerance, min_rounds=int(min_rounds), **common
            )
            out["history"] = slim(out["history"][:-1]) + out["history"][-1:]
            out["search_passes"] = out["inference_passes"]
            out["gradient_passes"] = 0
            return out

        self.eval()
        try:
            with torch.no_grad():
                drop_flag = bool(force_drop_expression)
                if not drop_flag and self.expression_dropout > 0.0:
                    gen = torch.Generator(device="cpu").manual_seed((int(seed) * 1315423911 + 17) % (2**63 - 1))
                    if float(torch.rand((), generator=gen).item()) < self.expression_dropout:
                        drop_flag = True
                search_common = dict(common, force_drop_expression=drop_flag)
                search = self._loop(
                    obs, rounds, samples, seed, convergence_tolerance=convergence_tolerance, min_rounds=int(min_rounds), **search_common
                )
        finally:
            self.train()
        grad_common = dict(common, force_drop_expression=drop_flag)
        out = self._loop(obs, int(grad_rounds), samples, seed, initial_state=search["final_state"], **grad_common)
        out["history"] = slim(search["history"]) + out["history"]
        out.update(
            search_passes=search["inference_passes"],
            converged=search["converged"],
            convergence_residuals=search["convergence_residuals"],
            convergence_tolerance=convergence_tolerance,
            max_passes=search["max_passes"],
            gradient_passes=int(grad_rounds),
        )
        return out

    def _loop(
        self,
        obs: SpatialObserved,
        rounds: int = 4,
        samples: int = 8,
        seed: int = 42,
        spatial_feedback: bool = True,
        tree_feedback: bool = True,
        spatial_enabled: bool = True,
        guided: bool = True,
        identifiability_enabled: bool = True,
        spatial_step: float = 0.3,
        tree_step: float = 0.5,
        spatial_update_limit: Optional[int] = None,
        use_dna_frequency_prior: bool = True,
        attention_guided: Optional[bool] = None,
        prevalidated: bool = False,
        spatial_support=None,
        neighbor_genetic: bool = True,
        deterministic_feedback: bool = True,
        evidence_samples: int = 32,
        evidence_seed_offset: int = 7000003,
        evidence_temperature: float = 1.0,
        convergence_tolerance=None,
        min_rounds: int = 2,
        composition_step: float = 0.3,
        initial_state=None,
        force_drop_expression: bool = False,
    ) -> dict:
        device = self._anchor.device
        dtype = self._anchor.dtype
        obs = obs.to(device, dtype)
        coords, total, alt = obs.coords, obs.allele_total, obs.allele_alt
        n = int(coords.shape[0])
        l, c, _ = obs.rates.shape
        rates = self.error_rate + (1.0 - 2.0 * self.error_rate) * obs.rates

        if spatial_enabled:
            edge, distance = (
                candidate_graph(coords, self.neighbors, obs.section_ids.detach().cpu().numpy())
                if spatial_support is None
                else spatial_support
            )
            edge = edge.to(device=device)
            distance = distance.to(device=device, dtype=dtype)
        else:
            ids = torch.arange(n, device=device)
            edge = torch.stack([ids, ids])
            distance = coords.new_zeros(n)

        expr_input, expr_pca, locus_expr, raw_cos, raw_dist, has_expr_edge, has_expr = self._prepare_expression(
            obs, edge, device, dtype, seed, force_drop_expression=force_drop_expression
        )
        he = self.expression(expr_input)

        reference_weights = row_stochastic_with_self(edge_softmax(-distance.square(), edge[0], n), edge, n)
        weights = reference_weights
        dna_weights = obs.candidate_weights
        omega = dna_weights
        positive_prior = dna_weights > 0
        original_log_weights = dna_weights.clamp_min(1e-30).log()
        prior_mean = self._candidate_prior(obs, use_dna_frequency_prior)
        groups = self._equivalent_prior_groups(rates, total, prior_mean)
        initial = (
            torch.cat([prior_mean.new_zeros(l, 1), prior_mean], -1).softmax(-1)
            if use_dna_frequency_prior
            else rates.new_full((l, c), 1.0 / c)
        )
        previous = initial[:, None].expand(l, n, c)
        features = [self._genetic_features(alt, total, rates[j], previous[j].detach()) for j in range(l)]

        passes = max(1, int(rounds))
        history = []
        round_means = []
        spatial_updates = tree_updates = 0
        if initial_state is not None:
            previous = initial_state["composition"].to(device=device, dtype=dtype).detach()
            weights = initial_state["graph_weights"].to(device=device, dtype=dtype).detach()
            omega = initial_state["candidate_weights"].to(device=device, dtype=dtype).detach()
            features = [self._genetic_features(alt, total, rates[j], previous[j]) for j in range(l)]

        adaptive = convergence_tolerance is not None
        r_mu = [prior_mean[j][None].expand(n, c - 1).detach() for j in range(l)]
        r_logstd = [prior_mean.new_full((n, c - 1), -0.5) for _ in range(l)]
        r_grad = [
            self._elbo_gradient(alt, total, rates[j], r_mu[j], r_logstd[j], prior_mean[j], obs.clone_ids, seed + 500009)
            for j in range(l)
        ]
        converged = False
        residuals = None
        denominator = total.gt(0).sum().clamp_min(1.0).to(dtype)
        has_genetic = bool(total.sum() > 0)

        for iteration in range(passes):
            hs = he
            for layer in self.spatial:
                hs = layer(hs, edge, weights)
            hes, _ = self.structure_attention(he, hs, edge, weights)
            tokens = self.tree(obs, omega, locus_expr)

            conditional_draws, means, locations, mus, logstds, likelihoods, kls = [], [], [], [], [], [], []
            fixed_evidence = []
            for j in range(l):
                compatibility, diagnostic, _ = features[j]
                reliability = (
                    diagnostic["observable_reliability"]
                    if identifiability_enabled
                    else torch.ones_like(diagnostic["observable_reliability"])
                )
                bias = compatibility if guided else torch.zeros_like(compatibility)
                attn_bias = bias if (guided if attention_guided is None else attention_guided) else torch.zeros_like(bias)
                context, _ = self.genotype_attention(hes, tokens[j], attn_bias, reliability)
                token = tokens[j]
                relative = token - token[:1]
                if neighbor_genetic and spatial_enabled:
                    neighbor, neighbor_rel = self.neighbor_genetic_message(
                        compatibility, diagnostic["observable_reliability"], edge, weights
                    )
                else:
                    neighbor = torch.zeros_like(compatibility)
                    neighbor_rel = torch.zeros_like(reliability)
                expanded = torch.cat(
                    [
                        hes[:, None].expand(n, c, -1),
                        context[:, None].expand(n, c, -1),
                        token[None].expand(n, c, -1),
                        relative[None].expand(n, c, -1),
                        bias[..., None],
                        reliability[:, None, None].expand(n, c, 1),
                        (total.sum(-1).log1p() / 10.0)[:, None, None].expand(n, c, 1),
                        (obs.n_est.log1p() / 5.0)[:, None, None].expand(n, c, 1),
                        neighbor[..., None],
                        neighbor_rel[:, None, None].expand(n, c, 1),
                    ],
                    dim=-1,
                )
                parameters = self.unmixing(expanded)
                mu = (
                    prior_mean[j][None]
                    + parameters[:, 1:, 0]
                    + F.softplus(self.compatibility_scale) * (bias[:, 1:] - bias[:, :1])
                    + self.neighbor_scale * (neighbor[:, 1:] - neighbor[:, :1])
                ).clamp(-9.0, 9.0)
                pad = lambda x: torch.cat([x.new_zeros(n, 1), x], -1)[..., None]
                correction = self.refine(
                    torch.cat([expanded, pad(r_grad[j]), pad(r_mu[j] - prior_mean[j][None]), pad(r_logstd[j])], -1)
                )[..., 0]
                mu = (mu + correction[:, 1:] - correction[:, :1]).clamp(-9.0, 9.0)
                logstd = (parameters[:, 1:, 1] - 0.5).clamp(-3.5, 1.0)
                draws = independent_alr_samples(mu, logstd, obs.clone_ids, samples, seed + 100003 * iteration)
                probability = draws @ rates[j]
                lp = local_genetic_log_prob(alt[None], total[None], probability, self.observation_model, self.concentration)
                ll = lp.mean(0).sum()
                kl = 0.5 * (
                    (logstd.exp().square() + (mu - prior_mean[j][None]).square()) / (self.prior_std**2)
                    - 1.0
                    + 2.0 * (math.log(self.prior_std) - logstd)
                ).sum()
                evidence = self.candidate_evidence(
                    mu, logstd, alt, total, rates[j], prior_mean[j], obs.clone_ids, evidence_samples, seed + evidence_seed_offset
                )
                location = torch.cat([mu.new_zeros(n, 1), mu], -1).softmax(-1)
                conditional_draws.append(draws)
                means.append(draws.mean(0))
                locations.append(location)
                mus.append(mu)
                logstds.append(logstd)
                likelihoods.append(ll)
                kls.append(kl)
                fixed_evidence.append(evidence)

            draws = torch.stack(conditional_draws)
            conditional_mean = torch.stack(means)
            conditional_location = torch.stack(locations)
            mu = torch.stack(mus)
            logstd = torch.stack(logstds)
            likelihood = torch.stack(likelihoods)
            kl = torch.stack(kls)
            raw_evidence = likelihood - kl
            evidence = self._shared_equivalent_scores(raw_evidence, groups, dna_weights)
            raw_fixed_evidence = torch.stack(fixed_evidence)
            tree_evidence = (
                self._shared_equivalent_scores(raw_fixed_evidence, groups, dna_weights)
                if has_genetic
                else torch.zeros_like(raw_fixed_evidence)
            )
            mean = (omega[:, None, None] * conditional_mean).sum(0)
            round_means.append(mean)
            feedback_components = conditional_location if deterministic_feedback else conditional_mean
            feedback_location = (omega[:, None, None] * feedback_components).sum(0)
            current_features = [self._genetic_features(alt, total, rates[j], feedback_components[j].detach()) for j in range(l)]
            diagnostics = {k: torch.stack([item[1][k] for item in current_features]) for k in current_features[0][1]}
            mixed = {k: (omega.reshape(l, *([1] * (v.ndim - 1))) * v.to(dtype)).sum(0) for k, v in diagnostics.items()}
            current_residual = torch.stack([item[2] for item in current_features])
            residual = (omega[:, None] * current_residual).sum(0)
            proposal, boundary, complement = self._spatial_update(
                hes, edge, distance, weights, feedback_location, mixed, residual, raw_cos, raw_dist, has_expr_edge, spatial_step
            )
            target = self.evidence_weight_proposal(dna_weights, tree_evidence, evidence_temperature) if has_genetic else dna_weights
            proposal_omega = (1.0 - tree_step) * omega + tree_step * target

            spatial_active = bool(
                spatial_feedback and spatial_enabled and (spatial_update_limit is None or spatial_updates < spatial_update_limit)
            )
            with torch.no_grad():
                residuals = dict(
                    composition=float((feedback_components.detach() - previous.detach()).abs().mean()),
                    graph=float((proposal.detach() - weights.detach()).abs().sum() / (2 * n * spatial_step))
                    if spatial_active and spatial_step > 0
                    else 0.0,
                    tree=float(0.5 * (target.detach() - omega.detach()).abs().sum()) if tree_feedback else 0.0,
                )
            history.append(
                dict(
                    iteration=iteration,
                    sampling_seed=seed + 100003 * iteration,
                    graph_weights=weights.detach().clone(),
                    candidate_weights=omega.detach().clone(),
                    spatial_updates_consumed=spatial_updates,
                    tree_updates_consumed=tree_updates,
                    mean=mean.detach().clone(),
                    graph_delta=coords.new_tensor(0.0) if not history else (weights.detach() - history[-1]["graph_weights"]).norm(),
                    tree_delta=coords.new_tensor(0.0) if not history else (omega.detach() - history[-1]["candidate_weights"]).norm(),
                    omega_max=omega.detach().max(),
                    omega_entropy=-(omega.detach() * omega.detach().clamp_min(1e-30).log()).sum(),
                    residual_composition=residuals["composition"],
                    residual_graph=residuals["graph"],
                    residual_tree=residuals["tree"],
                )
            )
            converged = bool(adaptive and iteration + 1 >= min_rounds and all(residuals[k] < convergence_tolerance[k] for k in residuals))
            if iteration + 1 < passes and not converged:
                r_mu = [mu[j].detach() for j in range(l)]
                r_logstd = [logstd[j].detach() for j in range(l)]
                r_grad = [
                    self._elbo_gradient(
                        alt, total, rates[j], r_mu[j], r_logstd[j], prior_mean[j], obs.clone_ids, seed + 500009 + 100003 * (iteration + 1)
                    )
                    for j in range(l)
                ]
                if spatial_active:
                    weights = proposal
                    spatial_updates += 1
                if tree_feedback:
                    omega = proposal_omega
                    tree_updates += 1
                if composition_step >= 1.0:
                    previous = feedback_components.detach()
                    features = current_features
                else:
                    previous = (1.0 - composition_step) * previous.detach() + composition_step * feedback_components.detach()
                    features = [self._genetic_features(alt, total, rates[j], previous[j]) for j in range(l)]
            if converged:
                break

        executed = iteration + 1
        generator = torch.Generator(device="cpu").manual_seed(seed + 991)
        choices = torch.multinomial(omega.detach().cpu(), samples, replacement=True, generator=generator).to(device)
        sample_ids = torch.arange(samples, device=device)
        mixture_draws = draws[choices, sample_ids]
        rna_draws = torch.stack([draws[j] @ rates[j] for j in range(l)])
        tree_kl = (omega[positive_prior] * (omega[positive_prior].clamp_min(1e-30).log() - original_log_weights[positive_prior])).sum()
        variational_loss = (-(omega * evidence).sum() + tree_kl) / denominator

        if has_expr > 0.5:
            expr_recon = self.pca_decoder(hes)
            expression_loss = F.mse_loss(expr_recon, expr_pca)
        else:
            expression_loss = coords.new_tensor(0.0)

        destination, source = edge
        left = mean[destination].clamp_min(1e-8)
        right = mean[source].clamp_min(1e-8)
        mid = (left + right) / 2.0
        js = 0.5 * ((left * (left / mid).log()).sum(-1) + (right * (right / mid).log()).sum(-1))

        return dict(
            mean=mean,
            clone_mean=mean,
            conditional_mean=conditional_mean,
            conditional_draws=draws,
            draws=draws,
            mixture_draws=mixture_draws,
            mu=mu,
            logstd=logstd,
            candidate_weights=omega,
            conditional_log_likelihood=likelihood,
            conditional_kl=kl,
            conditional_evidence=evidence,
            conditional_prior_mean=prior_mean,
            current_residual=current_residual,
            conditional_location=conditional_location,
            feedback_location=feedback_location,
            variational_loss=variational_loss,
            genetic_nll=-(omega * likelihood).sum() / denominator,
            expression_nll=expression_loss,
            spatial_loss=(reference_weights * js).sum() / n,
            probability=(omega[:, None, None] * (conditional_mean @ rates)).sum(0),
            rna_probability=(omega[:, None, None] * (conditional_mean @ rates)).sum(0),
            probability_draws=rna_draws[choices, sample_ids],
            graph_edges=edge,
            graph_weights=weights,
            reference_graph_weights=reference_weights,
            diagnostics=diagnostics,
            history=history,
            round_means=round_means,
            requested_rounds=int(rounds),
            inference_passes=executed,
            state_updates=executed - 1,
            max_passes=passes,
            converged=converged,
            convergence_tolerance=convergence_tolerance,
            convergence_residuals=residuals,
            composition_step=composition_step,
            final_state=dict(composition=previous.detach(), graph_weights=weights.detach(), candidate_weights=omega.detach()),
            spatial_state_updates=spatial_updates,
            tree_state_updates=tree_updates,
            has_expression=bool(has_expr > 0.5),
            version="SCULPT-1.0",
        )


def refine_posterior_ase(
    model: SCULPTModel,
    observed: SpatialObserved,
    base_output: dict,
    steps: int = 120,
    lr: float = 0.08,
    samples: int = 128,
    mc_samples: int = 16,
    anchor_weight: float = 0.25,
    spatial_weight: float = 1.5,
    ase_prior_std: float = 1.5,
    seed: int = 42,
) -> dict:
    """Observation-only variational ELBO refinement with biophysical locus-level
    Allele-Specific Expression (ASE) calibration strictly on observed fit reads:
        g_rna = (gamma_m * g) / (gamma_m * g + (1 - g)),  gamma_m = exp(delta_m)
        p     = eps + (1 - 2*eps) * g_rna
    Preserves exact diploid normal boundary g = 0 => p = eps without seeing held-out reads.
    """
    device = model._anchor.device
    dtype = model._anchor.dtype
    obs = observed.to(device, dtype)
    alt, total = obs.allele_alt, obs.allele_total
    raw_rates = obs.rates.clamp(0.0, 1.0)
    eps = float(model.error_rate)
    l, _, m = raw_rates.shape
    n = int(obs.coords.shape[0])
    edge = base_output["graph_edges"].to(device)
    W = base_output["graph_weights"].to(device, dtype).detach()
    mu0 = base_output["mu"].to(device, dtype).detach()
    logstd0 = base_output["logstd"].to(device, dtype).detach()
    prior_mean = base_output["conditional_prior_mean"].to(device, dtype).detach()
    dna_weights = obs.candidate_weights.detach()
    dest, src = edge

    def _ase_prob(pi_draws: torch.Tensor, rate_j: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        g = (pi_draws @ rate_j).clamp(0.0, 1.0)
        gamma = delta.clamp(-4.0, 4.0).exp()
        shape = [1] * (g.ndim - 1) + [m]
        gm = gamma.view(*shape)
        g_rna = (gm * g) / (gm * g + (1.0 - g)).clamp_min(1e-8)
        return (eps + (1.0 - 2.0 * eps) * g_rna).clamp(1e-6, 1.0 - 1e-6)

    ref_means, ref_probs, ref_elbos, ref_deltas = [], [], [], []
    with torch.enable_grad():
        for j in range(l):
            noise = fixed_alr_noise(mu0[j], obs.clone_ids, mc_samples, seed + 600009 + j)
            loc = mu0[j].clone().requires_grad_(True)
            lsc = logstd0[j].clone().requires_grad_(True)
            delta = torch.zeros(m, device=device, dtype=dtype, requires_grad=True)
            opt = torch.optim.Adam([loc, lsc, delta], lr=lr)
            best_obj = -float("inf")
            best_loc = loc.detach().clone()
            best_lsc = lsc.detach().clone()
            best_delta = delta.detach().clone()

            for _ in range(int(steps)):
                opt.zero_grad(set_to_none=True)
                z = loc[None] + lsc.exp()[None] * noise
                pi_s = torch.cat([z.new_zeros(z.shape[0], n, 1), z], dim=-1).softmax(dim=-1)
                prob_s = _ase_prob(pi_s, raw_rates[j], delta)
                ll = local_genetic_log_prob(alt[None], total[None], prob_s, model.observation_model, model.concentration).mean(0).sum()
                kl = 0.5 * (
                    (lsc.exp().square() + (loc - prior_mean[j][None]).square()) / (model.prior_std**2)
                    - 1.0
                    + 2.0 * (math.log(model.prior_std) - lsc)
                ).sum()
                anchor = 0.5 * ((loc - mu0[j]).square() / (logstd0[j].exp().square().clamp_min(0.05))).sum()
                pi_loc = torch.cat([loc.new_zeros(n, 1), loc], -1).softmax(-1)
                left = pi_loc[dest].clamp_min(1e-8)
                right = pi_loc[src].clamp_min(1e-8)
                mid = 0.5 * (left + right)
                js = 0.5 * ((left * (left / mid).log()).sum(-1) + (right * (right / mid).log()).sum(-1))
                spatial_pen = (W * js).sum()
                ase_pen = 0.5 * (delta / ase_prior_std).square().sum()

                obj = ll - 0.1 * kl - anchor_weight * anchor - spatial_weight * spatial_pen - ase_pen
                (-obj).backward()
                opt.step()
                with torch.no_grad():
                    loc.clamp_(-10.0, 10.0)
                    lsc.clamp_(-4.0, 1.5)
                    delta.clamp_(-4.0, 4.0)
                    val = float(obj.item())
                    if math.isfinite(val) and val > best_obj:
                        best_obj = val
                        best_loc = loc.detach().clone()
                        best_lsc = lsc.detach().clone()
                        best_delta = delta.detach().clone()

            with torch.no_grad():
                draws_j = independent_alr_samples(best_loc, best_lsc, obs.clone_ids, samples, seed + 888 + j)
                mean_j = draws_j.mean(0)
                prob_j = _ase_prob(draws_j, raw_rates[j], best_delta).mean(0)
                ev_ll = local_genetic_log_prob(
                    alt[None], total[None], _ase_prob(draws_j[:32], raw_rates[j], best_delta), model.observation_model, model.concentration
                ).mean(0).sum()
                ev_kl = 0.5 * (
                    (best_lsc.exp().square() + (best_loc - prior_mean[j][None]).square()) / (model.prior_std**2)
                    - 1.0
                    + 2.0 * (math.log(model.prior_std) - best_lsc)
                ).sum()
                ref_means.append(mean_j)
                ref_probs.append(prob_j)
                ref_elbos.append(ev_ll - ev_kl)
                ref_deltas.append(best_delta)

    with torch.no_grad():
        means_t = torch.stack(ref_means)
        probs_t = torch.stack(ref_probs)
        ev_t = torch.stack(ref_elbos)
        rates_err = eps + (1.0 - 2.0 * eps) * raw_rates
        groups = model._equivalent_prior_groups(rates_err, total, prior_mean)
        shared_ev = model._shared_equivalent_scores(ev_t, groups, dna_weights)
        omega = model.evidence_weight_proposal(dna_weights, shared_ev, 1.0) if float(total.sum()) > 0 else dna_weights
        mean = (omega[:, None, None] * means_t).sum(0)
        prob = (omega[:, None, None] * probs_t).sum(0)
        delta_bar = (omega[:, None] * torch.stack(ref_deltas)).sum(0)
    return dict(mean=mean, probability=prob, candidate_weights=omega, ase_log_gamma=delta_bar, truth_used=False)
