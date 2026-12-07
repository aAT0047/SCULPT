"""Spatial graph construction, GAT, cross-attention, and permutation-invariant tree encoders."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from .data import SpatialObserved


def edge_softmax(logits: torch.Tensor, destinations: torch.Tensor, n: int) -> torch.Tensor:
    """Segment softmax strictly over existing directed edge support."""
    values = logits.clamp(-25.0, 25.0).exp()
    denominator = values.new_zeros((n, *values.shape[1:])).index_add(0, destinations, values)
    return values / denominator[destinations].clamp_min(1e-15)


def row_stochastic_with_self(
    weights: torch.Tensor, edge: torch.Tensor, n: int, self_mass: float = 0.05
) -> torch.Tensor:
    weights = weights / weights.new_zeros(n).index_add(0, edge[0], weights)[edge[0]].clamp_min(1e-15)
    return (1.0 - self_mass) * weights + self_mass * (edge[0] == edge[1]).to(weights.dtype)


def candidate_graph(coords: torch.Tensor, neighbors: int = 24, groups=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Build within-section directed k-NN spatial graph with guaranteed self-loops."""
    xy = coords.detach().cpu().numpy()
    groups = np.zeros(len(xy), dtype=int) if groups is None else np.asarray(groups)
    edges, distances = [], []
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        k = min(neighbors + 1, len(ids))
        d, ix = cKDTree(xy[ids]).query(xy[ids], k=k)
        d, ix = np.asarray(d).reshape(len(ids), k), np.asarray(ix).reshape(len(ids), k)
        edges.append(np.stack([np.repeat(ids, k), ids[ix.ravel()]]))
        distances.append(d.ravel())
    edge = torch.as_tensor(np.concatenate(edges, axis=1), device=coords.device, dtype=torch.long)
    distance = torch.as_tensor(np.concatenate(distances), device=coords.device, dtype=coords.dtype)
    scale = distance[distance > 0].median().clamp_min(1e-4) if (distance > 0).any() else distance.new_tensor(1.0)
    return edge, distance / scale


def ancestry_matrix(tree: dict, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized ancestor adjacency operator over C = K + 1 clones."""
    if tree.get("phylo_edges") is not None:
        if tree.get("parents") is not None:
            raise ValueError("Specify either `parents` or `phylo_edges`, not both")
        tips = tree.get("tip_nodes")
        edges = tree["phylo_edges"]
        if tips is None or len(tips) != k or len(set(tips)) != k:
            raise ValueError("Full phylogeny requires unique aligned tip nodes")
        parent = {}
        nodes = set()
        for p, c in edges:
            if c in parent or p == c:
                raise ValueError("Invalid phylogeny edge list")
            parent[c] = p
            nodes.update([p, c])
        if not set(tips) <= nodes or len(nodes) != len(edges) + 1:
            raise ValueError("Disconnected or missing phylogeny nodes")
        roots = nodes - set(parent)
        if len(roots) != 1:
            raise ValueError("Full phylogeny must have one root")
        ancestors = []
        for tip in tips:
            seen = {tip}
            node = tip
            while node in parent:
                node = parent[node]
                if node in seen:
                    raise ValueError("Cyclic phylogeny")
                seen.add(node)
            ancestors.append(seen)
        a = torch.zeros(k, k, device=device, dtype=dtype)
        for i, anc in enumerate(ancestors):
            for node in anc:
                descendants = [j for j, other in enumerate(ancestors) if node in other]
                a[i, descendants] += 1.0 / (len(anc) * len(descendants))
        return a

    parents = tree.get("parents")
    a = torch.eye(k, device=device, dtype=dtype)
    if parents is None:
        return a
    if len(parents) != k:
        raise ValueError("Tree parent count does not match C clones")
    for node in range(k):
        p = parents[node]
        visited = {node}
        while p >= 0:
            if p in visited or p >= k:
                raise ValueError("Invalid/cyclic candidate tree")
            visited.add(p)
            a[node, p] = 1.0
            p = parents[p]
    return a / a.sum(-1, keepdim=True)


class GraphAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.width = hidden // heads
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.left = nn.Parameter(torch.empty(heads, self.width))
        self.right = nn.Parameter(torch.empty(heads, self.width))
        nn.init.xavier_uniform_(self.left)
        nn.init.xavier_uniform_(self.right)
        self.output = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        destination, source = edge
        value = self.value(h).reshape(len(h), self.heads, self.width)
        score = F.leaky_relu((value[destination] * self.left).sum(-1) + (value[source] * self.right).sum(-1), 0.2)
        score = score + weights.clamp_min(1e-12).log()[:, None]
        attention = edge_softmax(score, destination, len(h))
        aggregate = value.new_zeros(value.shape).index_add(
            0, destination, attention[..., None] * value[source]
        ).reshape(len(h), -1)
        return self.norm(h + self.dropout(F.gelu(self.output(aggregate))))


class StructureCrossAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.width = hidden // heads
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, expression: torch.Tensor, spatial: torch.Tensor, edge: torch.Tensor, weights: torch.Tensor):
        destination, source = edge
        query = self.query(expression).reshape(len(expression), self.heads, self.width)
        key = self.key(spatial).reshape(len(spatial), self.heads, self.width)
        value = self.value(spatial).reshape(len(spatial), self.heads, self.width)
        logits = (query[destination] * key[source]).sum(-1) / math.sqrt(self.width)
        logits = logits + weights.clamp_min(1e-12).log()[:, None]
        attention = edge_softmax(logits, destination, len(expression))
        aggregate = value.new_zeros(value.shape).index_add(
            0, destination, attention[..., None] * value[source]
        ).reshape(len(expression), -1)
        return self.norm(expression + self.dropout(self.output(aggregate))), attention


class GenotypeCrossAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.width = hidden // heads
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, hidden)
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, tokens: torch.Tensor, compatibility: torch.Tensor, reliability: torch.Tensor
    ):
        query = self.query(h).reshape(len(h), self.heads, self.width)
        key = self.key(tokens).reshape(len(tokens), self.heads, self.width)
        value = self.value(tokens).reshape(len(tokens), self.heads, self.width)
        logits = torch.einsum("nhd,chd->nhc", query, key) / math.sqrt(self.width)
        logits = logits + F.softplus(self.scale) * (0.25 + 0.75 * reliability[:, None, None]) * compatibility[:, None]
        attention = logits.softmax(-1)
        context = torch.einsum("nhc,chd->nhd", attention, value).reshape(len(h), -1)
        return self.norm(h + self.dropout(self.output(context))), attention


class UniversalTreeSetEncoder(nn.Module):
    """Permutation-invariant, gene-vocabulary-agnostic phylogenetic candidate tree encoder."""

    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.locus = nn.Sequential(nn.Linear(12, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.parent_messages = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)])
        self.child_messages = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.context = nn.Linear(hidden, hidden, bias=False)
        self.final_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, observed: SpatialObserved, omega: torch.Tensor, locus_expr: torch.Tensor) -> torch.Tensor:
        q = observed.rates
        l, c, m = q.shape
        pooled_total = observed.bulk_total.sum(0)
        pooled_vaf = observed.bulk_alt.sum(0) / pooled_total.clamp_min(1.0)
        uncertainty = (pooled_vaf * (1.0 - pooled_vaf) / pooled_total.clamp_min(1.0)).sqrt()
        normal = q.new_zeros((l, c, m))
        normal[:, 0] = 1.0
        burden = observed.genotypes.mean(1)[:, None].expand_as(q)

        st_total = observed.allele_total.sum(0)
        st_alt = observed.allele_alt.sum(0)
        st_log_cov = st_total.log1p() / 5.0
        st_vaf = torch.where(st_total > 0, st_alt / st_total.clamp_min(1.0), torch.zeros_like(st_alt))
        st_spot_frac = observed.allele_total.gt(0).to(q.dtype).mean(0)

        base = torch.stack(
            [
                q,
                observed.genotypes,
                normal,
                burden,
                pooled_vaf[None, None].expand_as(q),
                uncertainty[None, None].expand_as(q),
                st_log_cov[None, None].expand_as(q),
                st_vaf[None, None].expand_as(q),
                st_spot_frac[None, None].expand_as(q),
            ],
            dim=-1,
        )
        lex = locus_expr[None, None].expand(l, c, m, 3)
        tokens = self.locus(torch.cat([base, lex], dim=-1)).mean(2)

        all_tokens = []
        for values, tree in zip(tokens, observed.candidate_trees):
            if tree.get("parents") is not None:
                parent = ancestry_matrix({"parents": tree["parents"]}, c, q.device, q.dtype)
            elif tree.get("parents_with_normal") is not None:
                parent = ancestry_matrix({"parents": tree["parents_with_normal"]}, c, q.device, q.dtype)
            elif tree.get("phylo_edges") is not None:
                parent = ancestry_matrix(tree, c, q.device, q.dtype)
            else:
                parent = q.new_zeros((c, c))
            child = parent.T / parent.T.sum(-1, keepdim=True).clamp_min(1e-12)
            for p_lin, ch_lin, norm in zip(self.parent_messages, self.child_messages, self.norms):
                values = norm(values + self.dropout(F.gelu(p_lin(parent @ values) + ch_lin(child @ values))))
            all_tokens.append(values)
        tokens = torch.stack(all_tokens)
        shared = (omega[:, None, None] * tokens).sum(0)
        return self.final_norm(tokens + self.context(shared)[None])
