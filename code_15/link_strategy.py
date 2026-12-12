import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LinkPredictor(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super(LinkPredictor, self).__init__()
        self.lin1 = nn.Linear(in_channels * 2, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, 1)

    def forward(self, x_i, x_j):
        x = torch.cat([x_i, x_j], dim=-1)
        x = self.lin1(x)
        x = F.relu(x)
        x = self.lin2(x)
        return torch.sigmoid(x)


def select_connections(link_predictor, inj_emb, full_features, target_id, n_nodes, top_k, device, adj_csr=None,
                       labels=None):
    """
    Original Link Predictor strategy (kept for backup)
    """
    if labels is not None and adj_csr is not None:
        if torch.is_tensor(labels):
            human_indices = torch.nonzero(labels == 0).flatten().cpu().numpy()
        else:
            human_indices = np.where(labels == 0)[0]

        all_degrees = np.diff(adj_csr.indptr)
        human_degrees = all_degrees[human_indices]

        pool_size = min(1000, len(human_indices))
        if pool_size > 0:
            top_deg_args = np.argsort(human_degrees)[-pool_size:]
            candidate_pool = human_indices[top_deg_args]
            candidate_indices = torch.tensor(candidate_pool, dtype=torch.long, device=device)
        else:
            candidate_indices = torch.randint(0, n_nodes, (1000,), device=device)
    else:
        candidate_indices = torch.randint(0, n_nodes, (1000,), device=device)

    candidate_indices = candidate_indices[candidate_indices != target_id]
    cand_feats = full_features[candidate_indices]
    inj_embs_expanded = inj_emb.expand(cand_feats.shape[0], -1)

    with torch.no_grad():
        lp_scores = link_predictor(inj_embs_expanded, cand_feats).squeeze()

    if lp_scores.ndim == 0:
        lp_scores = lp_scores.unsqueeze(0)

    k_real = min(top_k, len(lp_scores))
    if k_real == 0:
        return torch.tensor([], dtype=torch.long, device=device)

    _, topk_indices = torch.topk(lp_scores, k=k_real)
    selected_node_indices = candidate_indices[topk_indices]

    return selected_node_indices


def _human_index_array(labels):
    if torch.is_tensor(labels):
        return torch.nonzero(labels == 0).flatten().cpu().numpy()
    return np.where(labels == 0)[0]


def _score_anchor_candidates(inj_emb, full_features, candidate_indices, cand_degrees, score_mode, device):
    """Score candidates with influence / degree / similarity (shared by pool variants)."""
    pool_size = int(candidate_indices.numel())
    if pool_size == 0:
        return torch.tensor([], dtype=torch.long, device=device)

    with torch.no_grad():
        cand_feats = full_features[candidate_indices]
        sim = F.cosine_similarity(inj_emb.expand(pool_size, -1), cand_feats)
        norm_degrees = torch.log(cand_degrees.float() + 1.0)
        mode = (score_mode or "influence").lower()
        if mode in ("degree", "degree_only"):
            scores = norm_degrees
        elif mode in ("similarity", "sim", "similarity_only"):
            scores = sim
        else:
            scores = sim * norm_degrees
    return scores


def select_influential_anchors(
    inj_emb,
    full_features,
    target_id,
    n_nodes,
    top_k,
    device,
    adj_csr,
    labels,
    surrogate_model=None,
    score_mode="influence",
    pool_scope="hub200",
    edge_index=None,
):
    """
    Anchor selection over a human candidate pool.
    score_mode: influence | degree | similarity
    pool_scope:
      - hub200: top-200 global human hubs (paper default)
      - local2hop: labeled humans inside the target's 2-hop subgraph (wiring ablation)
    """
    human_indices = _human_index_array(labels)
    human_indices = human_indices[human_indices != target_id]
    if len(human_indices) == 0:
        return torch.tensor([], dtype=torch.long, device=device)

    all_degrees = np.diff(adj_csr.indptr)
    scope = (pool_scope or "hub200").lower()

    if scope in ("local1hop", "1hop", "local2hop", "local", "2hop"):
        if edge_index is None:
            raise ValueError("local pool_scope requires edge_index")
        from torch_geometric.utils import k_hop_subgraph

        local_hops = 1 if scope in ("local1hop", "1hop") else 2
        subset, _, _, _ = k_hop_subgraph(
            int(target_id), local_hops, edge_index, relabel_nodes=False, num_nodes=n_nodes
        )
        subset_np = subset.detach().cpu().numpy().astype(np.int64)
        human_set = set(human_indices.tolist())
        # Keep labeled humans in the local 2-hop (guaranteed to enter fine-tune subgraph).
        local_humans = np.array([i for i in subset_np if i in human_set and i != target_id], dtype=np.int64)
        if len(local_humans) == 0:
            return torch.tensor([], dtype=torch.long, device=device)
        candidate_pool_idx = local_humans
        cand_deg_np = all_degrees[candidate_pool_idx]
    else:
        # Global top-200 human hubs by degree (paper DiffBot).
        pool_size = min(200, len(human_indices))
        human_degrees = all_degrees[human_indices]
        top_deg_args = np.argsort(human_degrees)[-pool_size:]
        candidate_pool_idx = human_indices[top_deg_args]
        cand_deg_np = human_degrees[top_deg_args]

    candidate_indices = torch.tensor(candidate_pool_idx, dtype=torch.long, device=device)
    cand_degrees = torch.tensor(cand_deg_np, dtype=torch.float32, device=device)
    scores = _score_anchor_candidates(
        inj_emb, full_features, candidate_indices, cand_degrees, score_mode, device
    )
    k_real = min(int(top_k), int(scores.numel()))
    if k_real <= 0:
        return torch.tensor([], dtype=torch.long, device=device)
    _, topk_idx = torch.topk(scores, k=k_real)
    return candidate_indices[topk_idx]


def select_gnia_style_neighbors(target_id, n_nodes, top_k, device, adj_csr, neighbor_limit=1):
    """
    gnia_style wiring: connect within the target's existing 1-hop neighborhood.
    Ablation wiring (wiring_mode='gnia_style'): restrict anchors to the target's 1-hop neighborhood.
    """
    neighbors = adj_csr[target_id].nonzero()[1]
    neighbors = neighbors[neighbors != target_id]
    if len(neighbors) == 0:
        return torch.tensor([], dtype=torch.long, device=device)

    limit = neighbor_limit if neighbor_limit is not None else top_k
    k_real = min(int(limit), int(top_k), len(neighbors))
    if k_real <= 0:
        return torch.tensor([], dtype=torch.long, device=device)
    if len(neighbors) > k_real:
        neighbors = np.random.choice(neighbors, k_real, replace=False)
    else:
        neighbors = neighbors[:k_real]
    return torch.tensor(neighbors, dtype=torch.long, device=device)


def dice_injection_strategy(target_id, n_nodes, labels, top_k, device):
    """
    Ablation wiring (wiring_mode='random_human'): connect to randomly sampled human nodes.
    Connects the injected bot specifically to human nodes (different class) to perturb GNN messages.
    """
    if torch.is_tensor(labels):
        human_indices = torch.nonzero(labels == 0).flatten().cpu().numpy()
    else:
        human_indices = np.where(labels == 0)[0]

    human_indices = human_indices[human_indices != target_id]

    if len(human_indices) == 0:
        return torch.randint(0, n_nodes, (top_k,), device=device)

    pool_size = len(human_indices)
    chosen_size = min(top_k, pool_size)

    selected_indices = np.random.choice(human_indices, chosen_size, replace=False)
    return torch.tensor(selected_indices, dtype=torch.long, device=device)
