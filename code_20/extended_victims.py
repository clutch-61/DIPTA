"""Helpers for BotHP / BotMoE / SeBot victim evaluation inside run_attack."""
import os
import sys

import torch
import torch.nn.functional as F

COMMON_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "common"))
if COMMON_ROOT not in sys.path:
    sys.path.insert(0, COMMON_ROOT)

from victim_registry import (  # noqa: E402
    build_new_victim,
    is_extended_victim,
    load_victim_checkpoint,
    normalize_victim_name,
)

_VICTIM_CACHE = {}

# Extended victims that participate in attack-stage joint stealth (same margin as oriRGCN).
JOINT_STEALTH_VICTIMS = frozenset({"BotHP", "CACL", "CAGCL"})
ATTACK_MARGIN = 5.0
STEALTH_MARGIN = 2.0
STEALTH_WEIGHT = 1.0


def bootstrap_common():
    from victim_registry import bootstrap

    bootstrap(os.path.dirname(os.path.abspath(__file__)))


def inj_stealth_loss(logits_inj, margin=STEALTH_MARGIN):
    """Margin-based stealth on injected nodes (class 0 = human), aligned with oriRGCN."""
    return F.relu(logits_inj[:, 1] - logits_inj[:, 0] + margin)


def load_joint_stealth_victims(
    active_names,
    device,
    cat_prop_size,
    num_prop_size,
    dataset_name,
    n_nodes,
    graph_bundle=None,
):
    """Load frozen victim models used for joint stealth during Diffusion fine-tune."""
    models = {}
    for name in active_names:
        norm = normalize_victim_name(name)
        if norm not in JOINT_STEALTH_VICTIMS:
            continue
        model = get_victim_model(
            norm, device, cat_prop_size, num_prop_size, dataset_name, n_nodes, graph_bundle
        )
        if model is None:
            continue
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        models[norm] = model
    return models


def build_injection_finetune_batch(
    num_feats_batch,
    cat_feats_batch,
    sub_des,
    sub_tweet,
    sub_num,
    sub_cat,
    sub_edge_index,
    sub_edge_type,
    single_inj_edge_index,
    single_inj_edge_type,
    num_sub_nodes,
    target_map_idx,
    device,
    cat_prop_size,
    num_prop_size=5,
):
    """Build batched subgraph + single injected node (same layout as surrogate fine-tune)."""
    current_k = num_feats_batch.shape[0]
    curr_num_batch = num_feats_batch.unsqueeze(1)
    curr_cat_batch = cat_feats_batch.unsqueeze(1)

    batch_sub_des = sub_des.repeat(current_k, 1).view(current_k, num_sub_nodes, -1)
    batch_sub_tweet = sub_tweet.repeat(current_k, 1).view(current_k, num_sub_nodes, -1)
    batch_sub_num = sub_num.repeat(current_k, 1).view(current_k, num_sub_nodes, -1)
    batch_sub_cat = sub_cat.repeat(current_k, 1).view(current_k, num_sub_nodes, -1)
    batch_zero_inj = torch.zeros((current_k, 1, 768), device=device)

    full_des = torch.cat([batch_sub_des, batch_zero_inj], dim=1).view(-1, 768)
    full_tweet = torch.cat([batch_sub_tweet, batch_zero_inj], dim=1).view(-1, 768)
    full_num = torch.cat([batch_sub_num, curr_num_batch], dim=1).view(-1, num_prop_size)
    full_cat = torch.cat([batch_sub_cat, curr_cat_batch], dim=1).view(-1, cat_prop_size)

    nodes_per_graph = num_sub_nodes + 1
    num_inj_edges = single_inj_edge_index.shape[1]

    batch_base_edges = sub_edge_index.repeat(1, current_k)
    offsets_base = torch.arange(current_k, device=device).repeat_interleave(sub_edge_index.shape[1]) * nodes_per_graph
    batch_base_edges = batch_base_edges + offsets_base

    batch_inj_edges = single_inj_edge_index.repeat(1, current_k)
    offsets_inj = torch.arange(current_k, device=device).repeat_interleave(num_inj_edges) * nodes_per_graph
    batch_inj_edges = batch_inj_edges + offsets_inj

    final_edge_index = torch.cat([batch_base_edges, batch_inj_edges], dim=1)
    batch_base_types = sub_edge_type.repeat(current_k)
    batch_inj_types = single_inj_edge_type.repeat(current_k)
    final_edge_type = torch.cat([batch_base_types, batch_inj_types], dim=0)

    target_indices = torch.arange(current_k, device=device) * nodes_per_graph + target_map_idx
    inj_node_idx_local = num_sub_nodes
    inj_indices = torch.arange(current_k, device=device) * nodes_per_graph + inj_node_idx_local

    return {
        "full_des": full_des,
        "full_tweet": full_tweet,
        "full_num": full_num,
        "full_cat": full_cat,
        "final_edge_index": final_edge_index,
        "final_edge_type": final_edge_type,
        "target_indices": target_indices,
        "inj_indices": inj_indices,
        "current_k": current_k,
        "nodes_per_graph": nodes_per_graph,
    }


def forward_joint_stealth_victims(victim_models, batch, subset, n_nodes, target_id):
    """Per-victim stealth loss on injected nodes (differentiable w.r.t. num/cat)."""
    if not victim_models:
        return {}

    full_des = batch["full_des"]
    full_tweet = batch["full_tweet"]
    full_num = batch["full_num"]
    full_cat = batch["full_cat"]
    final_edge_index = batch["final_edge_index"]
    final_edge_type = batch["final_edge_type"]
    inj_indices = batch["inj_indices"]
    current_k = batch["current_k"]
    device = full_des.device

    node_indices = torch.cat([subset, torch.full((1,), n_nodes, device=device, dtype=subset.dtype)])
    node_indices = node_indices.unsqueeze(0).expand(current_k, -1).reshape(-1)

    losses = {}
    for name, model in victim_models.items():
        if name == "CAGCL":
            logits = model(
                full_des,
                full_tweet,
                full_num,
                full_cat,
                final_edge_index,
                final_edge_type,
                node_indices=node_indices,
                inject_comm_target_id=target_id,
            )
        else:
            logits = model(
                full_des,
                full_tweet,
                full_num,
                full_cat,
                final_edge_index,
                final_edge_type,
            )
        losses[name] = inj_stealth_loss(logits[inj_indices]).mean()
    return losses


def forward_joint_stealth_victims_per_sample(victim_models, batch, subset, n_nodes, target_id):
    """Per-candidate stealth margin for post-selection scoring."""
    if not victim_models:
        return {}

    full_des = batch["full_des"]
    full_tweet = batch["full_tweet"]
    full_num = batch["full_num"]
    full_cat = batch["full_cat"]
    final_edge_index = batch["final_edge_index"]
    final_edge_type = batch["final_edge_type"]
    inj_indices = batch["inj_indices"]
    current_k = batch["current_k"]
    device = full_des.device

    node_indices = torch.cat([subset, torch.full((1,), n_nodes, device=device, dtype=subset.dtype)])
    node_indices = node_indices.unsqueeze(0).expand(current_k, -1).reshape(-1)

    per_sample = {}
    for name, model in victim_models.items():
        if name == "CAGCL":
            logits = model(
                full_des,
                full_tweet,
                full_num,
                full_cat,
                final_edge_index,
                final_edge_type,
                node_indices=node_indices,
                inject_comm_target_id=target_id,
            )
        else:
            logits = model(
                full_des,
                full_tweet,
                full_num,
                full_cat,
                final_edge_index,
                final_edge_type,
            )
        per_sample[name] = inj_stealth_loss(logits[inj_indices])
    return per_sample


def build_standard_victim(name, cat_prop_size, device, dataset_name, num_prop_size=5):
    from model import BotGCN, BotGAT, BotRGCN, BotRGT, BotSAGE, HGTDetector, SHGNDetector

    constructors = {
        "SimpleHGN": lambda: SHGNDetector(cat_num=cat_prop_size),
        "RGT": lambda: BotRGT(numeric_num=num_prop_size, cat_num=cat_prop_size),
        "SAGE": lambda: BotSAGE(cat_prop_size=cat_prop_size),
        "BotRGCN": lambda: BotRGCN(cat_prop_size=cat_prop_size),
        "HGT": lambda: HGTDetector(cat_num=cat_prop_size),
        "GAT": lambda: BotGAT(cat_prop_size=cat_prop_size),
        "GCN": lambda: BotGCN(cat_prop_size=cat_prop_size),
    }
    if name not in constructors:
        return None
    model = constructors[name]().to(device)
    v_path = f"model/model_{name}_{dataset_name}.pth"
    if not os.path.exists(v_path):
        v_path = f"model/model_{name}.pth"
    model.load_state_dict(torch.load(v_path, map_location=device), strict=False)
    model.eval()
    return model


def get_victim_model(
    name,
    device,
    cat_prop_size,
    num_prop_size,
    dataset_name,
    n_nodes,
    graph_bundle=None,
):
    cache_key = (name, device, dataset_name)
    if cache_key in _VICTIM_CACHE:
        return _VICTIM_CACHE[cache_key]

    name = normalize_victim_name(name)
    if is_extended_victim(name):
        model = build_new_victim(
            name,
            cat_prop_size,
            num_prop_size,
            device,
            node_num=n_nodes,
            dataset_key=dataset_name,
        )
        graph_data = None
        if graph_bundle is not None and name in ("SeBot", "CAGCL"):
            graph_data = graph_bundle
        ok = load_victim_checkpoint(model, name, dataset_name, graph_data=graph_data)
        if not ok:
            return None
        model.eval()
    else:
        model = build_standard_victim(name, cat_prop_size, device, dataset_name, num_prop_size)
        if model is None:
            return None

    _VICTIM_CACHE[cache_key] = model
    return model


def predict_bot(model, name, des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, bot_id, n_nodes, device):
    name = normalize_victim_name(name)
    if name == "SeBot":
        return model.predict_node(int(bot_id), des_t, tweet_t, num_p, cat_p, edge_idx, edge_type) == 1

    from torch_geometric.utils import k_hop_subgraph

    subset, ei, mapping, emask = k_hop_subgraph(int(bot_id), 2, edge_idx, relabel_nodes=True, num_nodes=n_nodes)
    subset, ei = subset.to(device), ei.to(device)
    et = edge_type[emask].to(device)
    if name == "CAGCL":
        logits = model(
            des_t[subset], tweet_t[subset], num_p[subset], cat_p[subset], ei, et, node_indices=subset
        )
    else:
        logits = model(des_t[subset], tweet_t[subset], num_p[subset], cat_p[subset], ei, et)
    return logits[mapping[0]].argmax().item() == 1


def _forward_logits(model, name, des, tweet, num, cat, subset, edge_index, edge_type,
                    inject_comm_target_id=None):
    """Victim forward on a (possibly relabeled) subgraph; returns logits [N_sub, C]."""
    name = normalize_victim_name(name)
    if name == "CAGCL":
        return model(
            des[subset],
            tweet[subset],
            num[subset],
            cat[subset],
            edge_index,
            edge_type,
            node_indices=subset,
            inject_comm_target_id=inject_comm_target_id,
        )
    return model(des[subset], tweet[subset], num[subset], cat[subset], edge_index, edge_type)


def subgraph_hard_preds(model, name, des, tweet, num, cat, edge_idx, edge_type, center_id,
                        n_nodes, device):
    """Hard labels on the original-graph 2-hop neighborhood of center_id.

    Returns dict[global_id] -> pred in {0,1}. SeBot is unsupported (returns {}).
    """
    from torch_geometric.utils import k_hop_subgraph

    name = normalize_victim_name(name)
    if name == "SeBot":
        return {}
    subset, ei, mapping, emask = k_hop_subgraph(
        int(center_id), 2, edge_idx, relabel_nodes=True, num_nodes=n_nodes
    )
    subset, ei = subset.to(device), ei.to(device)
    et = edge_type[emask].to(device)
    inject_id = int(subset[mapping[0]].item()) if name == "CAGCL" else None
    logits = _forward_logits(
        model, name, des, tweet, num, cat, subset, ei, et, inject_comm_target_id=inject_id
    )
    preds = logits.argmax(dim=1)
    out = {}
    for local_i, gid in enumerate(subset.tolist()):
        out[int(gid)] = int(preds[local_i].item())
    return out


def preds_from_eval_logits(eval_subset, logits):
    """Map post-attack subgraph logits to dict[global_id] -> pred."""
    preds = logits.argmax(dim=1)
    return {int(gid): int(preds[i].item()) for i, gid in enumerate(eval_subset.tolist())}


def eval_attack(model, name, final_des, final_tweet, final_num, final_cat, eval_subset, eval_edge_index,
                eval_edge_type, eval_target_idx, n_nodes, num_new_nodes, device, return_logits=False):
    name = normalize_victim_name(name)
    if name == "SeBot":
        target_gid = int(eval_subset[eval_target_idx].item())
        pred_target = model.predict_node(
            target_gid,
            final_des,
            final_tweet,
            final_num,
            final_cat,
            eval_edge_index,
            eval_edge_type,
        )
        stealth_hits = stealth_total = 0
        if num_new_nodes > 0:
            inj_mask = eval_subset >= n_nodes
            stealth_total = int(inj_mask.sum().item())
            # SeBot only scores the first n_labeled nodes; injected ids are out of range.
        if return_logits:
            return pred_target, stealth_hits, stealth_total, None
        return pred_target, stealth_hits, stealth_total

    inject_id = int(eval_subset[eval_target_idx].item()) if name == "CAGCL" else None
    logits = _forward_logits(
        model,
        name,
        final_des,
        final_tweet,
        final_num,
        final_cat,
        eval_subset,
        eval_edge_index,
        eval_edge_type,
        inject_comm_target_id=inject_id,
    )
    pred_target = logits[eval_target_idx].argmax().item()
    stealth_hits = stealth_total = 0
    if num_new_nodes > 0:
        inj_mask = eval_subset >= n_nodes
        if inj_mask.any():
            inj_idx = torch.nonzero(inj_mask).flatten()
            inj_preds = logits[inj_idx].argmax(1)
            stealth_hits = (inj_preds == 0).sum().item()
            stealth_total = inj_preds.shape[0]
    if return_logits:
        return pred_target, stealth_hits, stealth_total, logits
    return pred_target, stealth_hits, stealth_total
