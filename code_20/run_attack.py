#!/usr/bin/env python3
"""DIPTA attack runner (Diffusion-based distribution-aware node injection)."""
import argparse
import json
import sys
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import os
from torch_geometric.utils import k_hop_subgraph
from torch.cuda.amp import autocast, GradScaler

from Dataset import ProcessedDataset
from model import oriRGCN, encoder, num_decoder, cat_decoder
from diffusion_core import DNN, GaussianDiffusion, ModelMeanType
from link_strategy import (
    select_influential_anchors,
    select_gnia_style_neighbors,
    dice_injection_strategy,
)
from utils import setup_seed, load_adj
import extended_victims as ext_victims
from collateral_metrics import (
    empty_collateral_counts,
    merge_collateral,
    score_non_target_flips,
    summarize_collateral,
)

COMMON_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "common"))
if COMMON_ROOT not in sys.path:
    sys.path.insert(0, COMMON_ROOT)
from cost_profile import TargetCostTracker, write_cost_profile  # noqa: E402
from per_target_log import write_per_target_log  # noqa: E402

# ================= Global Configuration =================
GPU_IDS = [0]

DATASET_NAME = "twi20"
ATTACK_METHOD = "Diffusion"

seed = 904
EMB_DIM = 128
ATTACK_LR = 0.05
ATTACK_EPOCHS = 30

# --- Diff-GAIM Params ---
DIFF_POOL_SIZE = 8 if DATASET_NAME == "mgtab" else 50
FINETUNE_CHUNK_SIZE = 2 if DATASET_NAME == "mgtab" else None
DIFF_INJECT_NUM = 5
INJECT_NUM_OVERRIDE = None
DIFF_EXTRA_CONNECT = 10
FINE_TUNE_EPOCHS = 50
FINE_TUNE_LR = 1.0
ENABLE_FINE_TUNE = True
WIRING_MODE = "influence"
WIRING_NEIGHBOR_LIMIT = 1  # neighbors kept by the gnia_style wiring ablation
WIRING_POOL = "hub200"  # paper default on TwiBot-20
MAX_TARGETS = 0  # 0 = all test bots
ENABLE_COLLATERAL = False
PROFILE_COST_PATH = ""
SAVE_PER_TARGET_PATH = ""


class DiffusionArgs:
    df_lr = 1e-3
    df_epochs = 600
    df_batch_size = 256
    steps = 100
    noise_schedule = "linear"
    noise_scale = 0.1
    noise_min = 0.0001
    noise_max = 0.02
    DNN_dims = [64, 128, 64]
    DNN_emb_size = 16
    use_guidance = True
    use_consistency_guidance = True
    guidance_w0 = 10.0
    guidance_alpha = 3.0
    guidance_step_freq = 1
    inject_ratio = 1
    sampling_mode = "diffusion"


df_args = DiffusionArgs()
VICTIM_NAMES = ["RGT"]
LARGE_GRAPH_EDGES = 30_000
FORCE_SUBGRAPH_DETECT = False

DATASET_DIR_MAP = {
    "cresci15": "cresci-15",
    "twi20": "twi_bot20",
    "mgtab": "mgtab",
}


def clamp_numeric_features(raw_num):
    raw_num = raw_num.round()
    raw_num = torch.clamp(raw_num, min=0)
    if raw_num.shape[1] > 2:
        raw_num[:, 2] = torch.clamp(raw_num[:, 2], min=1)
    return raw_num


def _bot_detected_on_subgraph(model, des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, bot_id, n_nodes, device):
    subset, ei, mapping, emask = k_hop_subgraph(
        int(bot_id), 2, edge_idx, relabel_nodes=True, num_nodes=n_nodes
    )
    subset, ei = subset.to(device), ei.to(device)
    et = edge_type[emask].to(device)
    logits = model(des_t[subset], tweet_t[subset], num_p[subset], cat_p[subset], ei, et)
    return logits[mapping[0]].argmax().item() == 1


def build_victim_models(device, cat_prop_size, names, num_prop_size, n_nodes, graph_bundle=None):
    """Instantiate requested victim detectors (standard + BotHP/BotMoE/SeBot)."""
    models = {}
    for name in names:
        model = ext_victims.get_victim_model(
            name, device, cat_prop_size, num_prop_size, DATASET_NAME, n_nodes, graph_bundle
        )
        if model is not None:
            models[name] = model
    return models


def load_victim_model(device, cat_prop_size, name, num_prop_size, n_nodes, graph_bundle=None):
    return ext_victims.get_victim_model(
        name, device, cat_prop_size, num_prop_size, DATASET_NAME, n_nodes, graph_bundle
    )


def apply_runtime_config(cfg):
    """Apply CLI / ablation-runner overrides to module-level settings."""
    global seed, ATTACK_METHOD, GPU_IDS, DATASET_NAME, ENABLE_FINE_TUNE, df_args, VICTIM_NAMES
    global WIRING_MODE, WIRING_POOL, INJECT_NUM_OVERRIDE, MAX_TARGETS, ENABLE_COLLATERAL, FORCE_SUBGRAPH_DETECT, PROFILE_COST_PATH, SAVE_PER_TARGET_PATH
    seed = cfg["seed"]
    ATTACK_METHOD = cfg["attack_method"]
    GPU_IDS = cfg["gpu_ids"]
    DATASET_NAME = cfg["dataset"]
    ENABLE_FINE_TUNE = cfg["enable_fine_tune"]
    if os.environ.get("DIFFBOT_DISABLE_FINE_TUNE","").strip() in {"1","true","True"}:
        ENABLE_FINE_TUNE = False
    if "inject_num" in cfg and cfg["inject_num"] is not None:
        INJECT_NUM_OVERRIDE = int(cfg["inject_num"])
    else:
        INJECT_NUM_OVERRIDE = None
    df_args.use_guidance = cfg["use_guidance"]
    df_args.use_consistency_guidance = cfg["use_consistency_guidance"]
    if cfg.get("guidance_w0") is not None:
        df_args.guidance_w0 = float(cfg["guidance_w0"])
    if cfg.get("guidance_alpha") is not None:
        df_args.guidance_alpha = float(cfg["guidance_alpha"])
    df_args.sampling_mode = str(cfg.get("sampling_mode", getattr(df_args, "sampling_mode", "diffusion")))
    VICTIM_NAMES = cfg.get("victim_names", VICTIM_NAMES)
    WIRING_MODE = str(cfg.get("wiring_mode", WIRING_MODE)).lower()
    WIRING_POOL = str(cfg.get("wiring_pool", WIRING_POOL)).lower()
    FORCE_SUBGRAPH_DETECT = bool(cfg.get("force_subgraph_detect", FORCE_SUBGRAPH_DETECT))
    MAX_TARGETS = int(cfg.get("max_targets", MAX_TARGETS) or 0)
    ENABLE_COLLATERAL = bool(cfg.get("enable_collateral", ENABLE_COLLATERAL))
    PROFILE_COST_PATH = str(cfg.get("profile_cost_path", PROFILE_COST_PATH) or "")
    SAVE_PER_TARGET_PATH = str(cfg.get("save_per_target", SAVE_PER_TARGET_PATH) or "")
    # mp.spawn re-imports this module in child processes; mirror config via env.
    os.environ["DIFFBOT_SEED"] = str(seed)
    os.environ["DIFFBOT_VICTIMS"] = ",".join(VICTIM_NAMES)
    os.environ["DIFFBOT_ATTACK_METHOD"] = ATTACK_METHOD
    os.environ["DIFFBOT_DATASET"] = DATASET_NAME
    os.environ["DIFFBOT_USE_GUIDANCE"] = "1" if df_args.use_guidance else "0"
    os.environ["DIFFBOT_USE_CONSISTENCY"] = "1" if df_args.use_consistency_guidance else "0"
    os.environ["DIFFBOT_GUIDANCE_W0"] = str(df_args.guidance_w0)
    os.environ["DIFFBOT_GUIDANCE_ALPHA"] = str(df_args.guidance_alpha)
    os.environ["DIFFBOT_SAMPLING_MODE"] = str(getattr(df_args, "sampling_mode", "diffusion"))
    os.environ["DIFFBOT_FINE_TUNE"] = "1" if ENABLE_FINE_TUNE else "0"
    os.environ["DIFFBOT_GPU_IDS"] = ",".join(str(g) for g in GPU_IDS)
    os.environ["DIFFBOT_WIRING_MODE"] = WIRING_MODE
    os.environ["DIFFBOT_WIRING_POOL"] = WIRING_POOL
    os.environ["DIFFBOT_MAX_TARGETS"] = str(MAX_TARGETS)
    os.environ["DIFFBOT_COLLATERAL"] = "1" if ENABLE_COLLATERAL else "0"
    if PROFILE_COST_PATH:
        os.environ["DIFFBOT_PROFILE_COST"] = PROFILE_COST_PATH
    elif "DIFFBOT_PROFILE_COST" in os.environ:
        del os.environ["DIFFBOT_PROFILE_COST"]
    if SAVE_PER_TARGET_PATH:
        os.environ["DIFFBOT_SAVE_PER_TARGET"] = SAVE_PER_TARGET_PATH
    elif "DIFFBOT_SAVE_PER_TARGET" in os.environ:
        del os.environ["DIFFBOT_SAVE_PER_TARGET"]
    if INJECT_NUM_OVERRIDE is not None:
        os.environ["DIFFBOT_INJECT_NUM"] = str(INJECT_NUM_OVERRIDE)
    elif "DIFFBOT_INJECT_NUM" in os.environ:
        del os.environ["DIFFBOT_INJECT_NUM"]


def load_runtime_config_from_env():
    """Restore config in spawned workers (spawn re-imports the module)."""
    if "DIFFBOT_SEED" not in os.environ:
        return
    apply_runtime_config({
        "seed": int(os.environ["DIFFBOT_SEED"]),
        "attack_method": os.environ.get("DIFFBOT_ATTACK_METHOD", ATTACK_METHOD),
        "gpu_ids": [int(x) for x in os.environ["DIFFBOT_GPU_IDS"].split(",") if x.strip()],
        "dataset": os.environ.get("DIFFBOT_DATASET", DATASET_NAME),
        "use_guidance": os.environ.get("DIFFBOT_USE_GUIDANCE", "1") == "1",
        "use_consistency_guidance": os.environ.get("DIFFBOT_USE_CONSISTENCY", "1") == "1",
        "enable_fine_tune": os.environ.get("DIFFBOT_FINE_TUNE", "1") == "1",
        "victim_names": [x.strip() for x in os.environ.get("DIFFBOT_VICTIMS", "RGT").split(",") if x.strip()],
        "wiring_mode": os.environ.get("DIFFBOT_WIRING_MODE", WIRING_MODE),
        "wiring_pool": os.environ.get("DIFFBOT_WIRING_POOL", WIRING_POOL),
        "guidance_w0": float(os.environ.get("DIFFBOT_GUIDANCE_W0", str(df_args.guidance_w0))),
        "guidance_alpha": float(os.environ.get("DIFFBOT_GUIDANCE_ALPHA", str(df_args.guidance_alpha))),
        "sampling_mode": os.environ.get("DIFFBOT_SAMPLING_MODE", "diffusion"),
        "inject_num": int(os.environ["DIFFBOT_INJECT_NUM"]) if "DIFFBOT_INJECT_NUM" in os.environ else None,
        "max_targets": int(os.environ.get("DIFFBOT_MAX_TARGETS", "0")),
        "enable_collateral": os.environ.get("DIFFBOT_COLLATERAL", "0") == "1",
        "profile_cost_path": os.environ.get("DIFFBOT_PROFILE_COST", ""),
        "save_per_target": os.environ.get("DIFFBOT_SAVE_PER_TARGET", ""),
    })


def parse_cli():
    parser = argparse.ArgumentParser(description="DIPTA attack runner")
    parser.add_argument("--dataset", default=DATASET_NAME, choices=["twi20", "cresci15", "mgtab"])
    parser.add_argument("--attack-method", default=ATTACK_METHOD,
                        choices=["Diffusion"])
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--gpus", type=str, default=",".join(str(g) for g in GPU_IDS),
                        help="Comma-separated physical GPU ids, e.g. 0,1")
    parser.add_argument("--no-guidance", action="store_true",
                        help="Ablation: disable sampling-stage stealth + consistency guidance")
    parser.add_argument("--no-consistency-guidance", action="store_true",
                        help="Ablation: keep stealth guidance, remove distribution-consistency term")
    parser.add_argument("--consistency-only", action="store_true",
                        help="Ablation: keep consistency guidance, zero human-class stealth guidance weights")
    parser.add_argument("--no-fine-tune", action="store_true",
                        help="Ablation: skip post-generation local subgraph fine-tuning")
    parser.add_argument("--save-results", type=str, default="",
                        help="Optional JSON path to write per-victim ASR/Stealth summary")
    parser.add_argument("--victims", type=str, default="RGT",
                        help="Comma-separated victim models to evaluate")
    parser.add_argument("--inject-num", type=int, default=None,
                        help="Override injection budget k (nodes injected per target)")
    parser.add_argument(
        "--wiring-mode",
        type=str,
        default=WIRING_MODE,
        choices=["influence", "degree", "similarity", "gnia_style", "target_only", "random_human"],
        help="DiffBot neighbor wiring ablation",
    )
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default="diffusion",
        choices=["diffusion", "direct_latent"],
        help="Ablation: diffusion reverse skeleton vs equal-step direct latent optimization",
    )
    parser.add_argument(
        "--wiring-pool",
        type=str,
        default=WIRING_POOL,
        choices=["hub200", "local1hop", "local2hop"],
        help="Anchor candidate pool for influence scoring",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=0,
        help="If >0, only attack the first N test bots (smoke / profiling)",
    )
    parser.add_argument(
        "--collateral",
        action="store_true",
        help="Log non-target prediction flips in the original 2-hop neighborhood",
    )
    parser.add_argument(
        "--force-subgraph-detect",
        action="store_true",
        help="Use target-centered 2-hop subgraph for pre-attack detection on all graph sizes",
    )
    parser.add_argument(
        "--profile-cost",
        type=str,
        default="",
        help="If set, write per-target attack-loop cost JSON to this path",
    )
    parser.add_argument(
        "--save-per-target",
        type=str,
        default="",
        help="If set, write per-target multi-victim evaluation JSON to this path",
    )
    args = parser.parse_args()
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    use_guidance = not args.no_guidance
    use_consistency = not args.no_consistency_guidance
    guidance_w0 = float(df_args.guidance_w0)
    guidance_alpha = float(df_args.guidance_alpha)
    if getattr(args, "consistency_only", False):
        use_guidance = True
        use_consistency = True
        guidance_w0 = 0.0
        guidance_alpha = 0.0
    sampling_mode = getattr(args, "sampling_mode", "diffusion")
    return {
        "dataset": args.dataset,
        "attack_method": args.attack_method,
        "seed": args.seed,
        "gpu_ids": gpu_ids if gpu_ids else GPU_IDS,
        "use_guidance": use_guidance,
        "use_consistency_guidance": use_consistency,
        "enable_fine_tune": not args.no_fine_tune,
        "guidance_w0": guidance_w0,
        "guidance_alpha": guidance_alpha,
        "sampling_mode": sampling_mode,
        "save_results": args.save_results,
        "variant_tag": os.environ.get("DIFFBOT_VARIANT", "custom"),
        "victim_names": [x.strip() for x in args.victims.split(",") if x.strip()],
        "inject_num": args.inject_num,
        "wiring_mode": args.wiring_mode,
        "wiring_pool": args.wiring_pool,
        "max_targets": int(args.max_targets),
        "enable_collateral": bool(args.collateral),
        "force_subgraph_detect": bool(args.force_subgraph_detect),
        "profile_cost_path": str(args.profile_cost or ""),
        "save_per_target": str(args.save_per_target or ""),
    }


# ================= Feature Realism Metric (MMD) =================
def compute_mmd(x, y, alphas=[0.1, 1.0, 10.0]):
    """
    Compute Maximum Mean Discrepancy (MMD) with Multiple RBF Kernels.
    Used to measure the distribution distance between Generated Bots and Real Humans.
    Lower MMD -> More realistic and stealthy features.
    """
    x = x.view(x.shape[0], -1)
    y = y.view(y.shape[0], -1)

    # Subsample if too large to avoid OOM
    max_samples = 2000
    if x.shape[0] > max_samples:
        x = x[torch.randperm(x.shape[0])[:max_samples]]
    if y.shape[0] > max_samples:
        y = y[torch.randperm(y.shape[0])[:max_samples]]

    xx, yy, zz = torch.mm(x, x.t()), torch.mm(y, y.t()), torch.mm(x, y.t())
    rx = (x.pow(2).sum(1).unsqueeze(1) - 2 * xx + x.pow(2).sum(1).unsqueeze(0))
    ry = (y.pow(2).sum(1).unsqueeze(1) - 2 * yy + y.pow(2).sum(1).unsqueeze(0))
    rz = (x.pow(2).sum(1).unsqueeze(1) - 2 * zz + y.pow(2).sum(1).unsqueeze(0))

    mmd = 0
    for alpha in alphas:
        k_xx = torch.exp(-alpha * rx).mean()
        k_yy = torch.exp(-alpha * ry).mean()
        k_xy = torch.exp(-alpha * rz).mean()
        mmd += k_xx + k_yy - 2 * k_xy

    return mmd.item()


def normalize_scores(values, eps=1e-8):
    values = values.float()
    v_min = values.min()
    v_max = values.max()
    if (v_max - v_min).abs().item() < eps:
        return torch.zeros_like(values)
    return (values - v_min) / (v_max - v_min + eps)


def consistency_loss_per_sample(x, ref_mean, ref_std):
    norm_dist = ((x - ref_mean) ** 2 / ref_std).mean(dim=1)
    l2_dist = ((x - ref_mean) ** 2).mean(dim=1)
    return norm_dist + l2_dist


def run_worker(rank, world_size, gpu_ids, result_queue):
    """
    Worker function running independently on each process.
    """
    load_runtime_config_from_env()
    physical_id = gpu_ids[rank]
    device = torch.device(f'cuda:{physical_id}')
    setup_seed(seed + rank)
    torch.cuda.empty_cache()

    print(
        f"[Worker {rank}] Started on {device} | dataset={DATASET_NAME} | "
        f"attack={ATTACK_METHOD} | guidance={df_args.use_guidance} | "
        f"consistency={df_args.use_consistency_guidance} | fine_tune={ENABLE_FINE_TUNE} | "
        f"wiring={WIRING_MODE} | pool={WIRING_POOL} | sampling={getattr(df_args, 'sampling_mode', 'diffusion')} | w0={df_args.guidance_w0}"
    )
    scaler = GradScaler()
    ext_victims.bootstrap_common()

    if INJECT_NUM_OVERRIDE is not None:
        FINAL_INJECT_NUM = INJECT_NUM_OVERRIDE
    else:
        FINAL_INJECT_NUM = DIFF_INJECT_NUM

    # Load Data
    dataset = ProcessedDataset(dataset_name=DATASET_NAME, device=device)
    des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, labels, train_idx, val_idx, test_idx = dataset.dataloader()
    train_human_idx = [i for i in train_idx if labels[i] == 0]
    human_global_set = set(int(i) for i in train_human_idx)
    for i in range(labels.shape[0]):
        if int(labels[i].item()) == 0:
            human_global_set.add(i)

    NUM_PROP_SIZE = num_p.shape[1]
    CAT_PROP_SIZE = cat_p.shape[1]
    graph_bundle = (des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, labels)

    dataset_dir = DATASET_DIR_MAP.get(DATASET_NAME.lower(), DATASET_NAME)
    dataset_root = os.environ.get(
        'DIFFBOT_DATASET_ROOT',
        os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'Dataset')),
    )
    stats_file_name = os.path.join(dataset_root, dataset_dir, f'num_properties_meanstd_{DATASET_NAME}.npy')
    if not os.path.exists(stats_file_name):
        stats_file_name = os.path.join(dataset_root, dataset_dir, 'num_properties_meanstd.npy')

    if os.path.exists(stats_file_name):
        num_dict = np.load(stats_file_name, allow_pickle=True).item()
    else:
        num_dict = {}

    # Load Models
    model_prefix = f"model/model_ori_rgcn_{DATASET_NAME}.pth"
    if not os.path.exists(model_prefix):
        model_prefix = 'model/model_ori_rgcn.pth'

    ori_model = oriRGCN(num_prop_size=NUM_PROP_SIZE, cat_prop_size=CAT_PROP_SIZE, embedding_dimension=EMB_DIM).to(device)
    ori_model.load_state_dict(torch.load(model_prefix, map_location=device))
    ori_model.eval()

    encoder_model = encoder(num_prop_size=NUM_PROP_SIZE, cat_prop_size=CAT_PROP_SIZE, embedding_dimension=EMB_DIM).to(device)
    encoder_model.load_state_dict({k: ori_model.state_dict()[k] for k in encoder_model.state_dict().keys()})

    num_dec_model = num_decoder().to(device)
    num_dec_model.load_state_dict(
        torch.load(f'model/model_num_decoder_{DATASET_NAME}.pth', map_location=device) if os.path.exists(
            f'model/model_num_decoder_{DATASET_NAME}.pth') else torch.load('model/model_num_decoder.pth',
                                                                           map_location=device))

    cat_dec_model = cat_decoder(output_dim=CAT_PROP_SIZE).to(device)
    cat_dec_model.load_state_dict(
        torch.load(f'model/model_cat_decoder_{DATASET_NAME}.pth', map_location=device) if os.path.exists(
            f'model/model_cat_decoder_{DATASET_NAME}.pth') else torch.load('model/model_cat_decoder.pth',
                                                                           map_location=device))

    with torch.no_grad():
        target_embedding_features = encoder_model(des_t, tweet_t, num_p, cat_p)

    n_nodes = target_embedding_features.shape[0]
    full_adj_coo = load_adj(edge_idx, n_nodes)
    full_adj_csr = full_adj_coo.tocsr()


    active_victim_names = []

    # Task Assignment
    all_test_bots = [i for i in test_idx if labels[i] == 1]
    if MAX_TARGETS and MAX_TARGETS > 0:
        all_test_bots = all_test_bots[: int(MAX_TARGETS)]
        if rank == 0 and PROFILE_COST_PATH:
            print(f"[profile] max_targets={MAX_TARGETS} -> n_bots={len(all_test_bots)}", flush=True)
    my_targets = all_test_bots[rank::world_size]

    profile_rows = []
    cost_tracker = TargetCostTracker() if PROFILE_COST_PATH else None
    if cost_tracker is not None and rank == 0:
        print(f"[profile] cost logging -> {PROFILE_COST_PATH}", flush=True)

    stats = {name: [0, 0, 0, 0, 0] for name in VICTIM_NAMES}
    initial_predictions = {name: {} for name in VICTIM_NAMES}
    eval_errors = {name: 0 for name in VICTIM_NAMES}
    collateral_stats = {name: empty_collateral_counts() for name in VICTIM_NAMES}

    with torch.no_grad():
        use_subgraph_detect = FORCE_SUBGRAPH_DETECT or edge_idx.shape[1] > LARGE_GRAPH_EDGES
        from victim_registry import is_extended_victim

        for name in VICTIM_NAMES:
            model = load_victim_model(device, CAT_PROP_SIZE, name, NUM_PROP_SIZE, n_nodes, graph_bundle)
            if model is None:
                print(f"[Worker {rank}] skip victim {name} (load failed)")
                continue
            active_victim_names.append(name)
            for bot_idx in my_targets:
                if is_extended_victim(name):
                    is_detected = ext_victims.predict_bot(
                        model, name, des_t, tweet_t, num_p, cat_p, edge_idx, edge_type,
                        bot_idx, n_nodes, device
                    )
                elif use_subgraph_detect:
                    is_detected = _bot_detected_on_subgraph(
                        model, des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, bot_idx, n_nodes, device
                    )
                else:
                    logits = model(des_t, tweet_t, num_p, cat_p, edge_idx, edge_type)
                    is_detected = (logits[int(bot_idx)].argmax().item() == 1)
                initial_predictions[name][int(bot_idx)] = is_detected
                if is_detected:
                    stats[name][0] += 1
            del model
            torch.cuda.empty_cache()

    stealth_victim_models = {}
    if ATTACK_METHOD == "Diffusion":
        stealth_victim_models = ext_victims.load_joint_stealth_victims(
            active_victim_names,
            device,
            CAT_PROP_SIZE,
            NUM_PROP_SIZE,
            DATASET_NAME,
            n_nodes,
            graph_bundle,
        )
        if stealth_victim_models:
            print(
                f"[Worker {rank}] joint stealth fine-tune on: {list(stealth_victim_models.keys())}",
                flush=True,
            )


    dnn_model = None
    diffusion = None
    feat_mean = None
    feat_std = None

    if ATTACK_METHOD == "Diffusion":
        raw_human_feats = target_embedding_features[train_human_idx]
        feat_mean = raw_human_feats.mean(dim=0)
        feat_std = raw_human_feats.std(dim=0) + 1e-6
        input_dim = EMB_DIM
        out_dims = df_args.DNN_dims + [input_dim]
        in_dims = out_dims[::-1]
        dnn_model = DNN(in_dims=in_dims, out_dims=out_dims, emb_size=df_args.DNN_emb_size).to(device)
        diffusion = GaussianDiffusion(ModelMeanType.EPSILON, df_args.noise_schedule, df_args.noise_scale,
                                      df_args.noise_min, df_args.noise_max, df_args.steps, device).to(device)

    surrogate_rgcn = ori_model.forward_classifier
    if cost_tracker is not None:
        wrapped_surrogate = cost_tracker.wrap_surrogate(ori_model.forward_classifier)
        ori_model.forward_classifier = wrapped_surrogate
        surrogate_rgcn = wrapped_surrogate
    degree = torch.tensor(full_adj_csr.sum(1)).flatten().to(device)

    part_dim = int(EMB_DIM / 4)
    num_start, cat_start = part_dim * 2, part_dim * 3

    # Feature Collector for MMD / PCA projection
    collected_inj_num_feats = []
    collected_inj_cat_feats = []
    collected_proj_num_feats = []
    collected_proj_cat_feats = []
    per_target_records = [] if SAVE_PER_TARGET_PATH else None

    # ================= Attack Loop =================
    for idx, target_id in enumerate(my_targets):
        target_id = int(target_id)
        if cost_tracker is not None:
            cost_tracker.begin_target()
        log_every = 50
        if (idx + 1) % log_every == 0:
            print(f"[Worker {rank}] Processing {idx + 1}/{len(my_targets)}", flush=True)

        # --- Dynamic Budget Calculation ---
        target_deg = int(degree[target_id].item())
        avg_deg = degree.mean().item()
        # Budget strategy: Protect stealth of low-degree nodes, guarantee min edges
        budget = int(min(target_deg, max(5, int(avg_deg))))
        if budget < 1:
            budget = 1
        # ----------------------------------

        final_des, final_tweet, final_num, final_cat = des_t, tweet_t, num_p, cat_p
        new_edge_index = edge_idx
        num_new_nodes = 0
        added_types_tensor = None

        if ATTACK_METHOD == "Diffusion":
            dnn_model.eval()
            num_new_nodes = FINAL_INJECT_NUM
            with torch.no_grad():
                initial_logits = ori_model(des_t, tweet_t, num_p, cat_p, edge_idx, edge_type)
                if initial_logits[target_id].argmax().item() == 0: num_new_nodes = 0

            human_candidate_indices = train_idx[labels[train_idx] == 0].cpu().numpy()
            if len(human_candidate_indices) > 50:
                ref_anchors = np.random.choice(human_candidate_indices, 50, replace=False)
            else:
                ref_anchors = human_candidate_indices

            ref_anchor_feats = target_embedding_features[torch.tensor(ref_anchors, device=device)]
            ref_mean_feat = torch.mean(ref_anchor_feats, dim=0).detach()
            ref_std_feat = torch.std(ref_anchor_feats, dim=0).detach() + 1e-6

            def smart_guidance_fn(x_injected):
                dist = (x_injected - ref_mean_feat) ** 2 / ref_std_feat
                loss_stealth_dist = torch.mean(dist)
                loss_consistency = torch.mean((x_injected - ref_mean_feat) ** 2)
                return loss_stealth_dist + loss_consistency

            if num_new_nodes != 0:
                noise = torch.randn(DIFF_POOL_SIZE, EMB_DIM).to(device)
                guidance_fn = smart_guidance_fn if df_args.use_consistency_guidance else None
                sampling_mode = str(getattr(df_args, "sampling_mode", "diffusion")).lower()
                if sampling_mode == "direct_latent":
                    # Equal-step control: optimize clean latents with the same dual guidance
                    # objectives, without the diffusion reverse transition skeleton.
                    z = noise.clone().detach().requires_grad_(True)
                    opt_z = torch.optim.Adam([z], lr=0.05)
                    for _ in range(int(df_args.steps)):
                        opt_z.zero_grad()
                        x = z
                        logits = surrogate_rgcn(
                            x * feat_std + feat_mean,
                            torch.arange(x.shape[0], device=device).repeat(2, 1),
                            torch.zeros(x.shape[0], dtype=torch.long, device=device),
                        )
                        p_human = F.softmax(logits, dim=-1)[:, 0]
                        loss = -p_human.mean()
                        if guidance_fn is not None and df_args.use_consistency_guidance:
                            loss = loss + guidance_fn(x)
                        if not df_args.use_guidance:
                            loss = guidance_fn(x) if (guidance_fn is not None and df_args.use_consistency_guidance) else (x * 0).sum()
                        # consistency-only / dual / none handled via weights above for stealth term:
                        if df_args.use_guidance and float(df_args.guidance_w0) == 0.0 and float(df_args.guidance_alpha) == 0.0:
                            loss = guidance_fn(x) if guidance_fn is not None else (x * 0).sum()
                        elif df_args.use_guidance:
                            w = float(df_args.guidance_w0) + float(df_args.guidance_alpha) * (p_human.mean().detach() - 0.5)
                            loss = -w * p_human.mean()
                            if guidance_fn is not None and df_args.use_consistency_guidance:
                                loss = loss + guidance_fn(x)
                        loss.backward()
                        opt_z.step()
                    norm_candidate_embs = z.detach()
                    candidate_embs = norm_candidate_embs * feat_std + feat_mean
                else:
                    with torch.no_grad():
                        norm_candidate_embs = diffusion.p_sample(
                            dnn_model, noise, df_args.steps, df_args, surrogate_rgcn,
                            consistency_fn=guidance_fn
                        )
                        candidate_embs = norm_candidate_embs * feat_std + feat_mean

                with torch.no_grad():
                    initial_raw_num = num_dec_model(candidate_embs[:, num_start:cat_start])
                    initial_raw_cat = cat_dec_model(candidate_embs[:, cat_start:])
                    initial_raw_cat = (initial_raw_cat > 0.0).float()

                    # Pre-screen the pool before fine-tuning so optimization budget is spent on the most promising samples.
                    pool_size = candidate_embs.shape[0]
                    pool_edge_index = torch.arange(pool_size, device=device).repeat(2, 1)
                    pool_edge_type = torch.zeros(pool_size, dtype=torch.long, device=device)
                    pool_logits = surrogate_rgcn(candidate_embs, pool_edge_index, pool_edge_type)
                    pool_p_human = F.softmax(pool_logits, dim=-1)[:, 0]
                    pool_consistency = consistency_loss_per_sample(candidate_embs, ref_mean_feat, ref_std_feat)
                    pre_scores = normalize_scores(pool_p_human) - normalize_scores(pool_consistency)

                    top_k_opt = min(20, pool_size)
                    preselect_idx = torch.topk(pre_scores, k=top_k_opt).indices

                    # Use the highest-scoring candidate as the representative embedding for shared anchor selection.
                    representative_idx = preselect_idx[0]
                    best_inj_emb = candidate_embs[representative_idx].unsqueeze(0)
                    selected_raw_num = initial_raw_num[preselect_idx]
                    selected_raw_cat = initial_raw_cat[preselect_idx]

                if WIRING_MODE == "gnia_style":
                    active_neighbors_tensor = select_gnia_style_neighbors(
                        target_id, n_nodes, budget, device, full_adj_csr,
                        neighbor_limit=WIRING_NEIGHBOR_LIMIT,
                    )
                elif WIRING_MODE == "target_only":
                    active_neighbors_tensor = torch.tensor([], dtype=torch.long, device=device)
                elif WIRING_MODE == "random_human":
                    active_neighbors_tensor = dice_injection_strategy(
                        target_id, n_nodes, labels, budget, device
                    )
                else:
                    active_neighbors_tensor = select_influential_anchors(
                        best_inj_emb, target_embedding_features, target_id, n_nodes,
                        top_k=budget, device=device,
                        adj_csr=full_adj_csr, labels=labels,
                        score_mode=WIRING_MODE,
                        pool_scope=WIRING_POOL,
                        edge_index=edge_idx,
                    )

                finetune_hops = 1 if DATASET_NAME == "mgtab" else 2
                subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
                    node_idx=target_id, num_hops=finetune_hops, edge_index=edge_idx, relabel_nodes=True, num_nodes=n_nodes
                )
                subset = subset.to(device)
                sub_edge_index = sub_edge_index.to(device)
                sub_edge_type = edge_type[edge_mask].to(device)
                target_map_idx = mapping[0].item()
                num_sub_nodes = subset.shape[0]

                sub_des = des_t[subset]
                sub_tweet = tweet_t[subset]
                sub_num = num_p[subset]
                sub_cat = cat_p[subset]
                fixed_cat_feats = selected_raw_cat.detach()
                if ENABLE_FINE_TUNE:
                    adv_num_feats = selected_raw_num.clone().detach().requires_grad_(True)
                    optimizer_adv = torch.optim.Adam([adv_num_feats], lr=float(os.environ.get("DIFFBOT_FINE_TUNE_LR", FINE_TUNE_LR)))
                else:
                    adv_num_feats = selected_raw_num.clone().detach()

                inj_node_idx_template = num_sub_nodes

                base_new_src, base_new_dst, base_new_types = [], [], []

                base_new_src.extend([target_map_idx, inj_node_idx_template] * 2)
                base_new_dst.extend([inj_node_idx_template, target_map_idx] * 2)
                base_new_types.extend([0, 1, 0, 1])

                for glob_idx in active_neighbors_tensor:
                    match = (subset == glob_idx).nonzero()
                    if match.shape[0] > 0:
                        n_idx = match.item()
                        base_new_src.extend([inj_node_idx_template, n_idx] * 2)
                        base_new_dst.extend([n_idx, inj_node_idx_template] * 2)
                        base_new_types.extend([0, 1, 0, 1])

                single_inj_edge_index = torch.tensor([base_new_src, base_new_dst], dtype=torch.long, device=device)
                single_inj_edge_type = torch.tensor(base_new_types, dtype=torch.long, device=device)
                num_inj_edges = single_inj_edge_index.shape[1]

                def forward_candidate_batch(num_feats_batch, cat_feats_batch):
                    batch = ext_victims.build_injection_finetune_batch(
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
                        CAT_PROP_SIZE,
                        NUM_PROP_SIZE,
                    )
                    full_emb = encoder_model(
                        batch["full_des"], batch["full_tweet"], batch["full_num"], batch["full_cat"]
                    )
                    logits = ori_model.forward_classifier(
                        full_emb, batch["final_edge_index"], batch["final_edge_type"]
                    )
                    batch_logits_target = logits[batch["target_indices"]]
                    batch_logits_inj = logits[batch["inj_indices"]]
                    batch_inj_emb = full_emb[batch["inj_indices"]]
                    batch["_full_emb"] = full_emb
                    return batch_logits_target, batch_logits_inj, batch_inj_emb, batch

                if ENABLE_FINE_TUNE:
                    chunk_size = FINETUNE_CHUNK_SIZE or adv_num_feats.shape[0]
                    for ft_epoch in range(FINE_TUNE_EPOCHS):
                        optimizer_adv.zero_grad()
                        loss_attack_val = 0.0
                        for start in range(0, adv_num_feats.shape[0], chunk_size):
                            chunk_num = adv_num_feats[start:start + chunk_size]
                            chunk_cat = fixed_cat_feats[start:start + chunk_size]
                            with autocast():
                                batch_logits_target, batch_logits_inj, _, finetune_batch = forward_candidate_batch(
                                    chunk_num, chunk_cat
                                )
                                loss_attack = F.relu(
                                    batch_logits_target[:, 1] - batch_logits_target[:, 0] + ext_victims.ATTACK_MARGIN
                                ).mean()
                                stealth_terms = [ext_victims.inj_stealth_loss(batch_logits_inj).mean()]
                                victim_stealth = ext_victims.forward_joint_stealth_victims(
                                    stealth_victim_models,
                                    finetune_batch,
                                    subset,
                                    n_nodes,
                                    target_id,
                                )
                                stealth_terms.extend(victim_stealth.values())
                                loss_stealth = torch.stack(stealth_terms).mean()
                                chunk_loss = loss_attack + ext_victims.STEALTH_WEIGHT * loss_stealth
                                chunk_weight = chunk_num.shape[0] / adv_num_feats.shape[0]
                            scaler.scale(chunk_loss * chunk_weight).backward()
                            loss_attack_val = loss_attack.item()
                        scaler.step(optimizer_adv)
                        if os.environ.get("DIFFBOT_FT_GRAD_CLIP"):
                            torch.nn.utils.clip_grad_norm_([adv_num_feats], float(os.environ["DIFFBOT_FT_GRAD_CLIP"]))
                        scaler.update()
                        if loss_attack_val < 0.01:
                            break

                final_adv_num = clamp_numeric_features(adv_num_feats.detach())

                cand_num_feats = final_adv_num
                cand_cat_feats = fixed_cat_feats

                with torch.no_grad():
                    with autocast():
                        post_logits_target, post_logits_inj, post_inj_emb, finetune_batch = forward_candidate_batch(
                            cand_num_feats, cand_cat_feats
                        )
                    post_attack_loss = F.relu(
                        post_logits_target[:, 1] - post_logits_target[:, 0] + ext_victims.ATTACK_MARGIN
                    )
                    post_stealth_terms = [ext_victims.inj_stealth_loss(post_logits_inj)]
                    victim_post_stealth = ext_victims.forward_joint_stealth_victims_per_sample(
                        stealth_victim_models,
                        finetune_batch,
                        subset,
                        n_nodes,
                        target_id,
                    )
                    post_stealth_terms.extend(victim_post_stealth.values())
                    post_stealth_loss = torch.stack(post_stealth_terms, dim=0).mean(dim=0)
                    post_consistency = consistency_loss_per_sample(
                        post_inj_emb.float(), ref_mean_feat.float(), ref_std_feat.float()
                    )
                    post_scores = -(
                        normalize_scores(post_attack_loss) +
                        normalize_scores(post_stealth_loss) +
                        0.5 * normalize_scores(post_consistency)
                    )
                    final_select_k = min(FINAL_INJECT_NUM, cand_num_feats.shape[0])
                    best_indices = torch.topk(post_scores, k=final_select_k).indices.tolist()

                proj_num = clamp_numeric_features(selected_raw_num[best_indices].detach()).cpu()
                proj_cat = fixed_cat_feats[best_indices].detach().cpu()
                collected_proj_num_feats.append(proj_num)
                collected_proj_cat_feats.append(proj_cat)

                final_inj_des_list, final_inj_tweet_list, final_inj_num_list, final_inj_cat_list = [], [], [], []

                for best_k in best_indices:
                    final_inj_des_list.append(torch.zeros((1, 768), device=device))
                    final_inj_tweet_list.append(torch.zeros((1, 768), device=device))
                    final_inj_num_list.append(cand_num_feats[best_k].unsqueeze(0))
                    final_inj_cat_list.append(cand_cat_feats[best_k].unsqueeze(0))

                final_inj_des = torch.cat(final_inj_des_list, dim=0)
                final_inj_tweet = torch.cat(final_inj_tweet_list, dim=0)
                final_inj_num = torch.cat(final_inj_num_list, dim=0)
                final_inj_cat = torch.cat(final_inj_cat_list, dim=0)

                new_edges_src, new_edges_dst, new_edges_type_list = [], [], []

                for i, best_k in enumerate(best_indices):
                    inj_node_idx = n_nodes + i
                    new_edges_src.extend([target_id, inj_node_idx] * 2)
                    new_edges_dst.extend([inj_node_idx, target_id] * 2)
                    new_edges_type_list.extend([0, 1, 0, 1])

                    for neighbor in active_neighbors_tensor:
                        neighbor = int(neighbor.item())
                        new_edges_src.extend([inj_node_idx, neighbor] * 2)
                        new_edges_dst.extend([neighbor, inj_node_idx] * 2)
                        new_edges_type_list.extend([0, 1, 0, 1])

                added_edges = torch.tensor([new_edges_src, new_edges_dst], dtype=torch.long, device=device)
                new_edge_index = torch.cat([edge_idx, added_edges], dim=1)
                added_types_tensor = torch.tensor(new_edges_type_list, dtype=torch.long, device=device)

                final_des = torch.cat((des_t, final_inj_des), 0)
                final_tweet = torch.cat((tweet_t, final_inj_tweet), 0)
                final_num = torch.cat((num_p, final_inj_num), 0)
                final_cat = torch.cat((cat_p, final_inj_cat), 0)

        # Collect injected features for MMD analysis
        if num_new_nodes > 0:
            inj_num = final_inj_num.detach().cpu().float()
            inj_cat = final_inj_cat.detach().cpu().float()
            if DATASET_NAME == "mgtab":
                inj_num = clamp_numeric_features(inj_num)
            collected_inj_num_feats.append(inj_num)
            collected_inj_cat_feats.append(inj_cat)

        # ================= Evaluation =================
        num_added = new_edge_index.shape[1] - edge_idx.shape[1]

        if num_added > 0:
            if added_types_tensor is not None:
                full_edge_type = torch.cat((edge_type, added_types_tensor), 0)
            else:
                full_edge_type = torch.cat((edge_type, torch.zeros(num_added, dtype=torch.long, device=device)), 0)
        else:
            full_edge_type = edge_type

        eval_subset, eval_edge_index, eval_mapping, eval_edge_mask = k_hop_subgraph(target_id, 2, new_edge_index, True,
                                                                                    final_des.shape[0])
        eval_subset, eval_edge_index = eval_subset.to(device), eval_edge_index.to(device)
        eval_edge_type = full_edge_type[eval_edge_mask].to(device)
        eval_target_idx = eval_mapping[0].item()

        if per_target_records is not None:
            rec = {
                "target_id": target_id,
                "degree": target_deg,
                "detected_before": {},
                "flipped": {},
                "pred_after": {},
            }

        for v_name in active_victim_names:
            v_model = load_victim_model(device, CAT_PROP_SIZE, v_name, NUM_PROP_SIZE, n_nodes, graph_bundle)
            if v_model is None:
                continue
            try:
                want_logits = ENABLE_COLLATERAL
                eval_out = ext_victims.eval_attack(
                    v_model, v_name, final_des, final_tweet, final_num, final_cat,
                    eval_subset, eval_edge_index, eval_edge_type, eval_target_idx,
                    n_nodes, num_new_nodes, device,
                    return_logits=want_logits,
                )
                if want_logits:
                    pred_target, stealth_hits, stealth_total, after_logits = eval_out
                else:
                    pred_target, stealth_hits, stealth_total = eval_out
                    after_logits = None
                stats[v_name][2] += stealth_hits
                stats[v_name][4] += stealth_total
                if pred_target == 1:
                    stats[v_name][1] += 1
                if initial_predictions[v_name].get(target_id) is True and pred_target == 0:
                    stats[v_name][3] += 1
                if per_target_records is not None:
                    det_before = bool(initial_predictions[v_name].get(target_id, False))
                    rec["detected_before"][v_name] = det_before
                    rec["pred_after"][v_name] = int(pred_target)
                    rec["flipped"][v_name] = bool(det_before and pred_target == 0)
                if cost_tracker is not None:
                    cost_tracker.victim_queries += 1

                if ENABLE_COLLATERAL and after_logits is not None:
                    before = ext_victims.subgraph_hard_preds(
                        v_model, v_name, des_t, tweet_t, num_p, cat_p,
                        edge_idx, edge_type, target_id, n_nodes, device,
                    )
                    after = ext_victims.preds_from_eval_logits(eval_subset, after_logits)
                    piece = score_non_target_flips(
                        before, after, target_id=target_id, n_nodes=n_nodes
                    )
                    merge_collateral(collateral_stats[v_name], piece)
            except Exception as exc:
                eval_errors[v_name] += 1
                if eval_errors[v_name] <= 3:
                    print(f"[Worker {rank}] eval failed victim={v_name} target={target_id}: {exc}", flush=True)
            finally:
                del v_model
                torch.cuda.empty_cache()

        if per_target_records is not None:
            per_target_records.append(rec)

        if cost_tracker is not None:
            profile_rows.append(cost_tracker.end_target(target_id))

        if (idx + 1) % 50 == 0: torch.cuda.empty_cache()

    # Pass collected features to the main process
    worker_inj_feats = torch.cat(collected_inj_num_feats, dim=0) if len(collected_inj_num_feats) > 0 else torch.tensor(
        [])
    worker_inj_cat_feats = torch.cat(collected_inj_cat_feats, dim=0) if len(collected_inj_cat_feats) > 0 else torch.tensor(
        [])
    worker_proj_num_feats = torch.cat(collected_proj_num_feats, dim=0) if len(collected_proj_num_feats) > 0 else torch.tensor(
        [])
    worker_proj_cat_feats = torch.cat(collected_proj_cat_feats, dim=0) if len(collected_proj_cat_feats) > 0 else torch.tensor(
        [])
    result_queue.put((
        stats,
        len(my_targets),
        worker_inj_feats,
        worker_inj_cat_feats,
        worker_proj_num_feats,
        worker_proj_cat_feats,
        eval_errors,
        collateral_stats,
        profile_rows,
        per_target_records or [],
    ))
    print(f"[Worker {rank} Finished]")


def summarize_attack_results(final_stats, total_targets):
    """Return per-victim metrics used in paper tables."""
    summary = {}
    for name in final_stats.keys():
        if name not in final_stats or total_targets <= 0:
            continue
        detected = final_stats[name][0]
        asr_all = final_stats[name][3] / total_targets * 100
        asr_detected = (final_stats[name][3] / detected * 100) if detected > 0 else 0.0
        stealth_denom = final_stats[name][4]
        stealth = (final_stats[name][2] / stealth_denom * 100) if stealth_denom > 0 else 0.0
        summary[name] = {
            "orig_acc": detected / total_targets * 100,
            "after_acc": final_stats[name][1] / total_targets * 100,
            "asr": asr_all,
            "asr_detected_only": asr_detected,
            "stealth": stealth,
            "detected_before": detected,
        }
    return summary


def main(runtime_cfg=None):
    if runtime_cfg is not None:
        apply_runtime_config(runtime_cfg)

    world_size = len(GPU_IDS)
    mp.set_start_method('spawn', force=True)
    manager = mp.Manager()
    result_queue = manager.Queue()
    mp.spawn(run_worker, args=(world_size, GPU_IDS, result_queue), nprocs=world_size, join=True)

    final_stats = {k: [0] * 5 for k in VICTIM_NAMES}
    total_eval_errors = {k: 0 for k in VICTIM_NAMES}
    final_collateral = {k: empty_collateral_counts() for k in VICTIM_NAMES}
    total_targets = 0
    all_inj_feats_list = []
    all_inj_cat_feats_list = []
    all_proj_num_feats_list = []
    all_proj_cat_feats_list = []
    all_profile_rows = []
    all_per_target_records = []

    while not result_queue.empty():
        payload = result_queue.get()
        if len(payload) >= 10:
            (
                w_stats,
                w_count,
                w_inj_feats,
                w_inj_cat_feats,
                w_proj_num_feats,
                w_proj_cat_feats,
                w_eval_errors,
                w_collateral,
                w_profile_rows,
                w_per_target_records,
            ) = payload[:10]
        elif len(payload) == 9:
            w_stats, w_count, w_inj_feats, w_inj_cat_feats, w_proj_num_feats, w_proj_cat_feats, w_eval_errors, w_collateral, w_profile_rows = payload
            w_per_target_records = []
        elif len(payload) == 8:
            w_stats, w_count, w_inj_feats, w_inj_cat_feats, w_proj_num_feats, w_proj_cat_feats, w_eval_errors, w_collateral = payload
            w_profile_rows = []
            w_per_target_records = []
        else:
            # Backward-compatible worker tuple without collateral.
            w_stats, w_count, w_inj_feats, w_inj_cat_feats, w_proj_num_feats, w_proj_cat_feats, w_eval_errors = payload[:7]
            w_collateral = payload[7] if len(payload) > 7 else {}
            w_profile_rows = payload[8] if len(payload) > 8 else []
            w_per_target_records = payload[9] if len(payload) > 9 else []
        total_targets += w_count
        if w_inj_feats.numel() > 0:
            all_inj_feats_list.append(w_inj_feats)
        if w_inj_cat_feats.numel() > 0:
            all_inj_cat_feats_list.append(w_inj_cat_feats)
        if w_proj_num_feats.numel() > 0:
            all_proj_num_feats_list.append(w_proj_num_feats)
        if w_proj_cat_feats.numel() > 0:
            all_proj_cat_feats_list.append(w_proj_cat_feats)
        for k, v in w_stats.items():
            for i in range(5):
                final_stats[k][i] += v[i]
        for k, v in w_eval_errors.items():
            total_eval_errors[k] = total_eval_errors.get(k, 0) + v
        for k, v in w_collateral.items():
            if k not in final_collateral:
                final_collateral[k] = empty_collateral_counts()
            merge_collateral(final_collateral[k], v)
        all_profile_rows.extend(w_profile_rows)
        all_per_target_records.extend(w_per_target_records)

    if SAVE_PER_TARGET_PATH and all_per_target_records:
        inject_k = INJECT_NUM_OVERRIDE
        if inject_k is None:
            if ATTACK_METHOD == "Diffusion":
                inject_k = DIFF_INJECT_NUM
            else:
                inject_k = DIFF_INJECT_NUM
        meta = {
            "dataset": DATASET_NAME,
            "attack_method": ATTACK_METHOD,
            "seed": seed,
            "surrogate": "oriRGCN",
            "inject_num": inject_k,
            "gnia_apply_constraints": False,
            "victims": list(VICTIM_NAMES),
        }
        write_per_target_log(SAVE_PER_TARGET_PATH, meta, all_per_target_records)
        print(f"[per-target] wrote {SAVE_PER_TARGET_PATH} ({len(all_per_target_records)} records)", flush=True)

    if PROFILE_COST_PATH and all_profile_rows:
        inject_k = INJECT_NUM_OVERRIDE if INJECT_NUM_OVERRIDE is not None else DIFF_INJECT_NUM
        meta = {
            "dataset": DATASET_NAME,
            "attack_method": ATTACK_METHOD,
            "seed": seed,
            "inject_num": inject_k,
            "victims": list(VICTIM_NAMES),
            "device": f"cuda:{GPU_IDS[0]}",
            "victim_queries_precheck": total_targets * len(VICTIM_NAMES),
        }
        write_cost_profile(PROFILE_COST_PATH, meta, all_profile_rows)
        print(f"[profile] wrote {PROFILE_COST_PATH}", flush=True)

    print(f"\n================ [{ATTACK_METHOD}] Evaluation Results ================")
    print(f"Total Targets Processed: {total_targets}")
    print(f"{'Model':<12} | {'Orig Acc (%)':<15} | {'After Acc (%)':<15} | {'Stealth (%)':<15} | {'ASR (%)':<15}")
    print("-" * 85)

    for name in final_stats.keys():
        if total_targets > 0:
            orig_acc = (final_stats[name][0] / total_targets) * 100
            after_acc = (final_stats[name][1] / total_targets) * 100
            asr = (final_stats[name][3] / total_targets) * 100
            stealth = (final_stats[name][2] / final_stats[name][4] * 100) if final_stats[name][4] > 0 else 0.0

            print(f"{name:<12} | {orig_acc:<15.2f} | {after_acc:<15.2f} | {stealth:<15.2f} | {asr:<15.2f}")
        else:
            print(f"{name:<12} | N/A | N/A | N/A | N/A")
    print("=" * 85)
    if total_targets > 0 and any(total_eval_errors.values()):
        print("[Warning] Victim eval failures during attack loop:")
        for name, count in total_eval_errors.items():
            if count > 0:
                print(f"  {name}: {count}/{total_targets} targets failed eval")

    collateral_summary = {}
    if ENABLE_COLLATERAL:
        print("\n---------------- Collateral (2-hop non-targets) ----------------")
        for name, counts in final_collateral.items():
            collateral_summary[name] = summarize_collateral(counts)
            s = collateral_summary[name]
            flip = s["flip_rate_pct"]
            b2h = s["bot_to_human_rate_pct"]
            h2b = s["human_to_bot_rate_pct"]
            flip_s = f"{flip:.3f}%" if flip is not None else "n/a"
            b2h_s = f"{b2h:.3f}%" if b2h is not None else "n/a"
            h2b_s = f"{h2b:.3f}%" if h2b is not None else "n/a"
            print(
                f"{name:<12} | scored={s['n_scored']:<6} | flipped={s['n_changed']:<5} | "
                f"flip={flip_s:<10} | bot→human={b2h_s:<10} | human→bot={h2b_s}"
            )
        print("=" * 85)

    # Calculate MMD Distance for Feature Realism
    if len(all_inj_feats_list) > 0:
        all_inj_feats = torch.cat(all_inj_feats_list, dim=0).float()
        all_inj_cat = (
            torch.cat(all_inj_cat_feats_list, dim=0).float()
            if len(all_inj_cat_feats_list) > 0
            else None
        )

        projection_path = os.environ.get("SAVE_PROJECTION")
        if projection_path:
            import numpy as np
            os.makedirs(os.path.dirname(projection_path) or ".", exist_ok=True)
            if len(all_proj_num_feats_list) > 0:
                proj_num = torch.cat(all_proj_num_feats_list, dim=0).float()
                proj_cat = torch.cat(all_proj_cat_feats_list, dim=0).float() if len(all_proj_cat_feats_list) > 0 else None
            else:
                proj_num = all_inj_feats
                proj_cat = all_inj_cat
            payload = {"inj_num": proj_num.numpy()}
            if proj_cat is not None:
                payload["inj_cat"] = proj_cat.numpy()
            np.savez_compressed(projection_path, **payload)
            finite = int(torch.isfinite(proj_num).all(dim=1).sum().item())
            print(f"[Projection] Saved {proj_num.shape[0]} rows ({finite} finite num rows) -> {projection_path}")

        # [New Mechanism]: Filter out NaN or Inf anomalous features caused by gradient explosion
        valid_mask = torch.isfinite(all_inj_feats).all(dim=1)
        clean_inj_feats = all_inj_feats[valid_mask]

        if clean_inj_feats.shape[0] == 0:
            print("\n[Warning] All generated features became NaN! Please lower FINE_TUNE_LR in configurations.")
        else:
            if clean_inj_feats.shape[0] < all_inj_feats.shape[0]:
                invalid_count = all_inj_feats.shape[0] - clean_inj_feats.shape[0]
                print(f"\n[Info] Filtered out {invalid_count} invalid (NaN/Inf) features due to extreme gradients.")

            # Load Real Human Numerical Features
            dataset = ProcessedDataset(dataset_name=DATASET_NAME, device=torch.device('cpu'))
            _, _, num_p, _, _, _, labels, train_idx, _, _ = dataset.dataloader()
            human_idx = [i for i in train_idx if labels[i] == 0]
            real_human_num = num_p[human_idx].float()

            # Z-Score Normalization before MMD to ensure fairness across different scales
            mean = real_human_num.mean(dim=0)
            std = real_human_num.std(dim=0) + 1e-6
            norm_human = (real_human_num - mean) / std
            norm_inj = (clean_inj_feats - mean) / std

            mmd_score = compute_mmd(norm_inj, norm_human)
            print(f"\n[Feature Realism Test] MMD Score (Injected vs. Real Humans): {mmd_score:.4f}")
            print(
                "(Lower MMD means the generated features are closer to the real human distribution and thus more stealthy)")
            print("=" * 85)

    summary = summarize_attack_results(final_stats, total_targets)
    save_path = runtime_cfg.get("save_results", "") if runtime_cfg else ""
    if save_path:
        payload = {
            "dataset": DATASET_NAME,
            "attack_method": ATTACK_METHOD,
            "seed": seed,
            "wiring_mode": WIRING_MODE,
            "wiring_pool": WIRING_POOL,
            "variant": runtime_cfg.get("variant_tag", "custom"),
            "use_guidance": df_args.use_guidance,
            "use_consistency_guidance": df_args.use_consistency_guidance,
            "enable_fine_tune": ENABLE_FINE_TUNE,
            "protocol": {
                "k": INJECT_NUM_OVERRIDE if INJECT_NUM_OVERRIDE is not None else None,
                "inference_scope": "2hop",
                "force_subgraph_detect": FORCE_SUBGRAPH_DETECT,
            },
            "total_targets": total_targets,
            "max_targets": MAX_TARGETS,
            "enable_collateral": ENABLE_COLLATERAL,
            "metrics": summary,
        }
        if ENABLE_COLLATERAL:
            payload["collateral"] = collateral_summary
            payload["collateral_counts"] = final_collateral
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[Results] Saved summary -> {save_path}")
    return summary


if __name__ == '__main__':
    cfg = parse_cli()
    apply_runtime_config(cfg)
    main(cfg)
