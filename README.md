# DIPTA

Official release for **Distribution-Aware Black-Box Node Injection against GNN-Based Social Bot Detectors**.

This repository contains the source code to reproduce the **DIPTA main RGT results** in the paper:

- 3 datasets: Cresci-2015, MGTAB, TwiBot-20
- Attack: DIPTA (Diffusion-based, distribution-aware node injection)
- Unified protocol: `k=5`, RGT victim, target-centered 2-hop inference

## Repository layout

```text
DIPTA_release/
├── common/                 # cost profiling, per-target logs, victim utilities
├── scripts/
│   ├── run_main_results.py
│   └── aggregate_main_results.py
├── code_15/                # Cresci-2015
├── code_20/                # TwiBot-20
└── code_mgtab/             # MGTAB
```

Each dataset directory contains:

| File | Role |
|---|---|
| `run_attack.py` | DIPTA attack runner (`--attack-method Diffusion`) |
| `train_victims.py` | Train RGT victim |
| `train_substitute_and_decoder.py` | Train substitute + decoders |
| `Dataset.py`, `model.py`, `layer.py`, `diffusion_core.py` | Core data and models |
| `link_strategy.py` | Anchor selection and wiring (including ablation modes) |
| `extended_victims.py`, `collateral_metrics.py` | RGT evaluation helpers |
| `model/` | Checkpoint directory |

## Environment

- Python 3.9+
- PyTorch 2.x + CUDA
- PyTorch Geometric 2.5+

```bash
pip install -r requirements.txt
```

## Dataset preparation

Place the processed datasets under a common root:

```text
Dataset/
├── cresci-15/
├── twi_bot20/
└── mgtab/
```

```bash
export DIFFBOT_DATASET_ROOT=/path/to/Dataset
```

## Pretrained checkpoints

Pretrained weights are not included in this repository due to file size limits. You can either train them locally (see below) or download the released checkpoint bundle (**coming soon**).

Place the following files under each dataset's `model/` directory:

| File | Purpose |
|---|---|
| `model_RGT_{dataset}.pth` | RGT victim |
| `model_ori_rgcn_{dataset}.pth` | DIPTA substitute |
| `model_num_decoder_{dataset}.pth` | numeric feature decoder |
| `model_cat_decoder_{dataset}.pth` | categorical feature decoder |

where `{dataset}` is `cresci15`, `twi20`, or `mgtab`.

Train locally:

```bash
cd code_20   # or code_15 / code_mgtab
python train_victims.py
python train_substitute_and_decoder.py
```

## Run DIPTA

From a dataset directory:

```bash
cd code_20
python run_attack.py --dataset twi20 --attack-method Diffusion --seed 904 \
  --gpus 0 --victims RGT --inject-num 5 --force-subgraph-detect \
  --save-results results/main_rgt/twi20/DIPTA_k5_seed904.json
```

## Reproduce the main table

```bash
export DIFFBOT_DATASET_ROOT=/path/to/Dataset
python scripts/run_main_results.py --gpus 0 --workers 1
```

Useful options:

- `--datasets cresci15,mgtab,twi20`
- `--seeds 904,607`
- `--overwrite`
- `--dry-run`

Results are written to:

```text
code_20/results/main_rgt/{dataset}/DIPTA_k5_seed{seed}.json
code_20/results/main_rgt/summary.json
```

Aggregate only:

```bash
python scripts/aggregate_main_results.py
```
