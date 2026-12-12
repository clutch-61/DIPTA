import os
import sys
from typing import Optional


def bootstrap(code_dir: Optional[str] = None) -> None:
    common_root = os.path.dirname(os.path.abspath(__file__))
    for path in (common_root, code_dir):
        if path and path not in sys.path:
            sys.path.insert(0, path)


def normalize_victim_name(name: str) -> str:
    return name


def is_extended_victim(name: str) -> bool:
    return False


def checkpoint_path(victim_name: str, dataset_name: str, model_dir: str = "model") -> str:
    return os.path.join(model_dir, f"model_{victim_name}_{dataset_name}.pth")


def build_new_victim(*args, **kwargs):
    raise NotImplementedError("Extended victims are not included in the core release.")


def load_victim_checkpoint(
    model,
    victim_name: str,
    dataset_name: str,
    model_dir: str = "model",
    graph_data=None,
) -> bool:
    import torch

    path = checkpoint_path(victim_name, dataset_name, model_dir=model_dir)
    if not os.path.exists(path):
        return False
    state = torch.load(path, map_location=next(model.parameters()).device)
    model.load_state_dict(state, strict=False)
    model.eval()
    return True


def default_surrogate_for(victim_name: str) -> str:
    return "oriRGCN"
