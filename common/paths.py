import os

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_ROOT = os.environ.get(
    "DIFFBOT_DATASET_ROOT",
    os.path.normpath(os.path.join(REPO_ROOT, "..", "Dataset")),
)

DATASET_FOLDER = {
    "twi20": "twi_bot20",
    "cresci15": "cresci-15",
    "Cresci-15": "cresci-15",
    "mgtab": "mgtab",
}


def dataset_root(name: str) -> str:
    return os.path.join(DATASET_ROOT, DATASET_FOLDER.get(name, name))
