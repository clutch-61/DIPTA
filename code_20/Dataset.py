import torch
import os
from torch.utils.data import Dataset


class ProcessedDataset(Dataset):
    """
    Unified Dataset Loader for TwiBot-20.
    Automatically handles path routing and dimension detection.
    """

    def __init__(
        self,
        dataset_name="twi20",
        base_dir=os.environ.get(
            "DIFFBOT_DATASET_ROOT",
            os.path.normpath(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "Dataset")),
        ),
        device='cpu',
    ):
        self.dataset_name = dataset_name
        self.device = device
        # Changed to twi_bot20 folder
        self.root = os.path.join(base_dir, "twi_bot20")

    def dataloader(self):
        print(f"[Dataset] Loading data from {self.root}...")

        des_tensor = torch.load(os.path.join(self.root, "des_tensor.pt"), map_location=self.device)
        tweets_tensor = torch.load(os.path.join(self.root, "tweets_tensor.pt"), map_location=self.device)
        num_prop = torch.load(os.path.join(self.root, "num_properties_tensor.pt"), map_location=self.device)
        cat_prop = torch.load(os.path.join(self.root, "cat_properties_tensor.pt"), map_location=self.device)

        edge_index = torch.load(os.path.join(self.root, "edge_index.pt"), map_location=self.device)
        edge_type = torch.load(os.path.join(self.root, "edge_type.pt"), map_location=self.device)
        labels = torch.load(os.path.join(self.root, "label.pt"), map_location=self.device)

        train_idx = torch.load(os.path.join(self.root, "train_idx.pt"), map_location=self.device)
        val_idx = torch.load(os.path.join(self.root, "val_idx.pt"), map_location=self.device)
        test_idx = torch.load(os.path.join(self.root, "test_idx.pt"), map_location=self.device)

        print("[Dataset] Data loaded successfully.")
        print(f"[Dataset] Nodes: {des_tensor.shape[0]}, Edges: {edge_index.shape[1]}")

        cat_dim = cat_prop.shape[1]
        print(f"[Dataset] Detected Categorical Dimension: {cat_dim}")

        return des_tensor, tweets_tensor, num_prop, cat_prop, edge_index, edge_type, labels, train_idx, val_idx, test_idx