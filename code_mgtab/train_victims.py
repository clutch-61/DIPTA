import torch
import torch.nn as nn
from Dataset import ProcessedDataset
from model import BotRGT
from utils import accuracy, init_weights, setup_seed
import os

# ================= Global Configuration =================
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
lr = 1e-2
weight_decay = 5e-2
epochs = 100
seed = 904

# Unified Dataset Switch
DATASET_NAME = "mgtab"  # Options: "twi20", "cresci15", "mgtab"


def train_model(model_name, model_class, dataset_data, num_prop_size, cat_prop_size):
    setup_seed(seed)
    print(f"\nTraining {model_name} on {DATASET_NAME}...")

    des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, labels, train_idx, val_idx, test_idx = dataset_data

    # Dynamic parameter matching based on model architecture
    if model_name in ["HGT", "SimpleHGN", "RGT"]:
        model = model_class(numeric_num=num_prop_size, cat_num=cat_prop_size).to(device)
    else:
        model = model_class(num_prop_size=num_prop_size, cat_prop_size=cat_prop_size).to(device)

    model.apply(init_weights)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = 0
    save_path = f'model/model_{model_name}_{DATASET_NAME}.pth'

    for epoch in range(epochs):
        model.train()
        output = model(des_t, tweet_t, num_p, cat_p, edge_idx, edge_type)
        loss = loss_fn(output[train_idx], labels[train_idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            output = model(des_t, tweet_t, num_p, cat_p, edge_idx, edge_type)
            acc_val = accuracy(output[val_idx], labels[val_idx])

        if (epoch + 1) % 10 == 0:
            print(f'Epoch: {epoch + 1:03d}, Loss: {loss.item():.4f}, Val Acc: {acc_val:.4f}')

        if acc_val > best_val_acc:
            best_val_acc = acc_val
            torch.save(model.state_dict(), save_path)

    print(f"{model_name} Training Finished. Best Val Acc: {best_val_acc:.4f}")


def main():
    if not os.path.exists('model'):
        os.makedirs('model')

    dataset = ProcessedDataset(dataset_name=DATASET_NAME, device=device)
    data = dataset.dataloader()

    # Detect feature dimensions dynamically
    NUM_PROP_SIZE = data[2].shape[1]
    CAT_PROP_SIZE = data[3].shape[1]

    train_model("RGT", BotRGT, data, NUM_PROP_SIZE, CAT_PROP_SIZE)


if __name__ == '__main__':
    main()
