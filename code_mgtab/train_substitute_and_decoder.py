import torch
from torch import nn
from Dataset import ProcessedDataset
from model import oriRGCN, encoder, num_decoder, cat_decoder
from utils import setup_seed, init_weights
import os

# ================= Global Configuration =================
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
lr = 1e-2
epochs_substitute = 100
epochs_decoder = 500
seed = 904
EMB_DIM = 128

# Unified Dataset Switch
DATASET_NAME = "mgtab"  # Options: "twi20", "cresci15", "mgtab"


def main():
    setup_seed(seed)
    if not os.path.exists('model'):
        os.makedirs('model')

    dataset = ProcessedDataset(dataset_name=DATASET_NAME, device=device)
    des_t, tweet_t, num_p, cat_p, edge_idx, edge_type, labels, train_idx, val_idx, test_idx = dataset.dataloader()

    # Dynamically detect feature dimensions
    NUM_PROP_SIZE = num_p.shape[1]
    CAT_PROP_SIZE = cat_p.shape[1]

    # ==========================================
    # STEP 1: Training Substitute Model (oriRGCN)
    # ==========================================
    print("\n" + "=" * 40)
    print(f"STEP 1: Training Substitute Model (oriRGCN) for {DATASET_NAME}...")
    print("=" * 40)

    model = oriRGCN(num_prop_size=NUM_PROP_SIZE, cat_prop_size=CAT_PROP_SIZE, embedding_dimension=EMB_DIM).to(device)
    model.apply(init_weights)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)

    best_val_acc = 0
    save_path_substitute = f'model/model_ori_rgcn_{DATASET_NAME}.pth'

    for epoch in range(epochs_substitute):
        model.train()
        output = model(des_t, tweet_t, num_p, cat_p, edge_idx, edge_type)
        loss = loss_fn(output[train_idx], labels[train_idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            output = model(des_t, tweet_t, num_p, cat_p, edge_idx, edge_type)
            preds = output[val_idx].argmax(1)
            acc_val = (preds == labels[val_idx]).float().mean()

        if acc_val > best_val_acc:
            best_val_acc = acc_val
            torch.save(model.state_dict(), save_path_substitute)

        if (epoch + 1) % 10 == 0:
            print(f'Substitute Epoch: {epoch + 1:03d}, Loss: {loss.item():.4f}, Val Acc: {acc_val:.4f}')

    print(f"Substitute Model Trained. Best Val Acc: {best_val_acc:.4f}")
    print(f"Model saved to '{save_path_substitute}'")

    # ==========================================
    # STEP 2: Training Attribute Decoders
    # ==========================================
    print("\n" + "=" * 40)
    print("STEP 2: Training Attribute Decoders...")
    print("=" * 40)

    model_best = oriRGCN(num_prop_size=NUM_PROP_SIZE, cat_prop_size=CAT_PROP_SIZE, embedding_dimension=EMB_DIM).to(device)
    if os.path.exists(save_path_substitute):
        model_best.load_state_dict(torch.load(save_path_substitute, map_location=device))
    else:
        print("Warning: Saved model not found, using current model weights.")
        model_best = model

    model_best.eval()

    enc_model = encoder(num_prop_size=NUM_PROP_SIZE, cat_prop_size=CAT_PROP_SIZE, embedding_dimension=EMB_DIM).to(device)
    model_dict = model_best.state_dict()
    enc_dict = enc_model.state_dict()
    for k in enc_dict.keys():
        if k in model_dict:
            enc_dict[k] = model_dict[k]
    enc_model.load_state_dict(enc_dict)

    with torch.no_grad():
        features = enc_model(des_t, tweet_t, num_p, cat_p)
        part_dim = int(EMB_DIM / 4)
        num_start = part_dim * 2
        cat_start = part_dim * 3

        num_emb = features[:, num_start:cat_start].detach()
        cat_emb = features[:, cat_start:].detach()

    print("--> Training Numeric Decoder...")
    num_dec = num_decoder(output_dim=NUM_PROP_SIZE).to(device)
    num_dec.apply(init_weights)
    opt_num = torch.optim.Adam(num_dec.parameters(), lr=lr)

    save_path_num_dec = f'model/model_num_decoder_{DATASET_NAME}.pth'

    for epoch in range(epochs_decoder):
        num_dec.train()
        pred_num = num_dec(num_emb)
        loss = torch.mean(torch.abs(pred_num - num_p))

        opt_num.zero_grad()
        loss.backward()
        opt_num.step()

        if (epoch + 1) % 100 == 0:
            print(f"Num Decoder Epoch {epoch + 1}, Loss: {loss.item():.4f}")

    torch.save(num_dec.state_dict(), save_path_num_dec)

    print("--> Training Categorical Decoder...")
    cat_dec = cat_decoder(output_dim=CAT_PROP_SIZE).to(device)
    cat_dec.apply(init_weights)
    opt_cat = torch.optim.Adam(cat_dec.parameters(), lr=lr)

    save_path_cat_dec = f'model/model_cat_decoder_{DATASET_NAME}.pth'

    for epoch in range(epochs_decoder):
        cat_dec.train()
        pred_cat = cat_dec(cat_emb)
        loss = torch.mean(torch.abs(pred_cat - cat_p))

        opt_cat.zero_grad()
        loss.backward()
        opt_cat.step()

        if (epoch + 1) % 100 == 0:
            print(f"Cat Decoder Epoch {epoch + 1}, Loss: {loss.item():.4f}")

    torch.save(cat_dec.state_dict(), save_path_cat_dec)
    print("All Decoders Trained and Saved.")


if __name__ == '__main__':
    main()
