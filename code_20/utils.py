import torch
import numpy as np
import scipy.sparse as sp
from torch import nn
import random

def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.kaiming_uniform_(m.weight)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def load_adj(edge_index, num_nodes):
    source_id = edge_index[0].cpu()
    target_id = edge_index[1].cpu()
    data = np.ones(len(source_id))
    adj_matrix = sp.coo_matrix((data, (source_id, target_id)), shape=(num_nodes, num_nodes))
    return adj_matrix

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def normalize_tensor(sp_adj_tensor):
    edge_index = sp_adj_tensor.coalesce().indices()
    edge_weight = sp_adj_tensor.coalesce().values()
    shape = sp_adj_tensor.shape
    row, col = edge_index
    deg = torch.sparse.sum(sp_adj_tensor, 1).to_dense().flatten()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    values = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    return torch.sparse.FloatTensor(edge_index, values, shape)

def gen_extend_edge_index(edge_index, adj_tensor, disc_score, masked_score_idx, device):
    n = adj_tensor.shape[0]
    # [Fix] 确保 1D
    mask = disc_score.reshape(-1) > 0.5
    new_edges_indices = masked_score_idx[0, mask].view(-1)

    if len(new_edges_indices) == 0:
        return edge_index

    injected_node_idx = torch.tensor([n] * len(new_edges_indices), device=device).view(-1)
    new_row = torch.cat([injected_node_idx, new_edges_indices])
    new_col = torch.cat([new_edges_indices, injected_node_idx])
    new_edges = torch.stack([new_row, new_col], dim=0)
    return torch.cat([edge_index, new_edges], dim=1)