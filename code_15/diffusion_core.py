import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import math
import enum
from torch.utils.data import DataLoader, TensorDataset


# ================= DNN Model (用于去噪) =================
def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
        timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class DNN(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, time_type="cat", norm=False, dropout=0.5):
        super(DNN, self).__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.norm = norm
        self.emb_layer = nn.Linear(self.time_emb_dim, self.time_emb_dim)

        in_dims_temp = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]
        out_dims_temp = self.out_dims

        self.in_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])])
        self.out_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims_temp[:-1], out_dims_temp[1:])])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, timesteps):
        time_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        emb = self.emb_layer(time_emb)
        if self.norm: x = F.normalize(x)
        x = self.drop(x)
        h = torch.cat([x, emb], dim=-1)
        for layer in self.in_layers:
            h = torch.tanh(layer(h))
        for i, layer in enumerate(self.out_layers):
            h = layer(h)
            if i != len(self.out_layers) - 1: h = torch.tanh(h)
        return h


# ================= Gaussian Diffusion =================
class ModelMeanType(enum.Enum):
    START_X = enum.auto()
    EPSILON = enum.auto()


class GaussianDiffusion(nn.Module):
    def __init__(self, mean_type, noise_schedule, noise_scale, noise_min, noise_max, steps, device):
        super(GaussianDiffusion, self).__init__()
        self.mean_type = mean_type
        self.steps = steps
        self.device = device

        # Beta Schedule
        if noise_schedule == "linear":
            self.betas = torch.tensor(np.linspace(noise_scale * noise_min, noise_scale * noise_max, steps),
                                      dtype=torch.float32).to(device)
        else:  # linear-var
            start, end = noise_scale * noise_min, noise_scale * noise_max
            alpha_bar = 1 - np.linspace(start, end, steps)
            betas = []
            betas.append(1 - alpha_bar[0])
            for i in range(1, steps): betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], 0.999))
            self.betas = torch.tensor(np.array(betas), dtype=torch.float32).to(device)

        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, axis=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        # Posterior
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        self.posterior_variance = self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef1 = self.betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        if noise is None: noise = torch.randn_like(x_start)
        return (self._extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def p_sample(self, model, x_start, steps, args, surrogate_model,
                 consistency_fn=None,  # [新增] 一致性/分布引导函数
                 x0_truth=None,
                 snapshot_steps=None,
                 snapshots=None):
        x_t = x_start
        indices = list(range(self.steps))[::-1]

        for i in indices:
            t = torch.tensor([i] * x_t.shape[0]).to(x_t.device)
            model_output = model(x_t, t)

            # Predict x_0
            pred_xstart = (self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                           self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * model_output)

            # Guidance
            if args.use_guidance and i % args.guidance_step_freq == 0:
                with torch.enable_grad():
                    x_in = pred_xstart.detach().requires_grad_(True)

                    # 1. Stealth Guidance (隐蔽性引导: 使得节点在自环下被判为人类)
                    batch_size = x_t.shape[0]
                    edge_index = torch.arange(batch_size, device=x_t.device).repeat(2, 1)
                    edge_type = torch.zeros(batch_size, dtype=torch.long, device=x_t.device)

                    out = surrogate_model(x_in, edge_index, edge_type)
                    # 目标: Label 0 (Human) 的概率最大化
                    p_human = F.softmax(out, dim=-1)[:, 0]
                    grad_stealth = torch.autograd.grad(p_human.sum(), x_in)[0]

                    # 2. Consistency/Anchor Guidance (一致性引导)
                    grad_consistency = torch.zeros_like(x_in)
                    use_cons = getattr(args, "use_consistency_guidance", True)
                    if use_cons and consistency_fn is not None:
                        # 计算一致性损失 (希望越小越好)
                        loss_cons = consistency_fn(x_in)
                        if loss_cons.requires_grad:
                            # 我们要最小化 Loss，所以梯度方向是 -grad
                            # 但为了统一加法，这里先算出 grad，后面减去
                            grad_consistency = torch.autograd.grad(loss_cons, x_in)[0]

                    # 3. 动态权重与融合
                    # w_stealth: 如果当前生成的很像 Bot (p_human 小)，加大隐蔽性修正
                    w_stealth = args.guidance_w0 + args.guidance_alpha * (p_human - 0.5)
                    w_stealth = torch.clamp(w_stealth, 0.0, 1.0).unsqueeze(-1)

                    # w_cons: 一致性权重
                    # 可以引入时间衰减，后期(t小)让扩散模型主导以保证自然度
                    # 这里使用简单的固定大权重，或者在 run_attack 中通过闭包控制
                    w_cons = 5.0

                    # 更新 x_start:
                    # 增加 P(Human) -> + grad_stealth
                    # 减少 Consistency Loss -> - grad_consistency
                    pred_xstart = pred_xstart + grad_stealth * w_stealth - grad_consistency * w_cons

            if snapshots is not None and snapshot_steps is not None and i in snapshot_steps:
                snapshots[i] = pred_xstart.detach().cpu().clone()

            # Posterior Mean
            model_mean = (self._extract(self.posterior_mean_coef1, t, x_t.shape) * pred_xstart +
                          self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t)

            if i > 0:
                noise = torch.randn_like(x_t)
                x_t = model_mean + torch.sqrt(self._extract(self.posterior_variance, t, x_t.shape)) * noise
            else:
                x_t = model_mean
        return x_t

    def _extract(self, arr, t, shape):
        res = arr[t].float()
        while len(res.shape) < len(shape): res = res[..., None]
        return res.expand(shape)

    def training_losses(self, model, x_start):
        batch_size = x_start.size(0)
        t = torch.randint(0, self.steps, (batch_size,), device=self.device).long()
        noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        model_output = model(x_t, t)
        return F.mse_loss(model_output, noise)


# ================= Edge Selector =================
class EdgeSelector(nn.Module):
    def __init__(self, n_features, hidden_dim=64):
        super(EdgeSelector, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_target, x_candidates):
        cat_feat = torch.cat([x_target, x_candidates], dim=1)
        return self.net(cat_feat).reshape(-1)