from matplotlib import pyplot as plt
from torch import nn
import torch
from torch.nn import functional as F


def show_tensor(tensor):
    if tensor.is_cuda:
        tensor = tensor.cpu()
    img = tensor.permute(1, 2, 0).numpy()
    plt.imshow(img)
    plt.axis('off')
    plt.show()


class FeatureTransformNet(nn.Module):
    def __init__(self, in_dim=768, dropout=0.0):
        super().__init__()
        self.linear = nn.Linear(in_dim, in_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(in_dim)

        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        residual = x
        out = self.linear(x)
        out = self.act(out)
        out = self.drop(out)
        out = self.norm(out)
        return residual + out


class FocalMarginLoss(nn.Module):
    """
    正常特征：最近邻距离尽量小
    异常特征：最近邻距离 >= 正常均值距离 + margin
    """

    def __init__(self, margin: float = 0.5, gamma: float = 2.0, reduction: str = 'mean', normal_w=0.2, eps=1e-6):
        super().__init__()
        self.margin = margin
        self.gamma = gamma
        self.reduction = reduction
        self.normal_w = normal_w
        self.eps = eps

    def forward(self, query_feat, support_n_feat, query_mask):
        query_feat = tensor_reshape(query_feat)  # [B, L, C]
        support_n_feat = tensor_reshape(support_n_feat)  # [B, N, C]
        query_mask = tensor_reshape(query_mask)

        q_norm = F.normalize(query_feat, dim=-1)
        s_norm = F.normalize(support_n_feat, dim=-1)

        sim = torch.bmm(q_norm, s_norm.transpose(1, 2))  # [B, L, N]
        dist = 1.0 - sim  # cosine distance
        min_dist, _ = dist.min(dim=-1)  # [B, L]

        normal_idx = (query_mask == 0)
        abnormal_idx = (query_mask == 1)

        total_loss = torch.zeros((), device=query_feat.device, dtype=min_dist.dtype)

        if normal_idx.any():
            normal_dist = min_dist[normal_idx]
            center = normal_dist.mean().detach()
            weight = torch.sigmoid((normal_dist - center) / 0.1)  # 0.1 是温度系数
            weight = weight / (weight.sum() + self.eps)
            normal_loss = (weight * normal_dist).sum()
            total_loss = total_loss + self.normal_w * normal_loss

        if normal_idx.any() and abnormal_idx.any():
            normal_dist_mean = min_dist[normal_idx].mean().detach()
            abnormal_dist = min_dist[abnormal_idx]

            diff = abnormal_dist - normal_dist_mean  # 希望 diff >= margin

            # margin violation
            violation = F.relu(self.margin - diff)

            # focal-style weighting: violation 越大，权重越大
            weight = (violation / (self.margin + self.eps)).clamp(0.0, 1.0) ** self.gamma

            abnormal_loss = (weight * violation)

            if self.reduction == 'mean':
                abnormal_loss = abnormal_loss.mean()
            elif self.reduction == 'sum':
                abnormal_loss = abnormal_loss.sum()
            else:
                raise ValueError(f"Invalid reduction: {self.reduction}")

            total_loss = total_loss + abnormal_loss

        return total_loss


def tensor_reshape(t):
    if len(t.shape) == 4:
        B, S, N, C = t.shape
        t = t.view(B, S * N, C)
    elif len(t.shape) == 3 and t.shape[1] == 1:
        B, S, N = t.shape
        t = t.view(B, S * N)
    return t


def orthogonality_loss(abnormal_proxy, normal_proxy):
    """
    abnormal_proxy: (B, M, C)
    normal_proxy:   (B, M, C)
    Returns: scalar loss averaged over batch
    """
    B, M, C = abnormal_proxy.shape
    abnormal_proxy = F.normalize(abnormal_proxy, dim=-1)
    normal_proxy = F.normalize(normal_proxy, dim=-1)
    product = torch.bmm(abnormal_proxy, normal_proxy.transpose(1, 2))
    loss = torch.norm(product, p='fro', dim=(1, 2)) ** 2
    return loss.mean()
