"""按真实年积日对齐环境与两条独立冠层序列，逐日知识融合先于时滞注意力。"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def recurrent(net, x, mask):
    lengths = mask.sum(1).clamp_min(1).cpu()
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    return pad_packed_sequence(
        net(packed)[0], batch_first=True, total_length=x.size(1)
    )[0]


class KnowledgePool(nn.Module):
    """共享语义库，按各县逐日实际观测计算每个指标的权重。"""

    def __init__(self, k, s):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(k, 32), nn.LayerNorm(32))
        self.gates = nn.Linear(32, 2)
        self.drain = nn.Linear(s - 4, 1)

    def forward(self, k, x, seen, static, valid):
        if k.shape[0] != 13:
            raise ValueError("需要按字典顺序排列的13个向量")
        v = self.project(k)
        slope, bias = self.gates(v).unbind(-1)
        mask = seen[..., :10]
        daily = torch.sigmoid(x[..., :10] * slope[:10] + bias[:10]) * mask
        soil = torch.cat([static[:, :2], self.drain(static[:, 4:])], 1)
        soil_weights = torch.sigmoid(soil * slope[10:] + bias[10:])
        # 各日独立归一化，不跨日期汇总。填充日也屏蔽静态知识。
        weights = torch.cat(
            [daily, soil_weights[:, None, :].expand(-1, x.size(1), -1)], -1
        )
        return (F.normalize(weights, p=1, dim=-1) @ v) * valid[..., None]


class LagAttention(nn.Module):
    """按单一产品的实际可用日期压紧序列，保留各日到各观测的权重。"""

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.encoder = nn.LSTM(2, d // 2, bidirectional=True, batch_first=True)
        self.qkv = nn.ModuleList(nn.Linear(d, d) for _ in range(3))
        self.delay = nn.Linear(d, h)
        nn.init.zeros_(self.delay.weight)
        nn.init.zeros_(self.delay.bias)
        self.width = nn.Parameter(torch.zeros(h))

    def forward(self, w, values, valid, days, lag, warm):
        n, t, d = w.shape
        length = max(1, int(valid.sum(1).max()))
        indices = days.masked_fill(~valid, 400).argsort(1)[:, :length]
        mask = valid.gather(1, indices)
        dates = days.gather(1, indices) * mask
        seq = torch.stack([values.gather(1, indices) * mask, dates.float() / 366], -1)
        r = recurrent(self.encoder, seq, mask)
        q, k, v = [
            layer(z).view(n, z.size(1), self.h, -1).transpose(1, 2)
            for layer, z in zip(self.qkv, (w, r, r))
        ]
        score = q @ k.transpose(-1, -2) / (d // self.h) ** 0.5
        delta = dates[:, None, None, :] - days[:, None, :, None]
        tau = 30 * self.delay(w).transpose(1, 2).sigmoid()
        if warm:
            tau = torch.full_like(tau, 15)
        if lag:
            sigma = 2 + 12 * self.width.sigmoid()[:, None, None]
            score = score - 0.5 * ((delta - tau[..., None]) / sigma).square()
        allowed = (delta >= 0) & (days[:, None, :, None] > 0) & mask[:, None, None, :]
        weights = (
            score.masked_fill(~allowed, torch.finfo(score.dtype).min).softmax(-1)
            * allowed
        )
        response = (weights @ v).transpose(1, 2).reshape(n, t, d)
        return response, weights, tau, dates


class CountyTransformer(nn.Module):
    """每行只计算自身和同年近邻的注意力，距离以公里计。"""

    def __init__(self, d, h, p, bandwidth):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, h, p, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d)
        )
        self.final = nn.LayerNorm(d)
        self.h = h
        self.bandwidth = bandwidth

    def forward(self, x, idx, km):
        neighbors = x[idx]
        bias = -0.5 * (km / self.bandwidth).square()
        y, _ = self.attn(
            x[:, None],
            neighbors,
            neighbors,
            attn_mask=bias[:, None].repeat_interleave(self.h, 0),
            need_weights=False,
        )
        z = self.norm(x + y[:, 0])
        return self.final(z + self.ff(z))


class Forecast(nn.Module):
    """统一回归头预测均值和三个有序分位数。所有分支共享相同的观测截止日。"""

    def __init__(self, c, s, mode, k=0):
        super().__init__()
        d, h, p = c["hidden"], c["heads"], c["dropout"]
        assert d % 2 == 0 and d % h == 0
        self.mode = mode
        if mode == "proposed" and not k:
            raise ValueError("正式主模型需要知识库，请提供知识维度或使用 no_llm")
        self.knowledge = (
            KnowledgePool(k, s)
            if k and mode in ("proposed", "no_lag", "no_space", "no_water", "no_remote")
            else None
        )
        if self.knowledge:
            self.knowledge_fusion = nn.Sequential(
                nn.Linear(d + 32, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(p)
            )
        self.head = nn.Sequential(
            nn.Linear(d + s, d),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(d, 4),
        )

        def encoder():
            return nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, h, 2 * d, p, batch_first=True),
                1,
                enable_nested_tensor=False,
            )

        if mode == "transformer":
            self.proj = nn.Linear(24, d)
            self.pos = nn.Parameter(torch.randn(367, d) * 0.02)
            self.temporal = encoder()
        elif mode in ("lstm", "bilstm"):
            bidir = mode == "bilstm"
            self.rnn = nn.LSTM(
                24, d // 2 if bidir else d, bidirectional=bidir, batch_first=True
            )
        else:
            self.pos = nn.Parameter(torch.randn(367, d) * 0.02)
            self.weather = nn.Sequential(nn.Linear(20, d), nn.LayerNorm(d), nn.GELU())
            self.cross = nn.ModuleDict(
                {name: LagAttention(d, h) for name in ("ndvi", "fpar")}
            )
            self.gate = nn.Linear(3 * d, 2)
            self.temporal = encoder()
            if mode not in ("no_space", "cross"):
                self.space = CountyTransformer(d, h, p, c["bandwidth_km"])

    def forward(self, x, seen, static, idx, km, days, knowledge=None, warm=False):
        aux = {}
        valid = days > 0
        seen = seen & valid[..., None]
        if self.mode == "no_water":
            seen[..., 8:10] = False
        x = x.masked_fill(~seen, 0)
        z = torch.cat([x, seen.float()], -1)
        if hasattr(self, "rnn"):
            encoded = recurrent(self.rnn, z, valid)
        elif self.mode == "transformer":
            encoded = self.temporal(
                self.proj(z) + self.pos[days.long()], src_key_padding_mask=~valid
            )
        else:
            w = (
                self.weather(torch.cat([x[..., :10], seen[..., :10].float()], -1))
                + self.pos[days.long()]
            )
            if self.knowledge:
                if knowledge is None:
                    raise ValueError("缺少指标知识向量")
                daily = self.knowledge(knowledge, x, seen, static, valid)
                # 两路查询、滞后中心和环境残差共享同一增强表示。
                w = self.knowledge_fusion(torch.cat([w, daily], -1)) * valid[..., None]
            fused = w
            if self.mode != "no_remote":
                lag = self.mode not in ("no_lag", "cross")
                signals = []
                aux["days"] = days
                for col, (name, branch) in enumerate(self.cross.items(), 10):
                    signal, a, tau, dates = branch(
                        w, x[..., col], seen[..., col], days, lag, warm
                    )
                    signals.append(signal)
                    aux[name + "_attention"] = a
                    aux[name + "_days"] = dates
                    if lag:
                        aux[name + "_tau"] = tau
                gate = self.gate(torch.cat([w, *signals], -1)).sigmoid()
                fused = w + gate[..., 0:1] * signals[0] + gate[..., 1:2] * signals[1]
            encoded = self.temporal(fused, src_key_padding_mask=~valid)
        pooled = (encoded * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        if hasattr(self, "space"):
            pooled = self.space(pooled, idx, km)
        mean, mid, left, right = self.head(torch.cat([pooled, static], 1)).unbind(1)
        mid = F.softplus(mid)
        return torch.stack(
            [F.softplus(mean), mid * left.sigmoid(), mid, mid + F.softplus(right)], 1
        ), aux


def objective(pred, y, aux):
    """未发布单产的县不进入监督损失。"""
    valid = torch.isfinite(y)
    err = y[valid, None] - pred[valid]
    q = pred.new_tensor([0.1, 0.5, 0.9])
    e = err[:, 1:]
    loss = err[:, 0].square().mean() + torch.maximum(q * e, (q - 1) * e).mean()
    for name in ("ndvi", "fpar"):
        if name + "_tau" in aux:
            active = aux[name + "_attention"].sum(-1) > 0
            error = ((aux[name + "_tau"] - 15) / 10).square()
            loss = loss + 0.0005 * (error * active).sum() / active.sum().clamp_min(1)
    return loss
