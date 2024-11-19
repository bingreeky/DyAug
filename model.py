import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import aligned_edges, history, path_index


class Spatial(nn.Module):
    def __init__(self, fin, dim, heads, drop):
        super().__init__()
        self.h = heads
        self.c = dim // heads
        self.proj = nn.Linear(fin, dim, bias=False)
        self.skip = nn.Linear(fin, dim, bias=False)
        self.att = nn.Parameter(torch.empty(2, heads, self.c))
        nn.init.xavier_uniform_(self.att)
        self.drop = drop

    def forward(self, g, mask=None):
        base = self.proj(g.x)
        skip = self.skip(g.x)
        x = base.index_select(0, g.nodes).view(-1, self.h, self.c)
        src, dst = g.directed
        a = (x * self.att[0]).sum(-1)
        b = (x * self.att[1]).sum(-1)
        logits = F.leaky_relu(a.index_select(0, src) + b.index_select(0, dst), 0.2)
        loop = F.leaky_relu(a + b, 0.2)

        mass = logits.clamp(-15, 15).exp()
        if mask is not None:
            mass = mass * mask.repeat(2)[:, None]
        own = loop.clamp(-15, 15).exp()
        total = own.index_add(0, dst, mass)
        alpha = F.dropout(mass / total.index_select(0, dst), self.drop, self.training)
        values = F.dropout(x, self.drop, self.training)
        messages = values.index_select(0, src) * alpha[:, :, None]
        self_msg = values * (own / total)[:, :, None]
        out = self_msg.index_add(0, dst, messages).flatten(1)
        active = F.elu(out) + skip.index_select(0, g.nodes)
        return torch.cat([F.elu(base) + skip, active], 0)


class Temporal(nn.Module):
    def __init__(self, dim, heads, window, drop):
        super().__init__()
        self.h = heads
        self.c = dim // heads
        self.pos = nn.Parameter(torch.randn(1, window, dim) * 0.04)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.ff = nn.Linear(dim, dim)
        self.drop = drop

    def forward(self, bank, hist, valid):
        n, w = hist.shape
        x = bank.index_select(0, hist.flatten()).view(n, w, -1) + self.pos

        q = self.q(x[:, 0]).view(n, 1, self.h, self.c)
        k, v = self.kv(x).view(n, w, 2, self.h, self.c).unbind(2)
        logit = (q * k).sum(-1) * (self.c**-0.5)
        alpha = logit.masked_fill(~valid[:, :, None], -torch.inf).softmax(1)
        alpha = F.dropout(alpha, self.drop, self.training)
        z = (alpha[:, :, :, None] * v).sum(1).flatten(1)
        return x[:, 0] + z + F.relu(self.ff(z))


class GraphConv(nn.Module):
    def __init__(self, fin, dim, drop):
        super().__init__()
        self.proj = nn.Linear(fin, dim, bias=False)
        self.skip = nn.Linear(fin, dim, bias=False)
        self.drop = drop

    def forward(self, g, mask=None):
        src, dst = g.directed
        base = self.proj(g.x)
        skip = self.skip(g.x)
        x = F.dropout(base.index_select(0, g.nodes), self.drop, self.training)
        edge = base.new_ones(len(src)) if mask is None else mask.repeat(2)
        inv = edge.new_ones(len(x)).index_add_(0, dst, edge).rsqrt()
        scale = inv[src] * edge * inv[dst]
        agg = (x * inv.square()[:, None]).index_add(0, dst, x.index_select(0, src) * scale[:, None])
        return torch.cat((F.elu(base) + skip, F.elu(agg) + skip[g.nodes]), 0)


class TemporalGRU(nn.Module):
    def __init__(self, dim, drop):
        super().__init__()
        self.cell = nn.GRUCell(dim, dim)
        self.drop = drop

    def forward(self, bank, hist, valid):
        h = bank.new_zeros(len(hist), bank.shape[-1])
        for i in reversed(range(hist.size(1))):
            x = bank.index_select(0, hist[:, i])
            h = torch.where(
                valid[:, i, None],
                self.cell(F.dropout(x, self.drop, self.training), h),
                h,
            )
        return h + x


class GraphHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.net = nn.Sequential(nn.Linear(68, 24), nn.SiLU(), nn.Linear(24, 1))
        self.memory = nn.Parameter(torch.tensor(0.3))
        nn.init.normal_(self.net[-1].weight, std=0.02)
        nn.init.constant_(self.net[-1].bias, cfg.prior * 0.3)

        self.calibration = nn.Sequential(
            nn.Linear(8 + 2 * cfg.magnitude, 12), nn.SiLU(), nn.Linear(12, 1)
        )

    def blend(self, g, node, z):
        if not self.cfg.shortcut:
            return z
        return torch.cat(
            (
                F.normalize(z, dim=1),
                self.cfg.shortcut * F.normalize(g.x[node], dim=1),
            ),
            dim=-1,
        )

    def pair_score(self, g, q, mask):
        if self.cfg.residual_gate is not None:
            mask = 1 + self.cfg.residual_gate * (2 * mask - 1)
        src, dst = g.edges
        mass = mask.new_zeros(len(g.nodes)).index_add_(0, src, mask).index_add_(0, dst, mask)
        support = torch.cat((mass.new_zeros(g.n), mass)).log1p()[q.hist]
        recent, avg = support[:, 0], (support * q.valid).sum(1) / q.valid.sum(1)
        u, v = q.uv
        hits = aligned_edges(g, q)
        direct = F.pad(mask, (0, 1))[hits]
        if not hasattr(q, "sim"):
            q.sim = F.cosine_similarity(g.x[q.node[u]], g.x[q.node[v]])
        values = [
            recent[u] + recent[v],
            (recent[u] - recent[v]).abs(),
            avg[u] + avg[v],
            (avg[u] - avg[v]).abs(),
            direct,
            q.sim,
        ]
        last, (pair, left, right) = path_index(g, q)
        strength = direct.new_zeros(direct.shape).index_add_(0, pair, mask[left] * mask[right])
        values.extend([F.pad(mask, (0, 1))[last], strength.log1p()])
        if self.cfg.magnitude:
            a, b = g.norm[q.node[u]], g.norm[q.node[v]]
            values.extend([a + b, (a - b).abs()])
        return self.calibration(torch.stack(values, 1)).flatten()

    def mask(self, g):
        if not hasattr(g, "edge_desc"):
            src, dst = g.nodes[g.edges]
            a, b = g.x[src], g.x[dst]
            g.edge_desc = torch.cat(
                (a * b, (a - b).abs(), g.extra, F.cosine_similarity(a, b)[:, None]), 1
            )
        logits = self.net(g.edge_desc).flatten()
        pieces = []
        raw = []
        for prev, base in zip(g.prev, logits.split(g.sizes)):
            if pieces:
                memory = F.pad(pieces[-1], (0, 1))[prev]
                base = base + self.memory * memory
            raw.append(base / 0.3)
            pieces.append(torch.sigmoid(raw[-1]))
        if self.training:
            flat = torch.cat(raw)
            self.barrier = (F.softplus(flat) - 0.5 * flat).mean()
        return torch.cat(pieces)

    def regularize(self, g, mask):
        if not hasattr(g, "pairs"):
            pairs = []
            for t in range(g.length):
                for s in range(t):
                    _, i, j = np.intersect1d(
                        g.keys[t], g.keys[s], assume_unique=True, return_indices=True
                    )
                    if len(i):
                        pairs.append(
                            np.stack(
                                (
                                    i + g.steps[t],
                                    j + g.steps[s],
                                    np.full(len(i), t * g.length + s),
                                )
                            )
                        )
            g.pairs = (
                torch.from_numpy(np.concatenate(pairs, 1))
                if pairs
                else torch.empty(3, 0, dtype=torch.long)
            )
            ticks = torch.arange(g.length)
            dist = (ticks[:, None] - ticks).abs()
            g.pos, g.neg = (dist > 0) & (dist <= 2), dist > 2
        if g.length <= 3:
            return mask.sum() * 0
        u, v, ij = g.pairs
        cross = (
            mask.new_zeros(g.length**2)
            .index_add_(0, ij, mask[u] * mask[v])
            .view(g.length, g.length)
        )
        norm = mask.new_zeros(g.length).index_add_(0, g.time, mask.square()).clamp_min(1e-8).rsqrt()
        sim = (cross + cross.T) * norm[:, None] * norm[None, :] * 10
        far = torch.logsumexp(sim.masked_fill(~g.neg, -1e4), 1)
        return F.softplus(far[:, None] - sim)[g.pos].mean()

    def mix(self, model, g, q, mask, z):
        kind = torch.randint(4, q.node.shape)
        space = kind % 2 == 1
        past = (kind >= 2) & (q.time > 0)
        t = torch.where(past, (torch.rand(len(kind)) * q.time).long(), q.time)
        node = torch.where(space, (q.node + torch.randint(1, g.n, q.node.shape)) % g.n, q.node)
        hist, valid = history(g, t, node, q.window)

        with torch.set_grad_enabled(not self.cfg.stop_env):
            bank = model.encode(g, 1 - mask)
            env = model.temporal(bank, hist, valid)
        env = self.blend(g, node, env)
        aug = z + self.cfg.mix * env * (space | past)[:, None]
        return aug, env

    def loss(self, model, g, q, mask, z, offset):
        cfg = self.cfg
        aug, env = self.mix(model, g, q, mask, z)
        logits = model.decode(aug, q.uv) + offset
        loss = F.binary_cross_entropy_with_logits(logits, q.label, weight=q.weight, reduction="sum")
        pos = F.cosine_similarity(z, aug)
        neg = F.cosine_similarity(z, env)
        contrast = F.softplus((neg - pos) / 0.1).mean()
        return (
            0.6 * loss
            + cfg.cr * self.regularize(g, mask)
            + cfg.cl * contrast
            + cfg.cost * (mask.mean() - 0.5).square()
            + cfg.entropy * self.barrier
        )


class DynamicLinkPredictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        drop = cfg.temporal_drop if cfg.temporal_drop is not None else cfg.drop
        if cfg.backbone == "dysat":
            self.spatial = Spatial(32, cfg.dim, cfg.heads, cfg.drop)
            self.temporal = Temporal(cfg.dim, cfg.heads, cfg.window, drop)
        elif cfg.backbone == "gcn_gru":
            self.spatial = GraphConv(32, cfg.dim, cfg.drop)
            self.temporal = TemporalGRU(cfg.dim, drop)
        else:
            raise ValueError(f"Unknown backbone {cfg.backbone}")
        if cfg.activity:
            self.activity = nn.Linear(1, cfg.dim, bias=False)
        self.bias = nn.Parameter(torch.tensor(-1.0))
        self.dyaug = GraphHead(cfg) if cfg.augmented else None

    def decode(self, z, uv):
        if self.cfg.cosine:
            z = F.normalize(z, dim=1)
        else:
            z = z * (z.size(1) ** -0.5)
        u, v = uv
        return (z.index_select(0, u) * z.index_select(0, v)).sum(1) * self.cfg.scale + self.bias

    def encode(self, g, mask):
        bank = self.spatial(g, mask)
        if self.cfg.activity:
            if not hasattr(g, "logdegree"):
                degree = torch.bincount(g.directed[0], minlength=len(g.nodes)).float()
                g.logdegree = F.pad(degree.log1p(), (g.n, 0))[:, None]
            bank = bank + self.activity(g.logdegree)
        return bank

    def forward(self, g, q):
        mask = self.dyaug.mask(g) if self.dyaug else None
        bank = self.encode(g, mask)
        z = self.temporal(bank, q.hist, q.valid)
        offset = 0
        if self.dyaug:
            z = self.dyaug.blend(g, q.node, z)
            offset = self.dyaug.pair_score(g, q, mask)
        pred = self.decode(z, q.uv) + offset
        if not self.training:
            return pred
        loss = F.binary_cross_entropy_with_logits(pred, q.label, weight=q.weight, reduction="sum")
        if self.dyaug:
            loss = loss + self.dyaug.loss(self, g, q, mask, z, offset)
        return loss
