import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

BASE = "https://raw.githubusercontent.com/RingBDStack/DGIB/00e7e6a2fe2e08f7030a1f3e536a54485c9f1356/data/original/"

DATA = {
    "collab": (
        10,
        1,
        5,
        23035,
        "01b72100bf5f2cf61f45b43fc4fee85f4518489b5704fa45ace62f1b0959384d",
    ),
    "yelp": (
        15,
        1,
        8,
        13095,
        "b5746899f64968b9d6fa9a8b07cc4f9dc7b7a3faf89e3dc8d11ec8761a63a531",
    ),
    "act": (
        20,
        2,
        8,
        20408,
        "29125b890d56c19a45f6cfe952fa627ef04de94c7c5de42e26aaf2069f0c697e",
    ),
}

SNAP = {
    "bitcoin": ("bitcoin.csv.gz", "soc-sign-bitcoinotc.csv.gz"),
    "uci": ("CollegeMsg.txt.gz", "CollegeMsg.txt.gz"),
}
DATA.update(
    {
        "bitcoin": (
            13,
            2,
            6,
            5881,
            "6424ac981dad3a019f697fc1b9fcd85c19d8d9f039797758e9ffb6fea100c373",
        ),
        "uci": (
            8,
            2,
            3,
            1899,
            "50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa",
        ),
    }
)


def temporal_events(path, name):
    train, val, test, n, _ = DATA[name]
    raw = np.loadtxt(path, delimiter="," if name == "bitcoin" else None)
    order = np.argsort(raw[:, -1], kind="stable")
    raw = raw[order]

    _, first, inv = np.unique(raw[:, :2].astype(np.int64), return_index=True, return_inverse=True)
    if len(first) != n:
        raise ValueError("Unexpected node count")
    src, dst = np.argsort(first).argsort()[inv.reshape(-1, 2)].T
    ts = raw[:, -1]
    bounds = np.linspace(ts[0], ts[-1], train + val + test + 1)
    bins = np.searchsorted(bounds[1:-1], ts, side="right")
    rng = np.random.default_rng(42)
    negs = []
    pos = []
    population = 0
    for t in range(train + val + test):
        a, b = src[bins == t], dst[bins == t]
        population = max(population, 1 + int(max(a.max(), b.max())))
        key = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
        key = key[key // n != key % n]
        pos.append(torch.from_numpy(np.stack((key // n, key % n))))

        neg = set()
        while len(neg) < len(key):
            a, b = rng.integers(0, population, (2, len(key) * 2))
            draw = np.minimum(a, b) * n + np.maximum(a, b)
            neg.update(draw[(a != b) & ~np.isin(draw, key)].tolist())
        sample = rng.choice(sorted(neg), size=len(key), replace=False)
        negs.append(torch.from_numpy(np.stack((sample // n, sample % n))))
    x = torch.randn(n, 32, generator=torch.Generator().manual_seed(937))
    return (x, None), dict(pedges=pos, nedges=negs, edge_index_list=pos)


def load(name, root="data/original"):
    train, val, test, n, digest = DATA[name]
    file, url = (name, BASE + name)
    if name in SNAP:
        file, remote = SNAP[name]
        url = "https://snap.stanford.edu/data/" + remote
    path = Path(root) / file
    if not path.exists():
        if os.environ.get("DYAUG_OFFLINE") == "1":
            raise FileNotFoundError(f"Offline mode requires {path}")
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            dst = Path(tmp) / name
            subprocess.run(
                [
                    "curl",
                    "--retry",
                    "3",
                    "--max-time",
                    "180",
                    "-fsSL",
                    url,
                    "-o",
                    str(dst),
                ],
                check=True,
            )
            if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Bad download for {name}")
            dst.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Bad checksum for {path}. Expected the pinned source file.")
    if name in SNAP:
        return temporal_events(path, name)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    d = raw["train"]
    if len(d["pedges"]) != train + val + test or raw["x"].shape != (n, 32):
        raise ValueError(f"Unexpected data shape for {name}")
    x = raw["x"].float()
    if name == "collab":
        ids = torch.unique(torch.cat(d["edge_index_list"][:train], 1)).long()
        x = x - x[ids].mean(0, keepdim=True)
    if name == "act":
        x = torch.randn(x.shape, generator=torch.Generator().manual_seed(937))
        return (x, None), d
    return (F.normalize(x, dim=1) * x.size(1) ** 0.5, x.norm(dim=1).clamp_min(1e-5).log()), d


def undirected(edge, n):
    u, v = edge.long().numpy()
    return np.unique(np.minimum(u, v) * n + np.maximum(u, v))


class Sequence:
    def __init__(self, features, d, stop):
        self.x, self.norm = features
        self.n = n = len(self.x)
        self.length = stop - 1
        self.lookup = torch.arange(n).repeat(self.length, 1)
        nodes, edges, previous, extra, times, unique = [], [], [], [], [], []
        prev = np.zeros(0, dtype=np.int64)
        count = n
        for t in range(self.length):
            keys = undirected(d["edge_index_list"][t], n)
            if (keys // n == keys % n).any():
                raise ValueError("Expected loop-free input")
            node, local = np.unique(np.stack([keys // n, keys % n]), return_inverse=True)
            local = local.reshape(2, -1)
            self.lookup[t, node] = torch.arange(count, count + len(node))
            nodes.append(node)
            edges.append(local + count - n)
            count += len(node)

            pc = np.full(len(keys), -1, np.int64)
            _, curr, past = np.intersect1d(keys, prev, assume_unique=True, return_indices=True)
            pc[curr] = past
            previous.append(torch.from_numpy(pc))
            deg = np.bincount(local.ravel())
            hi, lo = np.maximum(*deg[local]), np.minimum(*deg[local])
            extra.append(np.stack([np.log1p(hi), np.log1p(lo), pc >= 0], 1))
            times.append(np.full(len(keys), t))
            unique.append(keys)

            prev = keys
        self.nodes = torch.from_numpy(np.concatenate(nodes))
        self.edges = torch.from_numpy(np.concatenate(edges, axis=1))
        self.directed = torch.cat((self.edges, self.edges.flip(0)), 1)
        self.prev = previous
        self.sizes = [len(p) for p in previous]
        self.extra = torch.tensor(np.concatenate(extra), dtype=torch.float32)
        self.time = torch.from_numpy(np.concatenate(times))
        self.steps = [0] + list(np.cumsum(self.sizes).astype(int))
        self.keys = unique


class Queries:
    def __init__(self, seq, d, start, stop, window):
        if not (1 <= start < stop <= seq.length + 1 and window > 0):
            raise ValueError("Invalid split")
        nodes, times, labels, uv, weight = [], [], [], [], []
        self.bounds = []
        q = b = 0
        for t in range(start, stop):
            p, m = [d[key][t].long() for key in ("pedges", "nedges")]
            both = torch.cat([p, m], dim=1)
            ids, loc = torch.unique(both, return_inverse=True)
            nodes.append(ids)
            times.append(torch.full_like(ids, t - 1))
            uv.append(loc + q)
            labels.append(torch.cat([torch.ones(p.size(1)), torch.zeros(m.size(1))]))
            weight.append(torch.full((both.size(1),), 1 / (both.size(1) * (stop - start))))
            q += len(ids)
            self.bounds.append((t, b, b + both.size(1)))
            b += both.size(1)
        self.time, self.node = torch.cat(times), torch.cat(nodes)
        self.uv = torch.cat(uv, dim=1)
        self.label, self.weight = torch.cat(labels), torch.cat(weight)
        self.window = window

        self.links = None
        self.hist, self.valid = history(seq, self.time, self.node, window)


def history(seq, times, nodes, window):
    t = times[:, None] - torch.arange(window)
    return seq.lookup[t.clamp_min(0), nodes[:, None]], t >= 0


def aligned_edges(g, q):
    if q.links is None:
        ids = q.node[q.uv].numpy()
        keys = np.minimum(*ids) * g.n + np.maximum(*ids)
        hits = np.full(len(keys), -1, dtype=np.int64)
        for _, i, j in q.bounds:
            t = int(q.time[q.uv[0, i]])
            ref = g.keys[t]
            loc = np.searchsorted(ref, keys[i:j])
            ok = loc < len(ref)
            ok[ok] = ref[loc[ok]] == keys[i:j][ok]
            hits[i:j][ok] = loc[ok] + g.steps[t]
        q.links = torch.from_numpy(hits)
    return q.links


def path_index(g, q):
    if hasattr(q, "paths"):
        return q.paths

    paths = []
    direct = []
    for _, a, b in q.bounds:
        t = int(q.time[q.uv[0, a]])
        lo = max(0, t - q.window + 1)
        ks, first = np.unique(np.concatenate(g.keys[lo : t + 1])[::-1], return_index=True)
        row = g.steps[t + 1] - 1 - first
        i, j = ks // g.n, ks % g.n
        A = sp.csr_matrix((np.tile(row + 1, 2), (np.r_[i, j], np.r_[j, i])), shape=(g.n, g.n))
        u, v = q.node[q.uv[:, a:b]].numpy()
        direct.append(np.asarray(A[u, v]).reshape(-1) - 1)

        left, right = A[u], A[v]
        common = left.sign().multiply(right.sign())
        ii, jj = common.nonzero()
        if len(ii):
            left_id = np.asarray(left[ii, jj]).reshape(-1) - 1
            right_id = np.asarray(right[ii, jj]).reshape(-1) - 1
            paths.append(np.stack([ii + a, left_id, right_id]))
    ix = (
        torch.from_numpy(np.concatenate(paths, 1)).long()
        if paths
        else torch.empty(3, 0, dtype=torch.long)
    )
    q.paths = (torch.from_numpy(np.concatenate(direct)).long(), ix)
    return q.paths
