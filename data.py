from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

DATASET_DIRS = {
    "Citeseer": "Citeseer",
    "Pubmed": "Pubmed",
    "History": "History",
    "Photo": "Photo",
    "Computers": "Computers",
    "Children": "Children",
    "Arxiv": "ogbn-Arxiv",
    "CitationV8": "CitationV8",
}


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_dataset(dataset: str, data_root: str | Path) -> dict:
    root = Path(data_root) / DATASET_DIRS.get(dataset, dataset)
    mat = sio.loadmat(root / f"{dataset}.mat")
    attrs = mat["Attributes"]
    attrs = attrs.toarray() if sp.issparse(attrs) else np.asarray(attrs)
    attrs = StandardScaler().fit_transform(attrs.astype(np.float32)).astype(np.float32)
    adj = sp.csr_matrix(mat["Network"], dtype=np.float32)
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj = (adj + adj.T).tocsr()
    adj.data[:] = 1.0
    adj.eliminate_zeros()
    labels = np.asarray(mat["Label"]).flatten().astype(int)
    csv_path = root / f"{dataset}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        col = "text" if "text" in df.columns else df.columns[-1]
        if "node_id" in df.columns:
            df = df.sort_values("node_id").reset_index(drop=True)
        texts = df[col].fillna("").astype(str).tolist()
    else:
        texts = [f"Node {i}" for i in range(len(labels))]
    texts = [t[:1500] + ("..." if len(t) > 1500 else "") for t in texts[: len(labels)]]
    texts += [""] * (len(labels) - len(texts))
    return {"attrs": attrs, "adj": adj, "labels": labels, "texts": texts, "dataset": dataset}


def graph_stats(attrs: np.ndarray, adj: sp.csr_matrix) -> dict[str, np.ndarray]:
    x = torch.tensor(attrs, dtype=torch.float32)
    rows, cols = adj.nonzero()
    src = torch.tensor(rows, dtype=torch.long)
    dst = torch.tensor(cols, dtype=torch.long)
    sums = torch.zeros_like(x)
    counts = torch.zeros(x.size(0), 1)
    sums.scatter_add_(0, src[:, None].expand(-1, x.size(1)), x[dst])
    counts.scatter_add_(0, src[:, None], torch.ones(len(src), 1))
    mean = sums / counts.clamp(min=1.0)
    return {
        "degree": np.asarray(adj.sum(axis=1)).flatten().astype(int),
        "avg_cos_sim": F.cosine_similarity(x, mean, dim=1).numpy(),
        "feat_dev": (x - mean).norm(dim=1).numpy(),
    }


def make_records(data: dict, stats: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for i, y in enumerate(data["labels"]):
        rows.append({
            "node_id": i,
            "label": int(y),
            "node_text": data["texts"][i],
            "dataset": data["dataset"],
            "degree": int(stats["degree"][i]),
            "avg_cos_sim": round(float(stats["avg_cos_sim"][i]), 4),
            "feat_dev": round(float(stats["feat_dev"][i]), 4),
        })
    return rows


def split_records(rows: list[dict], train_ratio: float, val_ratio: float, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def split(xs):
        n_train = max(1, int(len(xs) * train_ratio))
        n_val = max(1, int(len(xs) * val_ratio))
        return xs[:n_train], xs[n_train:n_train + n_val], xs[n_train + n_val:]

    p1, p2, p3 = split(pos)
    n1, n2, n3 = split(neg)

    def merge(a, b):
        out = a + b
        rng.shuffle(out)
        return out

    return merge(p1, n1), merge(p2, n2), merge(p3, n3)


class GATEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, heads: int = 8, out_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        from torch_geometric.nn import GATConv
        mid = hidden * heads
        self.conv1 = GATConv(in_dim, hidden, heads=heads, dropout=dropout, concat=True)
        self.res1 = nn.Linear(in_dim, mid, bias=False)
        self.conv2 = GATConv(mid, hidden, heads=heads, dropout=dropout, concat=True)
        self.res2 = nn.Linear(mid, mid, bias=False)
        self.proj = nn.Linear(mid, out_dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.conv1(x, edge_index) + self.res1(x))
        h = self.drop(h)
        h = F.elu(self.conv2(h, edge_index) + self.res2(h))
        h = self.drop(h)
        return F.normalize(self.proj(h), dim=-1)


def edge_index_from_adj(adj: sp.csr_matrix) -> torch.Tensor:
    coo = adj.tocoo()
    return torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)


def train_gat(data: dict, train_ids: np.ndarray, val_ids: np.ndarray, out_dir: Path, device: str, epochs: int = 200) -> torch.Tensor:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    x = torch.tensor(data["attrs"], dtype=torch.float32, device=device)
    y = torch.tensor(data["labels"], dtype=torch.float32, device=device)
    edge_index = edge_index_from_adj(data["adj"]).to(device)
    train_ids = torch.tensor(train_ids, dtype=torch.long, device=device)
    val_ids = torch.tensor(val_ids, dtype=torch.long, device=device)
    model = GATEncoder(x.size(1)).to(device)
    head = nn.Linear(256, 1).to(device)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=5e-4, weight_decay=5e-4)
    best_auc, best_state, patience = 0.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train(); head.train(); opt.zero_grad()
        h = model(x, edge_index)
        loss = F.binary_cross_entropy_with_logits(head(h).squeeze(-1)[train_ids], y[train_ids])
        loss.backward(); opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            model.eval(); head.eval()
            with torch.no_grad():
                scores = torch.sigmoid(head(model(x, edge_index)).squeeze(-1)[val_ids]).cpu().numpy()
                labels = y[val_ids].cpu().numpy()
            try:
                auc = roc_auc_score(labels, scores)
            except ValueError:
                auc = 0.5
            if auc > best_auc:
                best_auc, patience = auc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= 20:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        emb = model(x, edge_index).cpu()
    torch.save(emb, out_dir / "gnn_embeddings.pt")
    return emb


def trim(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text[:n] + ("..." if len(text) > n else "")


def add_neighbor_evidence(rows: list[dict], attrs: torch.Tensor, adj: sp.csr_matrix, texts: list[str], k_sim: int, k_dis: int, max_chars: int) -> list[dict]:
    out = []
    for row in rows:
        rec = dict(row)
        i = int(rec["node_id"])
        neigh = np.asarray(adj.indices[adj.indptr[i]:adj.indptr[i + 1]], dtype=np.int64)
        neigh = neigh[neigh != i]
        if len(neigh) == 0:
            rec["similar_neighbors"] = []
            rec["dissimilar_neighbors"] = []
            out.append(rec)
            continue
        sims = F.cosine_similarity(attrs[i:i + 1], attrs[torch.from_numpy(neigh)], dim=1).numpy()
        desc = np.argsort(-sims)
        asc = np.argsort(sims)
        sim_ids = [int(neigh[j]) for j in desc[:k_sim]]
        dis_ids = []
        for j in asc:
            nid = int(neigh[j])
            if nid not in sim_ids:
                dis_ids.append(nid)
            if len(dis_ids) >= k_dis:
                break
        def pack(ids):
            return [{"node_id": j, "similarity": float(sims[np.where(neigh == j)[0][0]]), "text": trim(texts[j], max_chars)} for j in ids]
        rec["similar_neighbors"] = pack(sim_ids)
        rec["dissimilar_neighbors"] = pack(dis_ids)
        out.append(rec)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASET_DIRS))
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gat-epochs", type=int, default=200)
    p.add_argument("--train-ratio", type=float, default=0.6)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k-sim", type=int, default=2)
    p.add_argument("--k-dis", type=int, default=2)
    p.add_argument("--max-neighbor-chars", type=int, default=160)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    data = load_dataset(args.dataset, args.data_root)
    stats = graph_stats(data["attrs"], data["adj"])
    rows = make_records(data, stats)
    train_rows, val_rows, test_rows = split_records(rows, args.train_ratio, args.val_ratio, args.seed)
    train_ids = np.array([r["node_id"] for r in train_rows])
    val_ids = np.array([r["node_id"] for r in val_rows])
    train_gat(data, train_ids, val_ids, out_dir, args.device, args.gat_epochs)
    with (out_dir / f"graph_context_{args.dataset}.json").open("w", encoding="utf-8") as f:
        json.dump({str(i): {"degree": int(stats["degree"][i]), "avg_cos_sim": round(float(stats["avg_cos_sim"][i]), 4), "feat_dev": round(float(stats["feat_dev"][i]), 4)} for i in range(len(rows))}, f)
    attrs = torch.tensor(data["attrs"], dtype=torch.float32)
    for name, split in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        write_jsonl(out_dir / f"{name}.jsonl", split)
        write_jsonl(out_dir / f"{name}.neighbors.jsonl", add_neighbor_evidence(split, attrs, data["adj"], data["texts"], args.k_sim, args.k_dis, args.max_neighbor_chars))
    print(f"Done: {args.dataset} → {out_dir}")


if __name__ == "__main__":
    main()
