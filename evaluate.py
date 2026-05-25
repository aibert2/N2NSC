from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ncm import _gnn_ctx, load_model
from metrics import best_threshold, compute_metrics
from prompts import build_prompt


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def token_ids(tokenizer) -> tuple[int, int]:
    pos = tokenizer.encode("anomaly", add_special_tokens=False)
    neg = tokenizer.encode("normal", add_special_tokens=False)
    if len(pos) != 1 or len(neg) != 1:
        pos = tokenizer.encode(" anomaly", add_special_tokens=False)
        neg = tokenizer.encode(" normal", add_special_tokens=False)
    if len(pos) != 1 or len(neg) != 1:
        raise ValueError("The answer words 'anomaly' and 'normal' must tokenize to one token each.")
    return pos[0], neg[0]


@torch.no_grad()
def predict(model, tokenizer, rows: list[dict], gnn_embeddings: torch.Tensor, device: torch.device, batch_size: int, max_length: int, pos_id: int, neg_id: int) -> np.ndarray:
    scores = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [build_prompt(x) for x in batch]
        enc = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        node_ids = [int(x.get("node_id", 0)) for x in batch]
        _gnn_ctx.current_h_gnn = torch.stack([gnn_embeddings[i].float() for i in node_ids]).to(device)
        logits = model(**enc).logits
        _gnn_ctx.current_h_gnn = None
        last = enc["attention_mask"].sum(dim=1) - 1
        pos = logits[torch.arange(len(batch), device=device), last, pos_id]
        neg = logits[torch.arange(len(batch), device=device), last, neg_id]
        scores.extend(torch.softmax(torch.stack([neg, pos], dim=1), dim=1)[:, 1].float().cpu().tolist())
    return np.array(scores)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-model", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--test-data", default=None)
    p.add_argument("--val-data", default=None)
    p.add_argument("--gnn-embeddings", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=1536)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    test_path = Path(args.test_data) if args.test_data else data_dir / "test.neighbors.jsonl"
    val_path = Path(args.val_data) if args.val_data else data_dir / "val.neighbors.jsonl"
    gnn_path = Path(args.gnn_embeddings) if args.gnn_embeddings else data_dir / "gnn_embeddings.pt"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pos_id, neg_id = token_ids(tokenizer)
    gnn_embeddings = torch.load(gnn_path, map_location="cpu", weights_only=True)
    model = load_model(args.model, args.base_model, device)

    val_rows = read_jsonl(val_path)
    test_rows = read_jsonl(test_path)
    val_scores = predict(model, tokenizer, val_rows, gnn_embeddings, device, args.batch_size, args.max_length, pos_id, neg_id)
    test_scores = predict(model, tokenizer, test_rows, gnn_embeddings, device, args.batch_size, args.max_length, pos_id, neg_id)
    val_labels = np.array([x["label"] for x in val_rows])
    test_labels = np.array([x["label"] for x in test_rows])
    threshold = best_threshold(val_scores, val_labels)
    metrics = compute_metrics(test_scores, test_labels, threshold)
    metrics.update({"model": args.model, "threshold_source": "val_calibrated"})
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (out_dir / "preds.jsonl").open("w", encoding="utf-8") as f:
        for row, score in zip(test_rows, test_scores.tolist()):
            f.write(json.dumps({"node_id": row["node_id"], "label": row["label"], "score": round(score, 4), "pred": int(score >= threshold)}) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
