from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ncm import _gnn_ctx, freeze_base_model, replace_linear_with_ncm, save_checkpoint
from prompts import build_prompt
from metrics import compute_metrics, best_threshold


class N2NSCDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, gnn_embeddings: torch.Tensor, pos_id: int, neg_id: int, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.gnn_embeddings = gnn_embeddings
        self.pos_id = pos_id
        self.neg_id = neg_id
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        target = self.pos_id if int(row["label"]) == 1 else self.neg_id
        prompt_ids = self.tokenizer.encode(build_prompt(row), add_special_tokens=True, truncation=True, max_length=self.max_length - 1)
        node_id = int(row.get("node_id", 0))
        return {
            "input_ids": torch.tensor(prompt_ids + [target], dtype=torch.long),
            "labels": torch.tensor([-100] * len(prompt_ids) + [target], dtype=torch.long),
            "h_gnn": self.gnn_embeddings[node_id].float(),
            "label": int(row["label"]),
        }


def collate(batch: list[dict]) -> dict:
    max_len = max(x["input_ids"].numel() for x in batch)
    input_ids, labels, masks = [], [], []
    for x in batch:
        pad = max_len - x["input_ids"].numel()
        input_ids.append(F.pad(x["input_ids"], (0, pad), value=0))
        labels.append(F.pad(x["labels"], (0, pad), value=-100))
        masks.append(F.pad(torch.ones_like(x["input_ids"]), (0, pad), value=0))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(masks),
        "h_gnn": torch.stack([x["h_gnn"] for x in batch]),
        "label": torch.tensor([x["label"] for x in batch]),
    }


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


def evaluate(model, loader, device, pos_id: int, neg_id: int) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    losses, scores, labels = [], [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            y = batch["labels"].to(device)
            _gnn_ctx.current_h_gnn = batch["h_gnn"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=y)
            logits = out.logits
            _gnn_ctx.current_h_gnn = None
            losses.append(float(out.loss.item()))
            pos = logits[:, -2, pos_id]
            neg = logits[:, -2, neg_id]
            scores.extend(torch.softmax(torch.stack([neg, pos], dim=1), dim=1)[:, 1].float().cpu().tolist())
            labels.extend(batch["label"].numpy().tolist())
    return float(np.mean(losses)), np.array(scores), np.array(labels)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-model", required=True)
    p.add_argument("--train-data", default=None)
    p.add_argument("--val-data", default=None)
    p.add_argument("--gnn-embeddings", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--target-modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--scaler-hidden", type=int, default=128)
    p.add_argument("--scale-strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    data_dir = Path(args.data_dir)
    train_path = Path(args.train_data) if args.train_data else data_dir / "train.neighbors.jsonl"
    val_path = Path(args.val_data) if args.val_data else data_dir / "val.neighbors.jsonl"
    gnn_path = Path(args.gnn_embeddings) if args.gnn_embeddings else data_dir / "gnn_embeddings.pt"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pos_id, neg_id = token_ids(tokenizer)
    gnn_embeddings = torch.load(gnn_path, map_location="cpu", weights_only=True)

    train_ds = N2NSCDataset(read_jsonl(train_path), tokenizer, gnn_embeddings, pos_id, neg_id, args.max_length)
    val_ds = N2NSCDataset(read_jsonl(val_path), tokenizer, gnn_embeddings, pos_id, neg_id, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    try:
        import flash_attn
        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(args.base_model, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation=attn_impl)
    replace_linear_with_ncm(model, set(args.target_modules), args.lora_r, args.lora_alpha, gnn_embeddings.size(1), args.scaler_hidden, args.scale_strength)
    freeze_base_model(model)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = max(1, (len(train_loader) // args.grad_accum + int(len(train_loader) % args.grad_accum > 0)) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"r": args.lora_r, "alpha": args.lora_alpha, "target_modules": args.target_modules, "d_gnn": gnn_embeddings.size(1), "scaler_hidden": args.scaler_hidden, "scale_strength": args.scale_strength, "base_model": args.base_model}

    best, bad = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train(); opt.zero_grad()
        losses = []
        for step, batch in enumerate(train_loader, 1):
            _gnn_ctx.current_h_gnn = batch["h_gnn"].to(device)
            loss = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device), labels=batch["labels"].to(device)).loss / args.grad_accum
            _gnn_ctx.current_h_gnn = None
            loss.backward()
            losses.append(float(loss.item() * args.grad_accum))
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        val_loss, val_scores, val_labels = evaluate(model, val_loader, device, pos_id, neg_id)
        thr = best_threshold(val_scores, val_labels)
        ms = compute_metrics(val_scores, val_labels, thr)
        print(f"epoch={epoch} train_loss={np.mean(losses):.4f} val_loss={val_loss:.4f} auprc={ms['AUPRC']:.4f} fraud_f1={ms['Fraud_F1']:.4f}")
        if ms["AUPRC"] > best:
            best, bad = ms["AUPRC"], 0
            save_checkpoint(model, tokenizer, out_dir / "best", cfg)
        else:
            bad += 1
            if bad >= args.patience:
                break
    save_checkpoint(model, tokenizer, out_dir / "final", cfg)


if __name__ == "__main__":
    main()
