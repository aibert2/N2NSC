from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GNNContext(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.current_h_gnn: Optional[torch.Tensor] = None


_gnn_ctx = _GNNContext()


class NodeScaler(nn.Module):
    def __init__(self, d_gnn: int, hidden: int, r: int, scale_strength: float = 1.0):
        super().__init__()
        self.scale_strength = scale_strength
        self.net = nn.Sequential(nn.Linear(d_gnn, hidden), nn.GELU(), nn.Linear(hidden, r))
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h_gnn: torch.Tensor) -> torch.Tensor:
        return 1.0 + self.scale_strength * torch.tanh(self.net(h_gnn))


class NCMLinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, d_gnn: int, scaler_hidden: int = 128, scale_strength: float = 1.0):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = nn.Parameter(base.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(base.bias.data.clone(), requires_grad=False) if base.bias is not None else None
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.node_scaler = NodeScaler(d_gnn, scaler_hidden, r, scale_strength)
        self.scaling = alpha / r
        self.r = r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        h = _gnn_ctx.current_h_gnn
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        if h is None:
            return base_out + self.scaling * F.linear(F.linear(x, a), b)

        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        batch = h.shape[0]
        seq_len = x2.shape[0] // batch
        scale = self.node_scaler(h.float()).to(x.dtype)
        z = F.linear(x2, a).view(batch, seq_len, self.r)
        z = (z * scale.unsqueeze(1)).reshape(-1, self.r)
        out = F.linear(z, b).view(shape[:-1] + (self.out_features,))
        return base_out + self.scaling * out


def replace_linear_with_ncm(module: nn.Module, target_names: set[str], r: int, alpha: int, d_gnn: int, scaler_hidden: int = 128, scale_strength: float = 1.0, prefix: str = "") -> list[str]:
    replaced = []
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if name in target_names and isinstance(child, nn.Linear):
            setattr(module, name, NCMLinear(child, r, alpha, d_gnn, scaler_hidden, scale_strength))
            replaced.append(full)
        else:
            replaced.extend(replace_linear_with_ncm(child, target_names, r, alpha, d_gnn, scaler_hidden, scale_strength, full))
    return replaced


def freeze_base_model(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_A" in name or ".lora_B" in name or ".node_scaler." in name)


def save_checkpoint(model: nn.Module, tokenizer, output_dir: str | Path, config: dict) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "ncm_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, NCMLinear):
            state[f"{name}.lora_A"] = mod.lora_A.detach().cpu()
            state[f"{name}.lora_B"] = mod.lora_B.detach().cpu()
            for pname, p in mod.node_scaler.named_parameters():
                state[f"{name}.node_scaler.{pname}"] = p.detach().cpu()
    torch.save(state, output_dir / "ncm_weights.pt")
    tokenizer.save_pretrained(output_dir)


def load_model(checkpoint_dir: str | Path, base_model: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    checkpoint_dir = Path(checkpoint_dir)
    with (checkpoint_dir / "ncm_config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    try:
        import flash_attn
        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation=attn_impl)
    replace_linear_with_ncm(model, set(cfg["target_modules"]), cfg["r"], cfg["alpha"], cfg["d_gnn"], cfg.get("scaler_hidden", 128), cfg.get("scale_strength", 1.0))
    state = torch.load(checkpoint_dir / "ncm_weights.pt", map_location="cpu", weights_only=True)
    for name, mod in model.named_modules():
        if isinstance(mod, NCMLinear) and f"{name}.lora_A" in state:
            mod.lora_A.data.copy_(state[f"{name}.lora_A"])
            mod.lora_B.data.copy_(state[f"{name}.lora_B"])
            for pname, p in mod.node_scaler.named_parameters():
                key = f"{name}.node_scaler.{pname}"
                if key in state:
                    p.data.copy_(state[key])
    return model.to(device).eval()
