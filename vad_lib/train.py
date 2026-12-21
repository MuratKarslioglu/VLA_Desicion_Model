"""Eğitim döngüsü, ölçütler ve gecikme ölçümü."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .terrain import SAFE_THRESHOLD


def pick_device() -> torch.device:
    """cuda (Colab/Jetson) > mps (Mac) > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def decision_metrics(scores: np.ndarray, y: np.ndarray, hazards: np.ndarray) -> dict:
    """scores: (n, hücre) yüksek = seç. Karar ölçütleri:

    top1      : tam doğru hücreyi seçme oranı
    top2      : doğru hücre en yüksek 2 puan içinde mi
    regret    : seçilen hücrenin tehlikesi - en iyi hücrenin tehlikesi (düşük iyi)
    safe_rate : seçilen hücre güvenli eşiğin altında mı (iniş yeri olarak kullanılabilir mi)
    """
    n = len(y)
    chosen = scores.argmax(1)
    chosen_hazard = hazards[np.arange(n), chosen]
    best_hazard = hazards.min(1)
    top2 = np.argsort(-scores, 1)[:, :2]
    return {
        "top1": float((chosen == y).mean()),
        "top2": float((top2 == y[:, None]).any(1).mean()),
        "regret": float((chosen_hazard - best_hazard).mean()),
        "safe_rate": float((chosen_hazard < SAFE_THRESHOLD).mean()),
    }


@torch.no_grad()
def predict_scores(model: nn.Module, X: np.ndarray, device, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def fit(model, Xtr, ytr, Xva, yva, hazards_va, epochs=8, lr=2e-3, batch=64,
        device=None, soft_temp=None, hazards_tr=None, seed=0, verbose=True):
    """Modeli eğitir, her epoch'ta doğrulama ölçütlerini kaydeder.

    soft_temp verilirse hedef, tehlikelerden üretilen yumuşak dağılım olur
    (softmax(-hazard / T)); en iyi iki hücre arasındaki küçük farkı daha iyi öğretir.
    """
    device = device or pick_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    history = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(Xtr))
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            xb = torch.from_numpy(Xtr[idx]).to(device)
            logits = model(xb)
            if soft_temp is not None:
                target = torch.softmax(-torch.from_numpy(hazards_tr[idx]).to(device) / soft_temp, 1)
                loss = F.kl_div(F.log_softmax(logits, 1), target, reduction="batchmean")
            else:
                loss = F.cross_entropy(logits, torch.from_numpy(ytr[idx]).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        m = decision_metrics(predict_scores(model, Xva, device), yva, hazards_va)
        m.update(epoch=epoch + 1, train_loss=float(np.mean(losses)))
        history.append(m)
        if verbose:
            print(f"epoch {epoch+1:2d}  loss {m['train_loss']:.3f}  val top1 {m['top1']:.3f}  "
                  f"regret {m['regret']:.3f}  safe {m['safe_rate']:.3f}")
    return history


@torch.no_grad()
def measure_latency(model, input_shape=(1, 3, 96, 96), device=None, warmup=10, runs=50) -> dict:
    """Tek görüntü gecikmesi (ms). Isınma sonrası medyan ve p95. Jetson'da aynı protokol."""
    device = device or torch.device("cpu")
    model.eval().to(device)
    x = torch.randn(*input_shape, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "fps": float(1000 / np.median(times))}
