"""Model Eğitimi Modülü - CNN (log-Mel).
Erken durdurma ve en iyi epoch seçimi doğrulama katındaki makro F1'e göre yapılır.
Her epoch sonunda checkpoint alınır; Colab oturumu kapanırsa aynı komut kaldığı yerden devam eder (R5).

  python -m src.train_cnn                      # 5 tur
  python -m src.train_cnn --folds 0 --epochs 5 # hızlı deneme
  python -m src.train_cnn --final              # nihai model (prototip için)
  python -m src.train_cnn --pad repeat         # tekrar dolgusuyla (ayrı önbellek / model adları)
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .cnn_model import SoundCNN
from .data_manager import load_meta, split_indices
from .features import build_cache
from .utils import load_json, save_json, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def augment(x: torch.Tensor) -> torch.Tensor:
    """Sadece eğitimde ve yalnızca config.CNN_AUGMENT açıksa. Zaman kaydırma + küçük frekans kaydırma.
    Gürültü EKLENMEZ: gürültü deneylerinin sonucunu bozmamak için (R2)."""
    B = x.shape[0]
    out = torch.empty_like(x)
    t_shifts = torch.randint(-20, 21, (B,))
    f_shifts = torch.randint(-2, 3, (B,))
    for i in range(B):
        out[i] = torch.roll(x[i], shifts=(int(f_shifts[i]), int(t_shifts[i])), dims=(1, 2))
    return out


def predict_logits(model, X, bs=128):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            outs.append(model(torch.from_numpy(X[i:i + bs]).to(DEVICE)).cpu())
    return torch.cat(outs).numpy()


def normalize(L, mean, std):
    return ((L - mean) / std)[:, None].astype(np.float32)


def fit(Ltr, ytr, Lva=None, yva=None, epochs=40, lr=1e-3, patience=8, bs=32, ckpt=None):
    mean, std = float(Ltr.mean()), float(Ltr.std() + 1e-6)
    Xtr = normalize(Ltr, mean, std)
    Xva = normalize(Lva, mean, std) if Lva is not None else None
    g = torch.Generator().manual_seed(C.SEED)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=bs, shuffle=True, generator=g)
    counts = np.bincount(ytr, minlength=len(C.CLASSES)).astype(np.float32)
    w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), device=DEVICE)
    model = SoundCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=w)                  # sınıf ağırlıklandırma (R2)
    state = {"epoch": 0, "best_f1": -1.0, "best_epoch": 0, "best_state": None, "bad": 0, "history": []}

    if ckpt is not None and ckpt.exists():
        s = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        state = s["state"]
        print(f"  checkpoint'ten devam: epoch {state['epoch']}")

    for ep in range(state["epoch"], epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            if C.CNN_AUGMENT:
                xb = augment(xb)
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        state["epoch"] = ep + 1
        msg = f"  epoch {ep + 1:3d} kayip={tot / len(Xtr):.4f}"
        hist = {"epoch": ep + 1, "train_loss": tot / len(Xtr)}
        if Xva is not None:
            f1 = f1_score(yva, predict_logits(model, Xva).argmax(1), average="macro")
            msg += f" dogrulama makroF1={f1:.4f}"
            hist["val_macro_f1"] = float(f1)
            if f1 > state["best_f1"]:
                state.update(best_f1=f1, best_epoch=ep + 1, bad=0,
                             best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            else:
                state["bad"] += 1
        state.setdefault("history", []).append(hist)   # eğitim eğrisi grafiği için
        print(msg)
        if ckpt is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "state": state}, ckpt)
        if Xva is not None and state["bad"] >= patience:
            print("  erken durdurma")
            break

    if state["best_state"] is not None:
        model.load_state_dict(state["best_state"])
    return model, {"mean": mean, "std": std, "best_epoch": state["best_epoch"], "augment": C.CNN_AUGMENT,
                   "val_macro_f1": state["best_f1"], "history": state.get("history", [])}


def save_model(model, info, path):
    torch.save({"state_dict": model.state_dict(), **info}, path)


def load_model(path):
    d = torch.load(path, map_location=DEVICE, weights_only=False)
    m = SoundCNN().to(DEVICE)
    m.load_state_dict(d["state_dict"])
    m.eval()
    return m, d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(C.N_FOLDS)))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pad", choices=C.PAD_MODES, default=C.PAD_MODE,
                    help="kısa klip dolgusu; config.PAD_MODE dışındaki mod ayrı önbellek ve model adı kullanır")
    a = ap.parse_args()
    set_seed()
    meta = load_meta()
    sfx = "" if a.pad == C.PAD_MODE else f"_{a.pad}"          # ör. cnn_zero_fold0.pt
    _, L = build_cache(meta, "clean", pad=a.pad)              # önbellek adı dolguya göre (cache_tag)
    y = meta["label"].map(C.CLASS_TO_IDX).to_numpy()
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if a.final:
        ep = int(np.median([load_json(C.RESULTS_DIR / f"cnn{sfx}_fold{k}_train.json")["best_epoch"]
                            for k in range(C.N_FOLDS)]))
        print(f"[CNN] nihai model, {ep} epoch, tum veri")
        model, info = fit(L, y, epochs=max(ep, 1), lr=a.lr)
        info["pad"] = a.pad
        save_model(model, info, C.MODELS_DIR / f"cnn{sfx}_final.pt")
    else:
        for k in a.folds:
            set_seed()
            tr, va, _ = split_indices(meta, k)
            print(f"[CNN] tur {k}: egitim={len(tr)} dogrulama={len(va)} cihaz={DEVICE}")
            model, info = fit(L[tr], y[tr], L[va], y[va], epochs=a.epochs, lr=a.lr,
                              ckpt=C.MODELS_DIR / f"cnn{sfx}_fold{k}.ckpt")
            info["pad"] = a.pad                               # modelle birlikte saklanır
            save_model(model, info, C.MODELS_DIR / f"cnn{sfx}_fold{k}.pt")
            save_json({"fold": k, "lr": a.lr, **info}, C.RESULTS_DIR / f"cnn{sfx}_fold{k}_train.json")
            (C.MODELS_DIR / f"cnn{sfx}_fold{k}.ckpt").unlink(missing_ok=True)
