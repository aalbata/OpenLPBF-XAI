"""Training and evaluation loops on cached encoder features.

Models here consume cached encoder features. Unimodal models get pooled
vectors; fusion models get spatial maps for both modalities. Training is
deterministic for a given seed and torch thread count. An interrupted run
resumes from its last completed epoch with the model, optimizer,
early-stopping and random-number-generator states of that epoch, so a
resumed run gives the same result as an uninterrupted one.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .losses import MultiTaskLoss
from .metrics import classification_metrics, severity_metrics
from .utils import CSVLogger, EarlyStopper, set_seed


def _with_retry(action, attempts: int = 30, wait: float = 0.2):
    """Run a file operation, retrying for a few seconds when it fails.

    On Windows a file that was written a moment earlier can be held briefly
    by another process (for example a virus scanner), and opening it again
    then fails with a sharing violation. The operation is repeated unchanged,
    so the result does not depend on the number of attempts.
    """
    for attempt in range(attempts):
        try:
            return action()
        except (OSError, RuntimeError):
            if attempt == attempts - 1:
                raise
            time.sleep(wait)


def _forward(model, batch, device):
    if len(batch) == 4:  # fusion: pb, ot, y_cls, y_sev
        pb, ot, y_cls, y_sev = [b.to(device) for b in batch]
        logit, sev = model(pb.float(), ot.float())
    else:  # unimodal: x, y_cls, y_sev
        x, y_cls, y_sev = [b.to(device) for b in batch]
        logit, sev = model(x.float())
    return logit, sev, y_cls, y_sev


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, sevs, ys, ysev = [], [], [], []
    for batch in loader:
        logit, sev, y_cls, y_sev = _forward(model, batch, device)
        logits.append(logit.cpu())
        sevs.append(sev.cpu())
        ys.append(y_cls.cpu())
        ysev.append(y_sev.cpu())
    prob = torch.sigmoid(torch.cat(logits)).numpy()
    sev100 = np.clip(torch.cat(sevs).numpy(), 0.0, 1.0) * 100.0
    y = torch.cat(ys).numpy().astype(int)
    ysev100 = torch.cat(ysev).numpy() * 100.0
    m = classification_metrics(y, prob)
    m.update(severity_metrics(ysev100, sev100))
    return m, prob, sev100, y, ysev100


def train_model(
    model,
    train_ds,
    val_ds,
    cfg: dict,
    run_name: str,
    results_dir: Path,
    seed: int,
    monitor: str = "balanced_accuracy",
) -> dict:
    """Train with early stopping on a validation metric and keep the best epoch.

    ``monitor`` is the validation metric that selects the epoch: balanced
    accuracy (higher is better, the setting of every reported main run) or
    ``sev_mae``, the mean absolute severity error (lower is better).
    """
    if monitor not in ("balanced_accuracy", "sev_mae"):
        raise ValueError(f"unknown validation metric {monitor!r}")
    set_seed(seed)
    device = torch.device("cpu")
    model.to(device)
    tcfg = cfg["training"]

    y_train = train_ds.tensors_y_cls().numpy()
    pos = max(int(y_train.sum()), 1)
    neg = max(len(y_train) - pos, 1)
    pos_weight = neg / pos if tcfg["pos_weight_from_train"] else 1.0

    loss_fn = MultiTaskLoss(pos_weight, tcfg["severity_loss_weight"])
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
    )
    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=tcfg["batch_size"])

    stopper = EarlyStopper(tcfg["early_stopping_patience"],
                           mode="min" if monitor == "sev_mae" else "max")
    resume_path = results_dir / "training_logs" / f"{run_name}.resume.pt"
    start_epoch = 0
    stopped = False
    best_state, best_epoch = None, -1
    log_path = results_dir / "training_logs" / f"{run_name}.csv"
    if resume_path.exists():
        saved = _with_retry(lambda: torch.load(resume_path, weights_only=False))
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        stopper.best = saved["stopper_best"]
        stopper.best_epoch = saved["stopper_best_epoch"]
        stopper.stale = saved["stopper_stale"]
        best_state = saved["best_state"]
        torch.set_rng_state(saved["rng_torch"])
        np.random.set_state(saved["rng_numpy"])
        random.setstate(saved["rng_python"])
        start_epoch = saved["epoch"] + 1
        stopped = saved["stopped"]
        # keep only the epochs covered by the saved state in the epoch log
        if log_path.exists():
            lines = log_path.read_text().splitlines(keepends=True)
            log_path.write_text("".join(
                [lines[0]] + [ln for ln in lines[1:]
                              if int(ln.split(",")[0]) <= saved["epoch"]]), newline="\n")
        print(f"  [resume] {run_name} from epoch {start_epoch}", flush=True)
    log = CSVLogger(
        log_path,
        ["epoch", "train_loss", "val_balanced_accuracy", "val_f1", "val_sev_mae"],
        append=start_epoch > 0,
    )

    epoch = start_epoch - 1
    # a run that had already stopped early when it was interrupted trains no further
    end_epoch = start_epoch if stopped else tcfg["epochs"]
    for epoch in range(start_epoch, end_epoch):
        model.train()
        tot, nb = 0.0, 0
        for batch in train_loader:
            opt.zero_grad()
            logit, sev, y_cls, y_sev = _forward(model, batch, device)
            loss = loss_fn(logit, sev, y_cls, y_sev)
            loss.backward()
            opt.step()
            tot += loss.detach().item()
            nb += 1
        vm, *_ = evaluate(model, val_loader, device)
        log.log({
            "epoch": epoch,
            "train_loss": round(tot / max(nb, 1), 5),
            "val_balanced_accuracy": round(vm["balanced_accuracy"], 5),
            "val_f1": round(vm["f1"], 5),
            "val_sev_mae": round(vm["sev_mae"], 4),
        })
        monitored = vm[monitor]
        if stopper.sign * monitored > stopper.best:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        stop = stopper.step(monitored, epoch)
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "stopper_best": stopper.best,
            "stopper_best_epoch": stopper.best_epoch,
            "stopper_stale": stopper.stale,
            "best_state": best_state,
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
            "rng_python": random.getstate(),
            "stopped": stop,
        }
        _with_retry(lambda: torch.save(state, resume_path))
        if stop:
            break
        best_epoch = stopper.best_epoch
    log.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    weights_path = results_dir / "weights" / f"{run_name}.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    final_state = model.state_dict()
    _with_retry(lambda: torch.save(final_state, weights_path))
    _with_retry(lambda: resume_path.unlink(missing_ok=True))
    return {"best_epoch": stopper.best_epoch, "epochs_ran": epoch + 1,
            "pos_weight": round(pos_weight, 3)}
