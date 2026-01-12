"""Training loop for CAMUS multi-class segmentation on macOS MPS.

Run:
    python -m mr_quantify.train --config configs/camus_unet.yaml
    python -m mr_quantify.train --config configs/camus_unet.yaml --epochs 5 --smoke
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import load_config, resolve_camus_root
from .data import build_dataloaders, load_split
from .data.transforms import AugmentationConfig
from .losses import DiceCELoss
from .metrics import MetricAccumulator, predict_classes
from .models import build_unet


def pick_device(requested: str) -> torch.device:
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_aug(train_cfg: dict) -> AugmentationConfig:
    a = train_cfg.get("augmentation", {})
    zr = a.get("zoom_range", [0.9, 1.1])
    return AugmentationConfig(
        rotation_deg=float(a.get("rotation_deg", 10)),
        zoom_min=float(zr[0]),
        zoom_max=float(zr[1]),
        brightness=float(a.get("brightness", 0.1)),
        enabled=True,
    )


def run_epoch(
    model, loader, loss_fn, optimizer, device, num_classes, *, train: bool, writer: SummaryWriter, global_step: int, log_every: int
):
    model.train(mode=train)
    accumulator = MetricAccumulator(num_classes=num_classes, device="cpu")
    total_loss = 0.0
    seen = 0
    pbar = tqdm(loader, desc="train" if train else "val", leave=False)
    for batch_idx, (img, msk, _meta) in enumerate(pbar):
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(img)
            loss, parts = loss_fn(logits, msk)
        if train:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * img.size(0)
        seen += img.size(0)
        with torch.no_grad():
            pred = predict_classes(logits)
            accumulator.update(pred.cpu(), msk.cpu())
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        if train and writer is not None and (batch_idx % log_every == 0):
            writer.add_scalar("train/loss_step", loss.item(), global_step + batch_idx)
            writer.add_scalar("train/dice_step", float(parts["dice"]), global_step + batch_idx)
            writer.add_scalar("train/ce_step", float(parts["ce"]), global_step + batch_idx)
    metrics = accumulator.compute()
    metrics["loss"] = total_loss / max(seen, 1)
    return metrics, global_step + len(loader)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--smoke", action="store_true", help="Tiny run for sanity check")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    camus_root = resolve_camus_root(cfg, args.config)
    # Persist the absolute path so evaluate.py / infer.py can reload regardless of CWD.
    cfg["data"]["camus_root_abs"] = str(camus_root)

    splits = load_split(camus_root)
    if args.smoke:
        splits = type(splits)(train=splits.train[:8], val=splits.val[:4], test=splits.test[:4])

    aug = make_aug(cfg["train"])
    train_loader, val_loader, _ = build_dataloaders(
        camus_root=camus_root,
        splits=splits,
        view=cfg["data"]["view"],
        frames=cfg["data"]["frames"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"].get("num_workers", 0) if not args.smoke else 0,
        augmentation=aug,
    )

    device = pick_device(cfg["train"].get("device", "mps"))
    print(f"[train] device={device}, train_samples={len(train_loader.dataset)}, val_samples={len(val_loader.dataset)}")

    model_cfg = cfg["model"]
    num_classes = cfg["data"]["num_classes"]
    model = build_unet(
        num_classes=num_classes,
        channels=model_cfg["channels"],
        strides=model_cfg["strides"],
        num_res_units=model_cfg["num_res_units"],
        dropout=model_cfg.get("dropout", 0.1),
    ).to(device)

    loss_fn = DiceCELoss(
        num_classes=num_classes,
        dice_weight=cfg["loss"]["dice_weight"],
        ce_weight=cfg["loss"]["ce_weight"],
        include_background_in_dice=cfg["loss"].get("include_background_in_dice", False),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    epochs = args.epochs if args.epochs is not None else int(cfg["train"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_dir = Path(cfg["logging"]["output_dir"])
    run_name = f'{cfg["logging"]["run_name"]}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    if args.smoke:
        run_name = "smoke_" + run_name
    ckpt_dir = out_dir / "checkpoints" / run_name
    runs_dir = out_dir / "runs" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(runs_dir))

    metrics_csv = out_dir / "metrics.csv"
    csv_exists = metrics_csv.exists()
    csv_file = metrics_csv.open("a", newline="")
    writer_csv = csv.writer(csv_file)
    if not csv_exists:
        writer_csv.writerow(["run", "epoch", "split", "loss", "mean_dice_fg", "mean_iou_fg", "pixel_accuracy"])

    start_epoch = 0
    best_score = -1.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck.get("epoch", 0) + 1
        best_score = ck.get("best_score", -1.0)
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}")

    global_step = 0
    log_every = int(cfg["logging"].get("log_every_n_steps", 20))
    for epoch in range(start_epoch, epochs):
        print(f"\n=== Epoch {epoch + 1}/{epochs} ===")
        train_metrics, global_step = run_epoch(
            model, train_loader, loss_fn, optimizer, device, num_classes,
            train=True, writer=writer, global_step=global_step, log_every=log_every,
        )
        val_metrics, _ = run_epoch(
            model, val_loader, loss_fn, optimizer, device, num_classes,
            train=False, writer=writer, global_step=0, log_every=log_every,
        )
        scheduler.step()

        for split_name, metrics in (("train", train_metrics), ("val", val_metrics)):
            writer.add_scalar(f"{split_name}/loss_epoch", metrics["loss"], epoch)
            writer.add_scalar(f"{split_name}/mean_dice_fg", metrics["mean_dice_fg"], epoch)
            writer.add_scalar(f"{split_name}/mean_iou_fg", metrics["mean_iou_fg"], epoch)
            writer.add_scalar(f"{split_name}/pixel_accuracy", metrics["pixel_accuracy"], epoch)
            writer_csv.writerow([
                run_name, epoch, split_name,
                f'{metrics["loss"]:.5f}',
                f'{metrics["mean_dice_fg"]:.5f}',
                f'{metrics["mean_iou_fg"]:.5f}',
                f'{metrics["pixel_accuracy"]:.5f}',
            ])
        csv_file.flush()
        print(
            f"train: loss={train_metrics['loss']:.4f} dice={train_metrics['mean_dice_fg']:.4f} | "
            f"val: loss={val_metrics['loss']:.4f} dice={val_metrics['mean_dice_fg']:.4f}"
        )

        score = val_metrics["mean_dice_fg"]
        ck = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": cfg,
            "best_score": max(score, best_score),
        }
        torch.save(ck, ckpt_dir / "last.pt")
        if score > best_score:
            best_score = score
            torch.save(ck, ckpt_dir / "best.pt")
            (ckpt_dir / "best.json").write_text(json.dumps({"epoch": epoch, "mean_dice_fg": score}, indent=2))
            print(f"  -> new best mean_dice_fg={score:.4f}")

    csv_file.close()
    writer.close()


if __name__ == "__main__":
    main()
