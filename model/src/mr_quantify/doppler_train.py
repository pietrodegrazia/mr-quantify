"""Stage-2 jet-segmentation training loop.

Reference: the mitral-ai-tcc POC (``monai_single_screenshot_poc_v2.ipynb``).
Same architecture, loss, and optimizer; refactored to integrate with the
cascade codebase: configurable via YAML, checkpoint dictionary compatible
with :mod:`mr_quantify.doppler_infer`, optional validation split.

The training set is intentionally tiny (3 annotated screenshots from the
physician's first two procedures), so this trainer:

    * has no val split by default — best checkpoint is selected on
      training Dice, matching the POC behaviour. Pass ``--holdout-name``
      to leave one screenshot out for a sanity check;
    * uses very gentle augmentation (configurable);
    * defaults to 30 epochs.

Run:
    python -m mr_quantify.doppler_train --config configs/doppler_unet.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .data.doppler_dataset import DopplerJetDataset, _enumerate_pairs
from .models import build_doppler_unet
from .train import pick_device


def _binary_dice(pred_logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0e-6) -> float:
    """Threshold sigmoid(logits) at 0.5, compute mean Dice over the batch."""
    pred = (torch.sigmoid(pred_logits) > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    psum = pred.sum(dim=(1, 2, 3))
    tsum = target.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + eps) / (psum + tsum + eps)
    return float(dice.mean().item())


def _split_samples(samples, holdout_name: str | None):
    if not holdout_name:
        return samples, []
    train = [s for s in samples if s.name != holdout_name]
    holdout = [s for s in samples if s.name == holdout_name]
    if not holdout:
        raise ValueError(f"holdout-name {holdout_name!r} not found in dataset")
    return train, holdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--holdout-name", type=str, default=None,
                        help="Sample stem to leave out of training for a sanity check")
    parser.add_argument("--smoke", action="store_true", help="Tiny run, 3 epochs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    config_dir = Path(args.config).resolve().parent
    annotated_dir = (config_dir / cfg["data"]["annotated_dir"]).resolve()
    image_size = int(cfg["data"]["image_size"])

    samples = _enumerate_pairs(annotated_dir)
    samples = [s for s in samples if s.label_path is not None]
    if not samples:
        raise RuntimeError(f"No annotated screenshots under {annotated_dir}")
    train_samples, val_samples = _split_samples(samples, args.holdout_name)

    print(f"[doppler_train] train={len(train_samples)}  val={len(val_samples)} (holdout={args.holdout_name})")
    train_ds = DopplerJetDataset(samples=train_samples, image_size=image_size)
    val_ds = DopplerJetDataset(samples=val_samples, image_size=image_size) if val_samples else None

    train_loader = DataLoader(train_ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=True)
    val_loader = (
        DataLoader(val_ds, batch_size=1, shuffle=False) if val_ds is not None else None
    )

    device = pick_device(cfg["train"].get("device", "mps"))
    model = build_doppler_unet(
        in_channels=int(cfg["model"].get("in_channels", 3)),
        channels=cfg["model"]["channels"],
        strides=cfg["model"]["strides"],
        num_res_units=int(cfg["model"].get("num_res_units", 0)),
    ).to(device)
    if cfg["train"].get("init_from"):
        init_path = (config_dir / cfg["train"]["init_from"]).resolve()
        state = torch.load(init_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"[doppler_train] initialized weights from {init_path}")

    loss_fn = DiceCELoss(
        sigmoid=True,
        to_onehot_y=False,
        squared_pred=False,
        smooth_nr=0.0,
        smooth_dr=1.0e-5,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    epochs = args.epochs or int(cfg["train"]["epochs"])
    if args.smoke:
        epochs = min(epochs, 3)

    out_root = Path(cfg["logging"]["output_dir"])
    run_name = f'{cfg["logging"]["run_name"]}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    if args.smoke:
        run_name = "smoke_" + run_name
    ckpt_dir = out_root / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = ckpt_dir / "metrics.csv"
    csv_file = metrics_csv.open("w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "split", "loss", "dice"])

    best_score = -1.0
    for epoch in range(1, epochs + 1):
        # ----- train -----
        model.train()
        loss_sum = 0.0
        dice_sum = 0.0
        seen = 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False):
            imgs, msks, _ = batch
            imgs = imgs.to(device)
            msks = msks.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = loss_fn(logits, msks)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * imgs.size(0)
            dice_sum += _binary_dice(logits.detach(), msks) * imgs.size(0)
            seen += imgs.size(0)
        train_loss = loss_sum / max(seen, 1)
        train_dice = dice_sum / max(seen, 1)
        csv_writer.writerow([epoch, "train", f"{train_loss:.5f}", f"{train_dice:.5f}"])

        # ----- optional val (single screenshot) -----
        val_dice = None
        if val_loader is not None:
            model.eval()
            v_loss = 0.0
            v_dice = 0.0
            v_seen = 0
            with torch.no_grad():
                for imgs, msks, _ in val_loader:
                    imgs = imgs.to(device)
                    msks = msks.to(device).float()
                    logits = model(imgs)
                    v_loss += float(loss_fn(logits, msks).item()) * imgs.size(0)
                    v_dice += _binary_dice(logits, msks) * imgs.size(0)
                    v_seen += imgs.size(0)
            val_loss = v_loss / max(v_seen, 1)
            val_dice = v_dice / max(v_seen, 1)
            csv_writer.writerow([epoch, "val", f"{val_loss:.5f}", f"{val_dice:.5f}"])

        csv_file.flush()
        score = val_dice if val_dice is not None else train_dice
        msg = f"epoch {epoch:02d}/{epochs} train_loss={train_loss:.4f} train_dice={train_dice:.4f}"
        if val_dice is not None:
            msg += f" | val_dice={val_dice:.4f}"
        print(msg)

        if score > best_score:
            best_score = score
            ck = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "config": cfg,
                "best_score": best_score,
                "metric": "val_dice" if val_dice is not None else "train_dice",
            }
            torch.save(ck, ckpt_dir / "best.pt")
            (ckpt_dir / "best.json").write_text(json.dumps(
                {"epoch": epoch, "best_score": best_score, "metric": ck["metric"]},
                indent=2,
            ))
            print(f"  -> new best ({ck['metric']}={best_score:.4f})")

    csv_file.close()
    print(f"[doppler_train] best {('val' if val_loader else 'train')}_dice = {best_score:.4f}")
    print(f"[doppler_train] checkpoints written under {ckpt_dir}")


if __name__ == "__main__":
    main()
