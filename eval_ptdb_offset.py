"""Evaluate PTDB with annotation offset correction.

Usage:
    CUDA_VISIBLE_DEVICES=6 python eval_ptdb_offset.py <ckpt_path>
"""
import sys
import numpy as np
import torch
from pathlib import Path

from src.data.audio_datamodule import AudioDataModule
from src.models.pesto import PESTO
from src.callbacks.mir_eval import MIREvalCallback
from src.data.transforms import ToLogMagnitude


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else \
        "logs/train/runs/2026-03-16_21-39-32/pesto-rk2s/pa1tr1nt/checkpoints/epoch=49-step=157800.ckpt"

    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Reconstruct datamodule for PTDB
    dm = AudioDataModule(
        audio_files="./data/ptdb.csv",
        annot_files="./data/ptdb_annot.csv",
        harmonics=[1],
        hop_duration=10.0,
        fmin=27.5,
        fmax=None,
        bins_per_semitone=3,
        n_bins=251,
        center_bins=True,
        gamma=7,
        batch_size=256,
        num_workers=0,
        pin_memory=False,
        filter_unvoiced=False,  # evaluate on ALL frames
        annot_offset=0,
        cache_dir="./cache",
    )
    dm.prepare_data()
    dm.train_dataset = dm.load_data(Path("./data/ptdb.csv"), Path("./data/ptdb_annot.csv"))

    # Get all inputs and labels
    inputs_np = dm.train_dataset.inputs
    labels_np = dm.train_dataset.labels
    n_total = len(inputs_np)
    print(f"Total frames: {n_total}")
    print(f"Voiced frames: {(labels_np > 0).sum()} ({100*(labels_np > 0).mean():.1f}%)")

    # Load model
    hparams = checkpoint.get("hparams", {})
    encoder_cfg = hparams.get("encoder", {})

    # Build encoder from checkpoint hparams
    from src.models.networks.resnet1d import Resnet1d
    encoder = Resnet1d(**encoder_cfg)

    # Create a minimal PESTO model
    pitch_shift_kwargs = hparams.get("pitch_shift", {"min_steps": -16, "max_steps": 16})
    model = PESTO(
        encoder=encoder,
        optimizer=torch.optim.Adam,
        pitch_shift_kwargs=pitch_shift_kwargs,
    )

    # Load weights
    state_dict = {k.replace("encoder.", "", 1): v for k, v in checkpoint["state_dict"].items()
                  if k.startswith("encoder.")}
    encoder.load_state_dict(state_dict)

    # Load shift
    if "shift" in checkpoint["state_dict"]:
        model.shift = checkpoint["state_dict"]["shift"]
    print(f"Loaded shift: {model.shift.item():.3f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    transform = ToLogMagnitude().to(device)

    # Run inference in batches
    batch_size = 512
    all_preds = []
    with torch.no_grad():
        for i in range(0, n_total, batch_size):
            batch = inputs_np[i:i+batch_size]
            x = torch.view_as_complex(torch.from_numpy(batch)).to(device)
            x = transform(x)  # complex -> log magnitude
            preds = model(x)
            all_preds.append(preds.cpu().numpy())

    predictions = np.concatenate(all_preds)
    labels = labels_np

    # Compute metrics for different offsets
    print(f"\n{'Offset':>8s}  {'RPA':>8s}  {'RCA':>8s}  {'OA':>8s}")
    print("-" * 40)
    for offset in range(-3, 4):
        if offset > 0:
            p = predictions[:-offset]
            l = labels[offset:]
        elif offset < 0:
            p = predictions[-offset:]
            l = labels[:offset]
        else:
            p = predictions
            l = labels

        metrics = MIREvalCallback.compute_metrics(p, l)
        marker = " <--" if offset == 0 else ""
        print(f"{offset:>+8d}  {metrics['RPA']:>8.4f}  {metrics['RCA']:>8.4f}  {metrics['OA']:>8.4f}{marker}")


if __name__ == "__main__":
    main()
