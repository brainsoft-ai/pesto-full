"""Generic offset sweep for DJT causal-aligned models with arbitrary km/offset_sec.
Usage: eval_ptdb_djt_km_offset.py <ckpt_path> <km> [offset_sec=0.037] [gamma=7] [hl=0.01]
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
    ckpt_path = sys.argv[1]
    km = int(sys.argv[2])
    offset_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 0.037
    gamma = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    hl = float(sys.argv[5]) if len(sys.argv) > 5 else 0.01

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    dm = AudioDataModule(
        audio_files="./data/ptdb.csv",
        annot_files="./data/ptdb_annot.csv",
        harmonics=[1], hop_duration=10.0, fmin=27.5, fmax=None,
        bins_per_semitone=3, n_bins=251, center_bins=True,
        gamma=gamma,
        batch_size=256, num_workers=0, pin_memory=False,
        filter_unvoiced=False, annot_offset=0, cache_dir="./cache",
        frontend="djt",
        djt_half_life_sec=hl,
        djt_kernel_multiplier=km,
        djt_refill_factor=0.0,
        djt_causal=True,
        djt_causal_offset_sec=offset_sec,
    )
    dm.prepare_data()
    dm.train_dataset = dm.load_data(Path("./data/ptdb.csv"), Path("./data/ptdb_annot.csv"))

    inputs_np = dm.train_dataset.inputs
    labels_np = dm.train_dataset.labels
    print(f"Total frames: {len(inputs_np)}, Voiced: {(labels_np > 0).sum()}")

    hparams = checkpoint.get("hparams", {})
    encoder_cfg = hparams.get("encoder", {})
    from src.models.networks.resnet1d import Resnet1d
    encoder = Resnet1d(**encoder_cfg)
    pitch_shift_kwargs = hparams.get("pitch_shift", {"min_steps": -16, "max_steps": 16})
    model = PESTO(encoder=encoder, optimizer=torch.optim.Adam, pitch_shift_kwargs=pitch_shift_kwargs)
    state_dict = {k.replace("encoder.", "", 1): v for k, v in checkpoint["state_dict"].items()
                  if k.startswith("encoder.")}
    encoder.load_state_dict(state_dict)
    if "shift" in checkpoint["state_dict"]:
        model.shift = checkpoint["state_dict"]["shift"]
    print(f"Loaded shift: {model.shift.item():.3f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    transform = ToLogMagnitude().to(device)

    all_preds = []
    with torch.no_grad():
        for i in range(0, len(inputs_np), 512):
            batch = inputs_np[i:i+512]
            x = torch.view_as_complex(torch.from_numpy(batch)).to(device)
            x = transform(x)
            preds = model(x)
            all_preds.append(preds.cpu().numpy())
    predictions = np.concatenate(all_preds)
    labels = labels_np

    print(f"\n{'Offset':>8s}  {'RPA':>8s}  {'RCA':>8s}  {'OA':>8s}")
    print("-" * 40)
    for offset in range(-10, 6):
        if offset > 0:
            p = predictions[:-offset]; l = labels[offset:]
        elif offset < 0:
            p = predictions[-offset:]; l = labels[:offset]
        else:
            p = predictions; l = labels
        metrics = MIREvalCallback.compute_metrics(p, l)
        marker = " <--" if offset == 0 else ""
        print(f"{offset:>+8d}  {metrics['RPA']:>8.4f}  {metrics['RCA']:>8.4f}  {metrics['OA']:>8.4f}{marker}")


if __name__ == "__main__":
    main()
