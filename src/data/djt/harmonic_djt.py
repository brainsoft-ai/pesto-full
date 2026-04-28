"""HarmonicDJT: Drop-in replacement for HarmonicCQT using Green Function DJT.

Produces the same output format as HarmonicCQT with output_format="Complex":
    (num_channels, num_harmonics, num_freqs, num_timesteps, 2)
where the last dimension is (real, imag).
"""
import numpy as np
import torch
import torch.nn as nn

from .djt_config import DJTConfig
from .djt_fwd import DJTFwd


class HarmonicDJT(nn.Module):
    def __init__(
            self,
            harmonics,
            sr: int = 22050,
            hop_length: int = 512,
            fmin: float = 32.7,
            fmax=None,
            bins_per_semitone: int = 1,
            n_bins: int = 84,
            center_bins: bool = True,
            gamma: int = 0,
            half_life_sec: float = 0.01,
            kernel_multiplier: int = 8,
            refill_factor: float = 0.0,
            causal: bool = False,
            causal_offset_samples: int = 0,
            causal_offset_sec: float = 0.0,
    ):
        super().__init__()

        if center_bins:
            fmin = fmin / 2 ** ((bins_per_semitone - 1) / (24 * bins_per_semitone))

        bins_per_octave = 12 * bins_per_semitone
        hop_ms = int(hop_length / sr * 1000 + 0.5)

        self.djt_list = nn.ModuleList()
        self.norm_factors = []  # per-harmonic normalization factors
        for h in harmonics:
            h_fmin = h * fmin
            # Compute log-spaced frequencies matching CQT/VQT bin layout
            freqs = h_fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)
            freqs = freqs.astype(np.float32)

            config = DJTConfig(
                sample_rate=sr,
                half_life_sec=half_life_sec,
                kernel_multiplier=kernel_multiplier,
                hopping_in_msec=hop_ms,
                custom_freqs=freqs,
                vqt_gamma=float(gamma),
                vqt_bins_per_semitone=bins_per_semitone,
                refill_factor=float(refill_factor),
                causal=bool(causal),
                causal_offset_samples=int(causal_offset_samples),
                causal_offset_sec=float(causal_offset_sec),
            )
            djt = DJTFwd(config)
            self.djt_list.append(djt)

            # Compute per-frequency L2 norm of (sin_kernel, cos_kernel) for normalization.
            # Kernel weights shape: (num_freq, 1, kernel_size)
            sin_w = djt.sin_conv.weight.data  # (num_freq, 1, K)
            cos_w = djt.cos_conv.weight.data  # (num_freq, 1, K)
            # Combined L2 norm per frequency bin
            norm = (sin_w.pow(2) + cos_w.pow(2)).sum(dim=-1).sqrt()  # (num_freq, 1)
            norm = norm.squeeze(-1).clamp(min=1e-12)  # (num_freq,)
            self.norm_factors.append(norm)

    def forward(self, audio_waveforms: torch.Tensor):
        """
        Args:
            audio_waveforms: (num_channels, num_samples) or (num_samples,)

        Returns:
            Harmonic DJT, shape (num_channels, num_harmonics, num_freqs, num_timesteps, 2)
            Same format as HarmonicCQT with output_format="Complex".
        """
        results = []
        for djt, norm in zip(self.djt_list, self.norm_factors):
            # DJTFwd expects [C, T], returns complex [C, num_freq, T_out]
            if audio_waveforms.dim() == 1:
                x = audio_waveforms.unsqueeze(0)
            else:
                x = audio_waveforms
            out_complex = djt(x)  # [C, num_freq, T_out]
            # Normalize per frequency bin: divide by kernel L2 norm
            norm_dev = norm.to(out_complex.device).unsqueeze(0).unsqueeze(-1)  # (1, num_freq, 1)
            out_complex = out_complex / norm_dev
            # Convert to (C, n_bins, T_out, 2) to match CQT "Complex" format
            out_ri = torch.stack([out_complex.real, out_complex.imag], dim=-1)
            results.append(out_ri)

        # Stack harmonics: (C, num_harmonics, n_bins, T_out, 2)
        return torch.stack(results, dim=1)
