"""HarmonicRK2S: PESTO frontend using RK2S decay amplitude CUDA extension.

Output: amplitude spectrogram packed as fake complex (amplitude, 0) for pipeline compatibility.
"""
import sys
import numpy as np
import torch
import torch.nn as nn

# Add rk2s_decay_ext to path
sys.path.insert(0, '/home/work/djkim/runge-kutta-for-djt')
import rk2s_decay_ext


@torch.no_grad()
def _make_augmented_linear_gpu(samples_1n: torch.Tensor, S: int) -> torch.Tensor:
    """Linearly interpolate audio for super-sampling. [1,N] -> [1, N*S+2]"""
    device = samples_1n.device
    B, N = samples_1n.shape
    w = (torch.arange(S, device=device, dtype=torch.float32) / float(S)).view(1, 1, S)

    if N >= 2:
        x0 = samples_1n[:, :-1].contiguous()
        x1 = samples_1n[:, 1:].contiguous()
        seg = x0.unsqueeze(-1) * (1.0 - w) + x1.unsqueeze(-1) * w
        seg = seg.reshape(1, (N - 1) * S)
    else:
        seg = torch.empty((1, 0), device=device, dtype=torch.float32)

    last = samples_1n[:, -1].view(1, 1)
    tail = last.repeat(1, S)
    aug = torch.empty((1, N * S + 2), device=device, dtype=torch.float32)
    if N >= 2:
        aug[:, :(N - 1) * S] = seg
        aug[:, (N - 1) * S:N * S] = tail
    else:
        aug[:, :N * S] = last.repeat(1, N * S)
    aug[:, N * S] = last.squeeze(1)
    aug[:, N * S + 1] = last.squeeze(1)
    return aug


class HarmonicRK2S(nn.Module):
    def __init__(
            self,
            harmonics,
            sr: int = 16000,
            hop_length: int = 320,
            fmin: float = 32.7,
            fmax=None,
            bins_per_semitone: int = 1,
            n_bins: int = 84,
            center_bins: bool = True,
            gamma: int = 0,
            # RK2S-specific parameters
            rk2s_super_samples: int = 50,
            rk2s_damping_ratio: float = 0.001,
            rk2s_energy_len: int = 8192,
            rk2s_vqt_gamma: float = 0.0,
            rk2s_spectrogram_type: int = 0,
            causal_offset_sec: float = 0.0,
    ):
        super().__init__()
        self.causal_offset_samples = int(causal_offset_sec * sr) if causal_offset_sec > 0 else 0

        if center_bins:
            fmin = fmin / 2 ** ((bins_per_semitone - 1) / (24 * bins_per_semitone))

        bins_per_octave = 12 * bins_per_semitone
        self.sr = sr
        self.hop_length = hop_length
        self.hop_sec = hop_length / sr
        self.n_bins = n_bins
        self.harmonics = list(harmonics)
        self.S = rk2s_super_samples
        self.damping_ratio = rk2s_damping_ratio
        self.vqt_gamma = rk2s_vqt_gamma
        self.spectrogram_type = rk2s_spectrogram_type
        self.energy_len = rk2s_energy_len
        self.dt = 1.0 / (sr * self.S)

        alpha = 2.0 ** (1.0 / bins_per_octave) - 1.0
        Q = 1.0 / alpha

        # Compute log-spaced frequencies and per-frequency damping for each harmonic
        self.harmonic_freqs = []
        self.harmonic_damping = []
        for h in self.harmonics:
            h_fmin = h * fmin
            freqs = h_fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)
            self.harmonic_freqs.append(freqs.astype(np.float32))

            if rk2s_vqt_gamma > 0:
                # Per-frequency damping ratio matching VQT Q factor:
                # Q_eff(f) = Q * f / (f + gamma/alpha)
                # zeta(f) = 1 / (2 * Q_eff(f))
                Q_eff = Q * freqs / (freqs + rk2s_vqt_gamma / alpha)
                zeta = 1.0 / (2.0 * Q_eff)
                self.harmonic_damping.append(zeta.astype(np.float32))
            else:
                self.harmonic_damping.append(
                    np.full(n_bins, rk2s_damping_ratio, dtype=np.float32)
                )

    @torch.no_grad()
    def forward(self, audio_waveforms: torch.Tensor):
        """
        Args:
            audio_waveforms: (num_samples,) mono audio

        Returns:
            shape: (1, num_harmonics, num_freqs, num_timesteps, 2)
            Last dim is (amplitude, 0) — fake complex for pipeline compatibility.
        """
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if audio_waveforms.dim() == 1:
            audio = audio_waveforms.unsqueeze(0)
        else:
            audio = audio_waveforms

        # Causal offset: trim first M samples so spec[i] reflects state at original time
        # i*hop + causal_offset_sec (aligns with end of GT[i] window in PTDB convention).
        if self.causal_offset_samples > 0:
            audio = audio[:, self.causal_offset_samples:]

        audio_gpu = audio.to(device=device, dtype=torch.float32)
        aug = _make_augmented_linear_gpu(audio_gpu, self.S)

        results = []
        for freqs_np, damp_np in zip(self.harmonic_freqs, self.harmonic_damping):
            freqs_t = torch.from_numpy(freqs_np).to(device)
            damp_ratios = torch.from_numpy(damp_np).to(device)
            Fcount = freqs_t.numel()
            pi = torch.tensor(np.pi, device=device, dtype=torch.float32)

            spring = freqs_t ** 2 * 4.0 * pi ** 2
            damp = freqs_t * damp_ratios * 4.0 * pi

            # State
            pos = torch.zeros((1, Fcount), device=device, dtype=torch.float32)
            vel = torch.zeros((1, Fcount), device=device, dtype=torch.float32)
            ebuf = torch.zeros((1, Fcount, self.energy_len), device=device, dtype=torch.float32)
            eidx = torch.zeros((1, Fcount), device=device, dtype=torch.int32)
            efill = torch.zeros((1, Fcount), device=device, dtype=torch.int32)

            out = rk2s_decay_ext.forward_one(
                aug.contiguous(),
                pos.contiguous(),
                vel.contiguous(),
                damp.contiguous(),
                spring.contiguous(),
                freqs_t.contiguous(),
                ebuf.contiguous(),
                eidx.contiguous(),
                efill.contiguous(),
                int(self.sr),
                int(self.S),
                float(self.damping_ratio),
                float(self.dt),
                int(self.spectrogram_type),  # spectrogramType: 0=steady-state, 2=raw amplitude
                int(self.energy_len),
                float(self.hop_sec),
            )
            # out: [1, F, T_frames]
            spec = out[0]  # [F, T_frames]

            # Pack as fake complex: (F, T, 2) with imag=0
            spec_ri = torch.stack([spec, torch.zeros_like(spec)], dim=-1)
            results.append(spec_ri.unsqueeze(0))  # [1, F, T, 2]

        stacked = torch.stack([r.squeeze(0) for r in results], dim=0).unsqueeze(0)
        return stacked.cpu()
