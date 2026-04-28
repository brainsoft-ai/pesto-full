import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .djt_base import DJTBase


class DJTFwd(DJTBase, dict):

    def __init__(self, config):
        super().__init__(config)

    def make_kernel(self):
        device = "cpu"

        skernel_env = (self.skernel * self.envelope / self.config.sample_rate)
        ckernel_env = (self.ckernel * self.envelope / self.config.sample_rate)

        self.skernel = np.expand_dims(np.transpose(skernel_env), axis=1).astype(np.float32)
        self.ckernel = np.expand_dims(np.transpose(ckernel_env), axis=1).astype(np.float32)

        if self.config.use_float16:
            self.skernel = self.skernel.astype(np.float16)
            self.ckernel = self.ckernel.astype(np.float16)

        out_channels = self.config.num_freq

        self.sin_conv = nn.Conv1d(
            in_channels=1, out_channels=out_channels,
            kernel_size=self.config.kernel_size,
            stride=self.config.stride, bias=False,
        )
        self.cos_conv = nn.Conv1d(
            in_channels=1, out_channels=out_channels,
            kernel_size=self.config.kernel_size,
            stride=self.config.stride, bias=False,
        )

        temp_kernel = self.skernel.transpose(2, 1, 0)
        self.sin_conv.weight.data = torch.tensor(temp_kernel, device=device)
        temp_kernel = self.ckernel.transpose(2, 1, 0)
        self.cos_conv.weight.data = torch.tensor(temp_kernel, device=device)

    def __call__(self, wavform):
        """Centered convolution (PESTO/VQT-style alignment) with optional refill (eq. 20).

        Without refill (refill_factor=0), each frame at audio time i*S is computed
        from samples audio[i*S - K/2..i*S + K/2 - 1] using the full kernel.

        With refill m ∈ (0, 0.5], the last r = ⌊m(K-S)⌋ samples of the chunk are
        replaced with copies of audio[i*S + K/2 - 2r + 1..i*S + K/2 - r] — i.e. the
        most recent r samples of the past portion. This reduces streaming lag from
        K/2 (no refill) to ~h/2 (m=0.5).

        Args:
            wavform: [C, T]

        Returns:
            complex tensor [C, num_freq, T_frames]
        """
        K = self.config.kernel_size
        S = self.config.stride
        r = int(getattr(self.config, "refill_size", 0))
        causal = bool(getattr(self.config, "causal", False))

        wavform = wavform.unsqueeze(1).to(wavform.device)  # [C, 1, T]

        if causal:
            # Strict-causal with optional offset for first-frame audio time.
            # pre_pad = K - 1 - causal_offset_samples
            # → first frame's chunk ends at audio[causal_offset_samples]
            # → output[i] last sample = audio[i*S + causal_offset_samples]
            #   (frame at audio time = i*hop + causal_offset_samples/sr)
            # offset=0 default: first frame ends at audio[0] (chunk = [zeros..., audio[0]])
            # offset=592 (PTDB GT-aligned at 16k): first frame ends at audio[592] = 37ms
            offset = int(getattr(self.config, "causal_offset_samples", 0))
            assert 0 <= offset < K, f"causal_offset_samples must be in [0, K); got {offset} (K={K})"
            wf = F.pad(wavform, (K - 1 - offset, 0), "constant", 0.0)
            cspec = self.cos_conv(wf).detach()
            sspec = self.sin_conv(wf).detach()
            return torch.complex(sspec, cspec)

        if r == 0:
            # Standard centered conv (matches PESTO VQT alignment).
            # padding = K // 2 on each side.
            pad = K // 2
            wf = F.pad(wavform, (pad, pad), "constant", 0.0)
            cspec = self.cos_conv(wf).detach()
            sspec = self.sin_conv(wf).detach()
            return torch.complex(sspec, cspec)

        # Refill path: split kernel into past[0..K-r-1] + refill[K-r..K-1] and run
        # two convs with paddings chosen so that the per-frame chunk equals
        # [audio[i*S - K/2 + 1 .. i*S + K/2 - r],
        #  audio[i*S + K/2 - 2r + 1 .. i*S + K/2 - r]]  (length K-r + r = K)
        cos_w = self.cos_conv.weight  # [num_freq, 1, K]
        sin_w = self.sin_conv.weight  # [num_freq, 1, K]

        cos_w_past = cos_w[:, :, :K - r].contiguous()
        sin_w_past = sin_w[:, :, :K - r].contiguous()
        cos_w_refill = cos_w[:, :, K - r:].contiguous()
        sin_w_refill = sin_w[:, :, K - r:].contiguous()

        # Past conv: pre_pad = K/2 - 1, post_pad = K/2 - r + 1, total = K - r
        pre_past = K // 2 - 1
        post_past = K // 2 - r + 1
        wf_past = F.pad(wavform, (pre_past, post_past), "constant", 0.0)
        cspec_past = F.conv1d(wf_past, cos_w_past, stride=S).detach()
        sspec_past = F.conv1d(wf_past, sin_w_past, stride=S).detach()

        # Refill conv: pre_pad = 2r - K/2 - 1, post_pad = K/2 - r + 1, total = r
        pre_refill = 2 * r - K // 2 - 1
        post_refill = K // 2 - r + 1
        wf_refill = F.pad(wavform, (pre_refill, post_refill), "constant", 0.0)
        cspec_refill = F.conv1d(wf_refill, cos_w_refill, stride=S).detach()
        sspec_refill = F.conv1d(wf_refill, sin_w_refill, stride=S).detach()

        T = min(cspec_past.shape[-1], cspec_refill.shape[-1])
        cspec = cspec_past[..., :T] + cspec_refill[..., :T]
        sspec = sspec_past[..., :T] + sspec_refill[..., :T]
        return torch.complex(sspec, cspec)
