from __future__ import annotations
import math
import numpy as np

from .decay_mode import DecayMode


class DJTConfig(dict):
    def __init__(
        self,
        decay_mode=DecayMode.UNIFORM,
        sample_rate: int = 16000,
        half_life_sec: float = 0.01,
        kernel_multiplier: int = 8,
        num_freq: int = 8001,
        hopping_in_msec: int = 2,
        f_stride=1,
        num_overlap=8,
        conv_dim=1,
        pre_expand=False,
        fixed_wav_len=None,
        use_float16=False,
        custom_freqs=None,
        vqt_gamma: float = 0.0,
        vqt_bins_per_semitone: int = 3,
        refill_factor: float = 0.0,
        causal: bool = False,
        causal_offset_samples: int = 0,
        causal_offset_sec: float = 0.0,
        **kwargs,
    ):
        # Refill factor (PESTO eq. 20) — m ∈ [0, 0.5]
        # 0 = no refill, 0.5 = max refill (lag → h/2)
        if not (0.0 <= refill_factor <= 0.5):
            raise ValueError(f"refill_factor must be in [0, 0.5], got {refill_factor}")
        if causal and refill_factor > 0:
            raise ValueError("causal mode does not support refill (set refill_factor=0)")
        # custom_freqs가 주어지면 frequency_range 무시
        if custom_freqs is not None:
            frequency_range = [(0, 0, 1)]  # placeholder (사용 안 됨)
            num_freq = len(custom_freqs)
        elif num_freq == 8001:
            frequency_range = [(0, 8000, 1)]
        elif num_freq == 4001:
            frequency_range = [(0, 8000, 2)]
        elif num_freq == 2001:
            frequency_range = [(0, 500, 1), (502, 1000, 2), (1004, 4000, 4), (4008, 8000, 8)]
        else:
            raise ValueError(f"Unsupported num_freq: {num_freq}. Use one of 8001, 4001, 2001 or provide custom_freqs")

        num_sample_per_ms = self._get_num_sample_per_ms(sample_rate)
        # VQT 모드: 최저 주파수의 effective half_life로 kernel_size 산출
        if vqt_gamma > 0 and custom_freqs is not None:
            hl_for_kernel = self._get_vqt_max_half_life(
                custom_freqs[0], vqt_gamma, vqt_bins_per_semitone)
        else:
            hl_for_kernel = half_life_sec
        kernel_size = self._get_kernel_size(sample_rate, hl_for_kernel, kernel_multiplier)
        stride = self._get_stride(num_sample_per_ms, hopping_in_msec)

        super().__init__(**kwargs)

        self.decay_mode = decay_mode
        self.sample_rate = sample_rate
        self.half_life_sec = half_life_sec
        self.kernel_multiplier = kernel_multiplier
        self.num_freq = num_freq
        self.hopping = hopping_in_msec
        self.f_stride = f_stride
        self.num_overlap = num_overlap
        self.conv_dim = conv_dim
        self.pre_expand = pre_expand
        self.fixed_wav_len = fixed_wav_len
        self.use_float16 = use_float16
        self.frequency_range = frequency_range
        self.num_sample_per_ms = num_sample_per_ms
        self.kernel_size = kernel_size
        self.stride = stride
        self.custom_freqs = custom_freqs
        self.vqt_gamma = vqt_gamma
        self.vqt_bins_per_semitone = vqt_bins_per_semitone
        self.refill_factor = refill_factor
        # r = floor(m * (K - S))
        self.refill_size = int(refill_factor * (kernel_size - stride))
        self.causal = causal
        # First causal frame's chunk-end audio time.
        # Two ways to specify (causal_offset_sec takes precedence if > 0):
        #   - causal_offset_sec: time in seconds → auto-scaled to samples per sr
        #     (e.g. 0.037 → 1776 at 48kHz, 592 at 16kHz; consistent across sr)
        #   - causal_offset_samples: raw sample count at this sr
        # For PTDB GT-aligned: causal_offset_sec=0.037 (37ms = end of GT[0] window)
        if causal_offset_sec > 0:
            self.causal_offset_samples = int(causal_offset_sec * sample_rate)
        else:
            self.causal_offset_samples = causal_offset_samples
        self.causal_offset_sec = causal_offset_sec

        if self.fixed_wav_len:
            fixed_sample_len = self.sample_rate * self.fixed_wav_len
            self.fixed_sample_len = fixed_sample_len
            spec_len = math.floor((fixed_sample_len - self.kernel_size) / self.stride + 1)
            self.spec_shape = (self.num_freq, spec_len)
            self.inv_wav_len = spec_len * self.stride
            self.wav_pad_size = fixed_sample_len - self.inv_wav_len

    def _get_kernel_size(self, sample_rate, half_life_sec, kernel_multiplier):
        n_sample = sample_rate * half_life_sec * kernel_multiplier
        n_pow = math.ceil(math.log2(n_sample))
        kernel_size = int(math.pow(2, n_pow))
        return kernel_size

    def _get_num_sample_per_ms(self, sample_rate):
        if (sample_rate // 1000) * 1000 != sample_rate:
            raise ValueError("sample_rate per ms is not integer, Caution is required!")
        return sample_rate // 1000

    def _get_vqt_max_half_life(self, fmin, gamma, bins_per_semitone):
        """VQT 모드에서 최저 주파수의 effective half_life 계산 (kernel_size용)."""
        zeta = 2 ** (1.0 / (12 * bins_per_semitone)) - 1
        Q_max = 1.0 / zeta
        Q_fmin = Q_max * fmin / (fmin + gamma / zeta)
        hl_max = Q_fmin * math.log(2) / (math.pi * fmin)
        return hl_max

    def _get_stride(self, num_sample_per_ms, hopping):
        return num_sample_per_ms * hopping
