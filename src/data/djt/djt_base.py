import torch
import torch.nn as nn
import math
import numpy as np
from abc import abstractmethod


class DJTBase(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.make_kernel_base()
        self.make_kernel()

    def make_kernel_base(self):
        time = np.linspace(
            (self.config.kernel_size - 1) / self.config.sample_rate,
            0,
            self.config.kernel_size,
        )
        time = np.expand_dims(time, axis=0)  # [1, K]

        # custom_freqs가 있으면 직접 사용 (geomspace 등 arbitrary 주파수 배열 지원)
        if hasattr(self.config, 'custom_freqs') and self.config.custom_freqs is not None:
            frequency = torch.Tensor(np.array(self.config.custom_freqs, dtype=np.float32))
        else:
            frequency = torch.Tensor(
                sum([list(range(start, stop + 1, step))
                     for start, stop, step in self.config.frequency_range], [])
            )
        self.freqtbl = frequency
        frequency = np.expand_dims(frequency.numpy(), axis=1)  # [num_freq, 1]

        omega = 2 * math.pi * frequency        # [num_freq, 1]
        omega2 = np.square(omega)
        omega_clipped = np.clip(omega, a_min=0.1, a_max=float("inf"))
        omega_time = omega * time

        # ── beta 계산: VQT 모드 vs uniform 모드 ──
        vqt_mode = (hasattr(self.config, 'vqt_gamma')
                     and self.config.vqt_gamma > 0)

        if vqt_mode:
            # VQT 모드: 주파수별 감쇠율 beta[f] = pi * freq[f] / Q(f)
            zeta = 2 ** (1.0 / (12 * self.config.vqt_bins_per_semitone)) - 1
            Q_max = 1.0 / zeta
            freq_flat = frequency.flatten()  # [num_freq]
            Q_per_freq = Q_max * freq_flat / (freq_flat + self.config.vqt_gamma / zeta)
            beta_np = np.pi * freq_flat / Q_per_freq  # [num_freq]
            beta_np = np.expand_dims(beta_np, axis=1).astype(np.float64)  # [num_freq, 1]
            beta = beta_np
        else:
            # 기존 uniform 모드
            beta = np.float64(math.log(2) / self.config.half_life_sec)  # 스칼라

        beta2 = beta ** 2
        beta2_omega2 = beta2 - omega2  # [num_freq, 1]

        alpha = np.sqrt(np.abs(beta2_omega2))
        alpha_time = alpha * time  # [num_freq, K]

        envelope = np.exp(-beta * time)  # uniform: [1, K], VQT: [num_freq, K]

        if vqt_mode:
            # VQT: 주파수별로 마지막 샘플 0.5 가중
            envelope[:, -1] = envelope[:, -1] * 0.5

            # VQT 모드: per-freq mask로 overdamped/underdamped 벡터화
            # beta2_omega2 shape: [num_freq, 1]
            b2o2_flat = beta2_omega2[:, 0]  # [num_freq]
            overdamped = b2o2_flat > 0
            critical = b2o2_flat == 0
            underdamped = b2o2_flat < 0

            skernel = np.zeros_like(alpha_time)
            ckernel = np.zeros_like(alpha_time)

            if np.any(overdamped):
                skernel[overdamped] = np.sinh(alpha_time[overdamped])
                ckernel[overdamped] = np.cosh(alpha_time[overdamped])
            if np.any(critical):
                skernel[critical] = 0.0
                ckernel[critical] = 1.0
            if np.any(underdamped):
                skernel[underdamped] = np.sin(alpha_time[underdamped])
                ckernel[underdamped] = np.cos(alpha_time[underdamped])

            idx_start_osc = None
            for i in range(beta2_omega2.shape[0]):
                if beta2_omega2[i, 0] < 0:
                    idx_start_osc = i
                    break
        else:
            # 기존 uniform 모드 (원래 코드 그대로)
            envelope[0][-1] = envelope[0][-1] * 0.5

            idx_start_osc = None
            idx_critical = None
            idx_end_exp = None

            for i in range(beta2_omega2.shape[0]):
                if beta2_omega2[i, 0] < 0:
                    idx_start_osc = i
                    break

            if idx_start_osc is not None and idx_start_osc > 0:
                if beta2_omega2[idx_start_osc - 1, 0] == 0:
                    idx_critical = idx_start_osc - 1
                    if idx_critical > 0:
                        idx_end_exp = idx_critical
                else:
                    idx_end_exp = idx_start_osc

            skernel = np.zeros_like(alpha_time)
            ckernel = np.zeros_like(alpha_time)

            if idx_end_exp is not None:
                _alpha_time = alpha_time[:idx_end_exp]
                skernel[:idx_end_exp] = np.sinh(_alpha_time)
                ckernel[:idx_end_exp] = np.cosh(_alpha_time)

            if idx_critical is not None:
                skernel[idx_critical] = 0.0
                ckernel[idx_critical] = 1.0

            if idx_start_osc is not None:
                _alpha_time = alpha_time[idx_start_osc:]
                skernel[idx_start_osc:] = np.sin(_alpha_time)
                ckernel[idx_start_osc:] = np.cos(_alpha_time)

        self.alpha = alpha
        self.idx_start_osc = idx_start_osc

        self.skernel = torch.Tensor(skernel)
        self.ckernel = torch.Tensor(ckernel)
        self.envelope = envelope

    @abstractmethod
    def make_kernel(self):
        pass
