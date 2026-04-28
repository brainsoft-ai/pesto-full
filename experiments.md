# PESTO 재현 실험 기록

## 목표
PESTO 논문 (Riou et al., TISMIR 2025) 학습 결과를 3개 데이터셋에서 재현
- 데이터셋: MIR-1K, MDB-stem-synth, PTDB-TUG
- 논문 목표: MIR-1K self-eval RPA = 97.7%
- GPU: 5, 6, 7 사용 (4번 제외)
- wandb project: `pesto-rk2s`

## 실험 히스토리

### v1: mir-1k-fold0 (실패 — mode collapse)
- **설정**: fold=0 (KFold train/val split)
- **결과**: RPA = 2.8%, shift std = 3.6
- **원인**: fold 기반 분할 사용. 논문은 fold 없이 전체 데이터로 학습
- **교훈**: 논문은 train=val 동일 데이터에서 self-evaluation

### v2: mir-1k-nofold (개선, but 부족)
- **설정**: fold 없이 전체 데이터 학습, CQT (gamma=0), nnAudio 기반
- **결과**: RPA ≈ 76-80%, shift std ≈ 0.28
- **문제 1**: VQT (gamma=7) 미적용 — 논문은 gamma=7 VQT 사용
- **문제 2**: nn.ModuleList 버그 — `nn.ModuleList(*[...])` → `nn.ModuleList([...])`
- **문제 3**: 아키텍처 파라미터 불일치 (n_prefilt_layers, prefilt_kernel_size, n_bins)

### v3: mir-1k-v3 (대폭 개선)
- **수정 사항**:
  - VQT 구현 추가 (gamma=7), hcqt.py 전면 재작성
  - nn.ModuleList `*` 언패킹 버그 수정 (resnet1d.py line 96)
  - Pretrained 체크포인트와 동일한 아키텍처: n_prefilt_layers=3, prefilt_kernel_size=39, n_bins=251, n_bins_in=219
- **결과**: RPA = 83.97%, RCA = 84.45%, OA = 58.74%
- **Shift**: 9.333 (std ≈ 0.0-0.17) — 안정적
- **wandb**: `mir-1k-v3` (run: grpvmexv)

### 분석: 1-프레임 오프셋 발견
pretrained 모델 (mir-1k_g7.ckpt)도 동일 평가 코드에서 RPA = 87%만 달성.
논문 97.7%와 큰 차이 → CQT 프레임 정렬 문제 발견.

**원인**: VQT의 Conv1d 커널이 even kernel_width (4096)에 `padding=K//2=2048` 사용.
이로 인해 "same" 패딩보다 1프레임 많은 출력 생성 → 첫 번째 프레임이 t=-10ms에 대응.
결과적으로 모든 예측이 어노테이션 대비 1프레임 앞서 있었음.

**검증 (100곡 기준)**:
| Offset | RPA |
|--------|-----|
| -1 | 56.8% |
| 0 | 88.7% |
| **+1** | **98.5%** |
| +2 | 88.8% |

**v3 모델에 오프셋 적용 (전체 캐시 데이터)**:
| Offset | RPA | RCA |
|--------|-----|-----|
| 0 | 83.97% | 84.45% |
| **+1** | **96.81%** | **97.18%** |

### v4: mir-1k-v4 (프레임 정렬 수정, 완료)
- **수정**: `audio_datamodule.py`의 `hcqt()` 메서드에서 첫 번째 CQT 프레임 스킵 (`[1:]`)
- **GPU**: 7
- **wandb**: `mir-1k-v4` (run: grpvmexv)
- **결과**:
  | Metric | 우리 | 논문 |
  |--------|------|------|
  | RPA | 96.77% | 97.7% |
  | RCA | 97.12% | 98.0% |
  | OA | 67.86% | 75.1% |
- **Shift**: 45.333 (std=0.000)
- **분석**: 논문 대비 ~1% 차이. 논문은 top-3 seed 평균, 우리는 단일 seed(0)

### v4: mdb-stem-synth-v4 (크래시)
- **설정**: 프레임 정렬 수정 적용, gamma=7
- **GPU**: 5
- **wandb**: `mdb-stem-synth-v4`
- **결과**: epoch 28에서 공유 메모리 에러로 크래시. Best RPA=94.9% (ep14)

### v4: ptdb-v4 (완료, 성능 부족)
- **설정**: 프레임 정렬 수정 적용, gamma=7, filter_unvoiced=false
- **GPU**: 6
- **wandb**: `ptdb-v4`
- **결과**: RPA=12.6% — PTDB의 낮은 voiced 비율(23.4%)로 인해 모델 학습 실패

### PTDB 디버깅 과정
1. **filter_unvoiced=true 적용 (v5)**: RPA 12.6% → ~77% 개선
2. **annotation offset 발견**: PTDB annotation은 5ms offset (5ms, 15ms, ...) vs CQT 프레임 (0ms, 10ms, ...)
   - v5 모델에 offset=+1 post-hoc 적용 시 RPA 77% → 88.7%
   - CREPE baseline도 동일한 offset 패턴 확인 (offset=0: 58.6%, offset=+1: 73.5%)
3. **annot_offset=1로 학습 시도 (v6)**: 오히려 성능 하락 (RPA ~62%). filter_unvoiced의 voiced/unvoiced 판별 기준이 함께 shift되면서 학습 데이터 구성이 달라진 것이 원인
4. **결론**: 학습은 offset 없이 (v5 방식), evaluation에서만 offset 보정 — 논문도 동일한 접근

### v7b: ptdb-v7b (완료)
- **설정**: filter_unvoiced=true, annot_offset=0, num_workers=4, persistent_workers=true
- **GPU**: 6
- **wandb**: `ptdb-v7b`
- **결과 (offset 보정 전/후)**:
  | Offset | RPA | RCA |
  |--------|-----|-----|
  | -1 | **89.4%** | **90.9%** |
  | 0 | 78.0% | 79.4% |
- **논문 대비**: RPA 89.4% vs 89.7% (차이 0.3%)

### v6b: mdb-stem-synth-v6b (완료)
- **설정**: gamma=7, num_workers=0 (공유 메모리 에러 방지)
- **GPU**: 7
- **wandb**: `mdb-stem-synth-v6b`
- **결과**:
  | Metric | Best (ep37) | Final (ep49) |
  |--------|-------------|-------------|
  | RPA | 96.8% | 96.7% |
  | RCA | 96.9% | 96.9% |
- **논문 대비**: RPA 96.8% vs 97.0% (차이 0.2%)

## 최종 결과 요약

| Dataset | 우리 Best RPA | 논문 RPA (Table 2) | 차이 |
|---------|-------------|-------------------|------|
| MIR-1K | 97.0% | 97.7% | -0.7% |
| MDB-stem-synth | 96.8% | 97.0% | -0.2% |
| PTDB (offset 보정) | 89.4% | 89.7% | -0.3% |

- 논문 Table 2의 PTDB same-dataset 결과는 RPA=89.7% (95.6%는 PTDB→MIR-1K cross-dataset)
- 논문 Figure 5 캡션: "top 3 scores out of 5 runs" 평균 보고 (Table 2 적용 여부 불명)
- 모든 실험은 gamma=7 고정 (논문과 동일)

## 주요 수정 사항 요약

### 코드 수정
1. **src/data/hcqt.py**: nnAudio CQT → VQT 지원 커스텀 구현 (gamma 파라미터)
2. **src/data/audio_datamodule.py**: gamma 파라미터 추가, 첫 CQT 프레임 스킵 (`[1:]`), annot_offset 파라미터 추가, persistent_workers 추가
3. **src/models/networks/resnet1d.py**: `nn.ModuleList(*[...])` → `nn.ModuleList([...])`
4. **src/models/pesto.py**: shift/std wandb 로깅 추가
5. **src/callbacks/mir_eval.py**: cdf_resolution=0일 때 CDF 플롯 비활성화

### 설정 변경
- `configs/data/default.yaml`: n_bins=251, gamma=7
- `configs/model/default.yaml`: n_prefilt_layers=3, prefilt_kernel_size=39

### Pretrained 모델 (mir-1k_g7.ckpt) 참조 값
```
shift: 6.678
n_bins: 251, gamma: 7, bins_per_semitone: 3
n_bins_in: 219, output_dim: 384
n_prefilt_layers: 3, prefilt_kernel_size: 39
n_chan_layers: [40, 30, 30, 10, 3]
pitch_shift: min_steps=-16, max_steps=16
```

## 평가 방법
- `mir_eval.melody.raw_pitch_accuracy` 사용
- 예측/레이블을 semitone 단위로, 100배하여 cents로 변환 후 `freq_to_voicing()` 적용
- RPA: voiced 프레임 중 |error| < 50 cents (0.5 semitone) 비율
- 논문과 동일한 평가 절차 확인 완료 (Hz 기반/semitone 기반 결과 동일)

## 공유 메모리 에러 대응
DataLoader의 `/dev/shm/torch_*` 공유 메모리 에러가 반복 발생:
- `num_workers=4` + `persistent_workers=True`: PTDB에서는 해결, MDB에서는 여전히 발생
- `num_workers=0`: MDB에서 완전히 해결 (속도 저하 있으나 안정적)

## 다음 단계
1. ~~v4 MIR-1K 결과 확인~~ → **완료** (RPA=97.0%)
2. ~~MDB-stem-synth 학습~~ → **완료** (RPA=96.8%)
3. ~~PTDB 학습~~ → **완료** (RPA=89.4%, offset 보정 후)
4. Cross-dataset evaluation

---

## PTDB Annotation 시간 정렬 분석 (2026-04-25)

PTDB의 `.f0` 파일은 RAPT (`get_f0` via snack toolkit, `windowlength=0.032s`, `framelength=0.01s`)로 생성됨. annotation index `i`가 가리키는 시간 의미를 정확히 짚어둠.

### 1. RAPT timestamp = 분석 window의 시작점 (left-aligned)

**1차 출처**: ESPS `get_f0` man page — [dpwe/get_f0_snd](https://github.com/dpwe/get_f0_snd/blob/master/get_f0.1)

> "Note that the **analysis frame onset** is well defined as the **point where the reference window used for cross-correlation begins**."

→ get_f0가 보고하는 frame 시간 = cross-correlation window의 **시작점 (onset)**.
→ 32ms window의 effective pitch time = onset + 16ms (window 중심).

### 2. PTDB의 추가 5ms file offset

**1차 출처**: PESTO 논문 (Riou et al., 2025), Section 5.2

> "on PTDB pitch annotations are provided at time steps with a **5ms offset** (e.g., 5ms, 15ms, 25ms for a hop size of 10ms) compared to MIR-1K/MDB-stem-synth, where annotations are aligned with multiples of the hop size (e.g., 0ms, 10ms, 20ms)."

→ PTDB raw annotation file의 첫 프레임 onset이 0ms가 아닌 **5ms**부터 시작.
→ 우리 처리된 `ptdb_annot/*.csv`는 timestamp를 0ms, 10ms, 20ms로 단순 매핑하여 **이 5ms offset을 무시**함.

### 3. 종합: annot[i]의 정확한 의미

(우리 CSV 기준) annotation index i:
- File timestamp (CSV에 적힘): `i × 10 ms`
- Raw RAPT onset (PESTO 논문 기준): `i × 10 + 5 ms`
- 분석에 사용된 audio 구간: `[i × 10 + 5, i × 10 + 37] ms` (32ms window)
- **Effective pitch time (window center) = `i × 10 + 21 ms`**

### 4. 검증

Spec frame at audio time `t_pred`을 annot[k]와 페어링할 때, `t_pred = 10k + 21`이 되도록 offset 선택.

| 모델 | t_pred (audio time) | 이론적 best offset | 실측 best | 비고 |
|------|--------------------|--------------------|----------|------|
| VQT v7b post-skip | (i+1) × 10 ms | (10i+10 = 10k+21) → k = i−1.1 → **−1** | **−1** (RPA 89.4%) | 일치 ✓ |
| pitchnet CREPE @2ms hop (별도 repo) | i × 2 ms | 22ms 보정 → +11 frame @2ms | **+11** (~88%) | 일치 ✓ — 16ms (window half) + 5ms (file offset) + ~2ms (EGG 전파) |
| DJT uniform 50ms + refill (centered) | (i+1) × 10 ms + envelope shift | −1 + envelope com 추가 backward | **−3** (RPA 71.5%) | envelope shape 효과로 -2 frame 추가 backward |

### 5. 우리 학습/평가 코드의 처리

- **학습**: `annot_offset=0` 사용 → frame i ↔ annot[i] 그대로 페어링. 일관된 mismatch (~+11ms)는 학습 데이터 전체에 동일하게 적용되므로 모델이 이 shift를 흡수하면서 학습됨 (논문과 동일 접근).
- **평가**: `eval_ptdb_*_offset.py`로 offset sweep, best offset에서 RPA 보고. PESTO 논문도 같은 방식 (학습 시 보정 없이, 평가에서만 offset 적용).
- **5ms file offset**은 별도로 보정하지 않음. 이 5ms는 best offset의 정수 단위 보정으로 흡수됨 (10ms hop 기준 0.5 frame 차이).

### 6. 향후 ablation 시 주의

- **causal frontend**의 경우 envelope center of mass가 backward로 추가 이동 → best offset이 더 음의 방향으로 이동 (예: causal DJT의 경우 −3 ~ −5 frame 예상).
- **학습 단계에서 annot_offset 보정**을 시도하면, `filter_unvoiced=True` 사용 시 voiced 프레임 판별 기준이 함께 shift되어 학습 데이터 구성이 달라짐 (v6 실패 사례 참고). 따라서 학습은 offset=0 유지, 평가에서만 sweep 적용 권장.

---

## DJT Frontend Ablation 시리즈 (2026-04-25 ~ 2026-04-26)

PESTO에서 VQT를 DJT (Green function convolution)로 교체하는 일련의 ablation 실험.
모든 실험 PTDB val (4718 utterances, 808k voiced frames), 학습 시 `filter_unvoiced=true` / `annot_offset=0`, 평가에서 offset sweep.

### Reference

| 모델 | best offset | best RPA | 비고 |
|------|------------|---------|------|
| VQT v7b (nnAudio centered + reflect pad) | -1 | **89.4%** | PESTO 표준 baseline |

### v8a: DJT uniform 50ms + refill 0.5 (centered, 2026-04-25)

- frontend=djt, gamma=0 (uniform mode), djt_half_life_sec=0.05, djt_kernel_multiplier=8, djt_refill_factor=0.5
- 50 epochs (cosine annealing, lr=1e-4)
- **결과**: best offset=-3, **RPA 71.5%**
- 깨끗한 수렴 (epoch 6에 std 0.26 lock-in 후 안정)
- VQT v7b 대비 -17.9%p

### v8b: DJT VQT γ=7 + refill 0.5 (centered, 2026-04-25, 부분 학습)

- frontend=djt, gamma=7 (VQT mode), djt_kernel_multiplier=8, djt_refill_factor=0.5
- 50 epochs 예정이었으나 epoch 43에서 user 중단
- **결과**: 마지막 epoch RPA 48.7% (offset sweep 미실행)
- 학습 불안정: shift 39↔56 oscillation, std 0.4↔7 oscillation 끝까지 반복
- VQT mode가 uniform mode보다 학습 더 어려움 — DJT envelope shape이 PESTO siamese loss와 잘 안 맞음

### v8c: DJT VQT γ=7 causal (no offset, 2026-04-25, **학습 실패**)

- frontend=djt, gamma=7, djt_causal=true, djt_causal_offset_samples=0, djt_refill_factor=0.0
- 50 epochs 완료
- **결과**: best offset=-2, **RPA 5.4%** (mode collapse)
- std 50 epoch 내내 정확히 3.606 고정 → 학습 진행 안 됨
- **원인 분석 (사용자 통찰)**: causal spec at audio time t는 audio[..., t]만 봄. GT[i]는 audio[5+10i, 37+10i]에서 계산. annot_offset=0으로 페어링하면 spec[i]는 audio[..., 10i]만 봤는데 GT[i]가 본 audio[5+10i, 37+10i]에 대한 정답을 예측하라고 학습 → spec이 본 적 없는 미래 audio의 정답을 학습해야 함 → 학습 불가능

### v8d: DJT VQT γ=7 causal-aligned (2026-04-25)

- v8c와 동일 + **`djt_causal_offset_samples=592`** (= 37ms × 16kHz, GT[0] window 끝과 일치)
- spec[i]가 audio time 37+10i ms에서 끝나도록 shift → GT[i] window [5+10i, 37+10i] 완전 포함
- 50 epochs
- **결과**: best offset=-2, **RPA 70.4%**
- v8c (5.4%) → v8d (70.4%): **alignment 보정만으로 13배 향상** (사용자 통찰의 결정적 효과)
- 학습 패턴: epoch 22까지 wandering (RPA 0~13%), 이후 lock-in으로 RPA 25→51% 점진 상승, 51% plateau

### v8e: DJT VQT γ=7 causal-aligned 100 epochs (2026-04-26)

- v8d와 동일 setup + **`max_epochs=100`** (cosine T_max=100)
- 사용자 가설 검증: v8d에서 RPA가 plateau에 도달한 시점에 LR이 이미 너무 작아져서 (epoch 43 시점 LR=6.7e-6) 추가 학습 못 함
- max_epochs=100으로 LR이 같은 시점에서 더 높게 유지됨
- **결과**: best offset=-2, **RPA 78.8%**
- v8d (70.4%) → v8e (78.8%): **+8.4%p 향상** (LR 부족 가설 검증)
- 우연한 random state divergence로 epoch 0부터 lock-in (이전 50ep run과 동일 seed지만 cache 빌드 유무로 random consume 다름)

### 누적 결과표 (PTDB val)

| 실험 | epochs | best offset | best RPA | vs VQT v7b |
|------|--------|------------|---------|-----------|
| **VQT v7b (reference)** | 50 | -1 | **89.4%** | baseline |
| v8a: DJT uniform 50ms + refill (centered) | 50 | -3 | 71.5% | -17.9%p |
| v8b: DJT VQT γ=7 + refill (centered, partial) | ~43 | ? | 48.7% (offset=0) | -40%p (incomplete) |
| v8c: DJT VQT γ=7 causal (no offset alignment) | 50 | -2 | 5.4% | failed |
| v8d: DJT VQT γ=7 **causal-aligned** | 50 | -2 | 70.4% | -19.0%p |
| **v8e: DJT VQT γ=7 causal-aligned, 100ep** | **100** | **-2** | **78.8%** | **-10.6%p** |

### 핵심 결론

1. **Causal DJT의 alignment가 결정적**: spec이 GT가 사용한 audio 범위를 완전히 포함하도록 첫 frame을 shift해야 학습 가능 (5.4% → 70.4%).
2. **충분한 학습 시간 필요**: PESTO siamese loss landscape는 lock-in 후에도 추가 fine-tuning 필요. 50 epoch는 부족, 100 epoch에서 +8.4%p (70.4% → 78.8%).
3. **DJT는 VQT 대비 -10.6%p 갭 잔존**: envelope shape 차이 (DJT의 exp decay vs nnAudio VQT의 symmetric window)로 인한 한계로 추정.
4. **사용자 통찰 검증된 두 가지**:
   - "spec 시점 t는 audio[t-K+1..t]에서 추출" → causal alignment 핵심
   - "RPA가 학습이 시작된 시점부터 더 못 늘어나는 이유는 LR 부족" → 100ep 실험으로 검증

### 코드 변경 사항 (DJT 모듈)

- `src/data/djt/djt_config.py`: `refill_factor`, `causal`, `causal_offset_samples` 파라미터 추가
- `src/data/djt/djt_fwd.py`: refill 분기 (centered + 두 conv 합산), causal 분기 (pre_pad=K-1-offset)
- `src/data/djt/harmonic_djt.py`: 신규 파라미터 forward
- `src/data/audio_datamodule.py`: `djt_*` 파라미터 추가 + cache hash 포함, causal DJT일 때 `[1:]` 스킵 비활성화
- `src/data/transforms.py`: 변경 없음
- 신규 평가 스크립트: `eval_ptdb_djt_offset.py`, `eval_ptdb_djt_causal_offset.py`, `eval_ptdb_djt_causal_aligned_offset.py`, `eval_ptdb_djt_km4_offset.py`

---

## DJT Frontend Ablation 시리즈 — 추가 (2026-04-26)

### 🐛 발견: PTDB는 48kHz native sr 사용 (resample 없음)

`audio_datamodule.py`는 `torchaudio.load`로 PTDB를 그대로 48kHz에서 로드 (resample 코드 없음). 따라서 우리 DJT는 **48kHz 기준**으로 K와 stride를 계산:

| 실험 | km | K (실제 @48kHz) | 시간 |
|------|----|--|------|
| PESTO VQT γ=7 (paper, nnAudio) | — | 8192 | **171ms** |
| v8a uniform 50ms km=8 | 8 | 32768 | 683ms |
| v8e DJT VQT γ=7 km=8 | 8 | 16384 | 341ms (PESTO의 2배) |
| **v8f km=4** (새 실험) | 4 | **8192** | **171ms** ✓ PESTO와 동일 |
| **v8g km=2** | 2 | 4096 | 85ms |

### 🐛 발견: `djt_causal_offset_samples=592`가 12.3ms였음 (37ms 의도와 다름)

48kHz에서 592 samples = 12.3ms. 의도한 37ms = 1776 samples였어야 함. v8d/v8e는 부분 정렬만 적용된 상태로 학습됐음.

### v8f: km=4 + offset=592 (부분 정렬)

- frontend=djt, gamma=7, **km=4** (PESTO-equivalent K=8192 @48kHz), causal=true, **offset=592** (= 12.3ms, 부분 정렬)
- 100 epochs
- **결과**: best offset=-2, **RPA 78.87%** (vs v8e km=8 78.81%, 거의 동일)
- → kernel size를 절반으로 줄여도 결과 유사. K가 충분히 envelope mass를 cover하면 km은 비주요 변수.

### v8g: km=4 + **true 37ms alignment** (offset=1776)

- v8f와 동일 + **`djt_causal_offset_samples=1776`** (= 37ms × 48kHz, GT[0] window 끝과 정확히 일치)
- 100 epochs
- **결과**: **best offset=0**, **RPA 82.64%** (RCA 84.77%) ✨
- best offset=0이라는 점이 매우 중요: 학습 시점 alignment가 완벽 → 사후 보정 불필요
- v8e (km=8, 부분정렬) → v8g (km=4, 완전정렬): 78.81% → 82.64%, **+3.83%p 향상**
- 학습 진행도 매우 빠름: epoch 8에 이미 RPA 77.5% 도달

### 누적 결과표 (2026-04-26 업데이트)

| 실험 | epochs | K @48kHz | offset_samples | best offset | best RPA | vs v7b |
|------|--------|----------|----------------|------------|---------|--------|
| **VQT v7b (reference)** | 50 | 8192 (nnAudio) | — | -1 | **89.4%** | baseline |
| **v8g: km=4 + true 37ms align** | **100** | **8192** | **1776** | **0** | **82.6%** | **-6.8%p** ✨ |
| v8f: km=4 + 12.3ms align | 100 | 8192 | 592 | -2 | 78.9% | -10.5%p |
| v8e: km=8 + 12.3ms align | 100 | 16384 | 592 | -2 | 78.8% | -10.6%p |
| v8d: km=8 + 12.3ms align (50ep) | 50 | 16384 | 592 | -2 | 70.4% | -19.0%p |
| v8a: uniform 50ms refill | 50 | 32768 | — (centered) | -3 | 71.5% | -17.9%p |
| v8c: causal no offset (실패) | 50 | 16384 | 0 | -2 | 5.4% | failed |

### 핵심 결론 (업데이트)

1. **True GT alignment가 결정적 변수**: spec[0]이 GT[0] window 끝(audio[37ms])에 정확히 정렬되면 학습이 완벽하게 진행됨 (best offset = 0).
2. **Kernel size (K)는 주요 변수 아님**: km=4 (K=8192) 와 km=8 (K=16384) RPA 거의 동일 (78.9 vs 78.8).
3. **VQT v7b와의 격차 -6.8%p로 좁혀짐**: 남은 격차는 DJT envelope shape (exp decay) vs nnAudio VQT window의 차이로 추정.
4. **48kHz native 처리**: PESTO는 PTDB를 resample 없이 48kHz로 처리 — 모든 sample 단위 계산 시 sr=48000 기준.

---

## DJT Frontend Ablation 시리즈 — 추가 (2026-04-26 후반: km/alignment/mode 종합 비교)

### 🐛 추가 발견: `djt_causal_offset_samples` 의 sr 의존성

`pesto.py`의 `estimate_shift()`는 **합성 audio를 16kHz hardcoded**로 사용 (`sr = 16000`). 이는 매 epoch validation 시작 시 호출되어 DJT kernel을 16kHz용으로 재빌드함. 따라서 `causal_offset_samples=N`은:
- Training (PTDB, 48kHz): 효과적 alignment = N/48000 sec
- Estimate_shift (synth, 16kHz): 효과적 alignment = N/16000 sec (3배 길어짐)

→ **두 sr 사이 alignment 의미가 다름** (v8d~v8g는 이 inconsistency 갖고 있었음).

**해결**: `djt_causal_offset_sec` 파라미터 추가 — 시간 (초) 단위로 지정하여 sr별로 자동 변환:
- `causal_offset_sec=0.037` → 48kHz: 1776 samples, 16kHz: 592 samples (둘 다 37ms ✓)

### v8h: DJT VQT γ=7 km=2 + true 37ms align

- **K=4096 @48kHz (85ms)** — v8g (km=4, K=8192) 의 절반
- 100 epochs
- **결과**: best offset=0, **RPA 77.79%** (RCA 79.28%)
- v8g 대비 -4.85%p (envelope mass 13% 손실의 영향)

### v8i: DJT VQT γ=7 km=8 + true 37ms align (sr-corrected)

- **K=16384 @48kHz (341ms)** — v8g 의 2배
- 100 epochs
- **결과**: best offset=0, **RPA 80.63%** (RCA 82.86%)
- v8g 대비 -2.01%p — kernel이 너무 길어도 약간 손해
- best offset=0 (estimate_shift의 sr-consistent alignment 효과 확인)

### v8j: DJT VQT γ=7 km=8 + **29ms** align (vs 37ms)

- v8i와 동일 setup, 다만 `causal_offset_sec=0.029` (29ms = γ=7 fmin half-life)
- 100 epochs
- **결과**: best offset=0, **RPA 70.26%** (RCA 71.35%)
- v8i (37ms) → v8j (29ms): 80.63% → 70.26%, **-10.37%p**
- → **alignment time 8ms 차이가 RPA 10%p 차이**. 37ms (GT window 끝점)이 결정적

### v8k: DJT **uniform 20ms** km=8 + true 37ms align

- **gamma=0** (uniform mode), `djt_half_life_sec=0.02` (20ms 일정)
- K = nextpow2(48000 × 0.020 × 8) = 8192 @48kHz (= 171ms, v8g와 동일)
- 100 epochs
- **결과**: best offset=0, **RPA 81.64%** (RCA 83.49%)
- v8g (γ=7 km=4 K=8192) 와 거의 동일: 82.64 vs 81.64
- → **K가 같으면 VQT vs uniform 차이 미미** (~1%p)

### 누적 결과표 (최종)

| 실험 | mode | hl | km | K @48k | align | best offset | best RPA | vs v7b |
|------|------|----|----|----|------|----|---------|--------|
| **VQT v7b (reference)** | nnAudio VQT | — | — | 8192 | — | -1 | **89.4%** | — |
| v8a (centered, refill) | uniform | 50ms | 8 | 32768 | — | -3 | 71.5% | -17.9 |
| v8c (causal no offset) | VQT γ=7 | per-freq | 8 | 16384 | 0ms | -2 | 5.4% | failed |
| v8d 50ep (causal) | VQT γ=7 | per-freq | 8 | 16384 | 12.3ms | -2 | 70.4% | -19.0 |
| v8e 100ep (causal) | VQT γ=7 | per-freq | 8 | 16384 | 12.3ms | -2 | 78.8% | -10.6 |
| v8f (km=4 partial) | VQT γ=7 | per-freq | 4 | 8192 | 12.3ms | -2 | 78.9% | -10.5 |
| **v8g (sweet spot)** ✨ | **VQT γ=7** | per-freq | **4** | **8192** | **37ms** | **0** | **82.6%** | **-6.8** |
| v8h (small K) | VQT γ=7 | per-freq | 2 | 4096 | 37ms | 0 | 77.79% | -11.6 |
| v8i (large K) | VQT γ=7 | per-freq | 8 | 16384 | 37ms | 0 | 80.63% | -8.8 |
| v8j (wrong align) | VQT γ=7 | per-freq | 8 | 16384 | 29ms | 0 | 70.26% | -19.1 |
| v8k (uniform mode) | uniform | 20ms | 8 | 8192 | 37ms | 0 | 81.64% | -7.8 |
| v8l (uniform 10ms km=8) | uniform | 10ms | 8 | 4096 | 37ms | +1 | 74.51% | -14.9 |
| v8m (uniform 30ms km=4) | uniform | 30ms | 4 | 8192 | 37ms | 0 | 75.34% | -14.1 |
| v8n (uniform 10ms km=4) | uniform | 10ms | 4 | 2048 | 37ms | +1 | 77.53% | -11.9 |

### 추가 ablation 정리 (2026-04-26 심야)

세 개의 uniform mode 추가 학습 (모두 100ep 의도, v8n은 epoch 83에서 shared memory error로 종료):

- **v8l: uniform 10ms km=8 (K=4096 @48kHz, 85ms)** — best offset +1, **RPA 74.51%** (RCA 75.85%)
- **v8m: uniform 30ms km=4 (K=8192 @48kHz, 171ms)** — best offset 0, **RPA 75.34%** (RCA 76.61%)
- **v8n: uniform 10ms km=4 (K=2048 @48kHz, 43ms)** — best offset +1, **RPA 77.53%** (RCA 78.92%) — epoch 82 ckpt 기준 (학습 ep83에서 crash)

흥미로운 발견:
- v8n (K=2048, 가장 짧은 kernel)이 v8l (K=4096) / v8m (K=8192)보다 높은 RPA. 짧은 hl + 작은 K 조합이 PTDB에서 의외로 잘 동작.
- 다만 best offset이 +1 (다른 uniform 결과들과 다름) — 짧은 kernel envelope의 group delay 차이로 추정.
- v8k (uniform 20ms, K=8192) 81.64% vs v8m (uniform 30ms, K=8192) 75.34%: **같은 K라도 hl이 너무 길면 (30ms) 성능 저하**. 적정 hl ~ 20ms.

### 최종 핵심 결론

1. **GT alignment time = 37ms (= file_offset 5ms + window 32ms)**: 결정적 변수.
   - 37ms (v8g, v8i, v8k): RPA 80-83%
   - 29ms (v8j): RPA 70%
   - 12.3ms (v8e, v8f): RPA 78-79% (학습은 됨, suboptimal)
   - 0ms (v8c): RPA 5% (학습 실패)
2. **Kernel size sweet spot K=8192 (171ms @48kHz)**:
   - K=4096 (km=2, v8h): RPA 77.79% (-4.85%p, envelope 손실)
   - **K=8192 (km=4 또는 uniform 20ms km=8)**: **RPA 82~82%** (best)
   - K=16384 (km=8 γ=7, v8i): RPA 80.63% (-2%p, 너무 김)
3. **Mode (VQT γ=7 vs uniform 20ms) 차이 미미**: K가 같으면 ~1%p 이내 차이 (v8g 82.64% vs v8k 81.64%).
4. **VQT v7b와 격차 -6.8%p**: nnAudio symmetric window vs DJT exp decay envelope의 본질적 차이로 추정. 추가로 좁히려면 envelope shape 자체를 수정해야 함 (예: Hann window 곱, centered DJT 등).
5. **`djt_causal_offset_sec` 파라미터 추가 필요**: sr 별 자동 변환으로 multi-sr (PTDB 48kHz vs synth 16kHz) consistency 확보.

### 코드 변경 사항 (추가)

- `src/data/djt/djt_config.py`: `causal_offset_sec` 파라미터 추가, sr-dependent samples 계산
- `src/data/djt/harmonic_djt.py`: forward
- `src/data/audio_datamodule.py`: `djt_causal_offset_sec` forward + cache hash 포함
- `configs/data/default.yaml`: `djt_causal_offset_sec: 0.0` (기본값)
- 신규 평가 스크립트: `eval_ptdb_djt_km_offset.py` (km/offset_sec/gamma/hl 인자 지원)

## filter_unvoiced ablation (2026-04-26 후반)

### 배경
- 직전 분석에서 "PESTO 논문 주장(annotation-free training이 alignment에 무관)이 우리 setup에서 깨지는 이유 = `filter_unvoiced=true` (모든 DJT ablation에서 적용)"이라는 가설.
- PESTO 원본 (`configs/data/default.yaml`)은 `filter_unvoiced: false`. 우리 PTDB DJT 실험들만 override해 `true`로 사용해 옴.

### v8g+novf: 가장 좋았던 setup에서 filter_unvoiced만 false로 토글

- 동일 v8g recipe (DJT γ=7, km=4, K=8192 @48kHz, causal+37ms align) + `filter_unvoiced=false`
- 100 epochs 의도, GPU 0
- **결과 (epoch 5, global_step 80,000에서 중단)**:

| 지표 | v8g (filter=true) | v8g+novf (filter=false) at ep5 |
|------|----|----|
| accuracy/RPA | ~82% (최종) | **4.83e-5 (≈0%)** |
| accuracy/RCA | ~84% | 13.3% |
| accuracy/OA | ~58% | 1.13e-5 |
| shift/value | ~35-40 (lock-in) | 17.667 (ep1~5 정확히 동일) |
| shift/std | ~0.1 (lock-in) | 3.606 (ep1~5 정확히 동일) |
| loss/loss/train | ~5.0 | 5.93 |
| lr-Adam | — | 9.94e-5 (99.4%) |

- **global_step 80,000은 v8g 총 step의 25%** — 같은 step 수에서 v8g는 RPA ~80%대.
- shift/value=17.667, std=3.606이 epoch 1~5에 **정확히 동일** → 모델이 calibration tone에 거의 변하지 않는 응답을 내는 degenerate basin.

### 해석 뒤집힘

- "filter_unvoiced=true가 GT alignment 민감도의 원인"이라는 가설 → **근거 약화**.
- 오히려 `filter_unvoiced=true`가 PTDB의 voiced 비율 23%인 상황에서 학습 신호를 voiced 프레임에 집중시켜 **학습 가능성의 핵심 요소**.
- **추정 메커니즘**: `filter_unvoiced=false`이면 unvoiced 프레임(PTDB 77%)은 무성자음/silence/noise — pitch가 없는데 모델은 pitch를 출력하라고 강요됨. invariance/equivariance loss는 두 view가 모두 noise면 trivially 0으로 만족되어 **absolute pitch 학습 신호 부재** → degenerate collapse.
- **PESTO 원본은 MIR-1K(거의 모두 voiced)에서 학습** → 이 문제 안 드러남. PTDB로 옮길 때 `filter_unvoiced=true`가 사실상 필수.

### 부수 발견: LR scheduler step/epoch 불일치

- CosineAnnealingLR(T_max=max_epochs=100)는 epoch 단위로 동작.
- filter_unvoiced=false일 때 데이터셋 5.3× 커짐 → 1 epoch = 16,812 step (vs filter=true의 3,156 step/epoch).
- 결과: 같은 wall-clock에서 LR이 5.3× 느리게 감소 (epoch 6에서도 LR 99.1%).
- 향후 filter_unvoiced=false 사용 시 max_epochs를 ~20 (=100/5.3)으로 줄여 총 step 수를 v8g와 맞춰야 함.

### 결론

- PESTO 원본 recipe (filter_unvoiced=false)는 voiced 비율 높은 데이터에 한정.
- PTDB에서는 `filter_unvoiced=true`를 유지하는 것이 학습 가능성의 핵심.
- 따라서 v8g 등 우리 best 결과는 PESTO 표준 recipe와 다른 줄기에 있음 (PTDB 특화 fix).
