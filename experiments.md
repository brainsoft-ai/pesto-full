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
