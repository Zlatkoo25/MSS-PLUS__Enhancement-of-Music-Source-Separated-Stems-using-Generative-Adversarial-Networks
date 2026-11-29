# Ablation configs (paper Table 3)

| config | paper row |
|---|---|
| `depth3.yaml` | MSS+ with 3 Downsampling Layers |
| `no_augmentation.yaml` | MSS+ without On-The-Fly Augmentation |
| `no_feature_matching.yaml` | MSS+ without Feature Matching Loss |
| `three_discriminators.yaml` | MSS+ with 3 Discriminators |
| `configs/thesis.yaml` as is | MSS+ without Learning Rate Scheduling (the notebook has no scheduler) |

Each inherits `configs/thesis.yaml`. The "Full MSS+" row used a step-decay schedule
whose settings are not in the notebook; see `docs/PAPER_VS_CODE.md`. Once they are
filled into `stage2.lr_scheduler`, the full model and every ablation can be retrained
with the same training length:

```bash
mssplus-train --config configs/ablations/depth3.yaml --stage 1
mssplus-train --config configs/ablations/depth3.yaml --stage 2
```

`depth3` changes the generator, so it needs its own stage 1. `no_feature_matching`
and `three_discriminators` only change stage 2, so they can start from the full
model's stage-1 checkpoint (`--set stage2.init_from=runs/thesis/stage1/checkpoints/last.pth`).
