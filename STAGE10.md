# Stage 10 — Hybrid CNN + HMM

Four matched experiments use the Stage 8 classifier fitting pool and Stage 9 mutation CNN checkpoint. CNN-only controls use the same 100-input head with the four HMM inputs zeroed. Frozen models reuse a disk-backed cache of 96-dimensional embeddings; joint models fine-tune the convolutional encoder while HMM parameters stay fixed. HMM columns 0,2,3,5 are standardized using only fitting-pool rows. All models use the same head initialization, training order, batch size, class weights, learning rates and epoch budget; early stopping may select different epochs. No test arrays are read or exported.

## Local commands (project root, existing .venv)

```sh
python src/test_stage10_hybrid.py
python src/stage10_hybrid.py check --device auto
caffeinate -i python src/stage10_hybrid.py prepare --device auto
caffeinate -i python src/stage10_hybrid.py train --model frozen_cnn --device auto
caffeinate -i python src/stage10_hybrid.py train --model frozen_hybrid --device auto
caffeinate -i python src/stage10_hybrid.py train --model joint_cnn --device auto
caffeinate -i python src/stage10_hybrid.py train --model joint_hybrid --device auto
caffeinate -i python src/stage10_hybrid.py evaluate --device auto
```

Defaults: batch 256, 8 epochs, patience 3, head LR .001, encoder LR .0001, weight decay .0001. Use the same original arguments plus `--resume` to recover from the last complete epoch. Use one device and consistent software if possible. Preserve completed artifacts; back up existing run outputs before changing configurations. The cache is bound to source/model/data checksums; do not replace it during an experiment. A successful `prepare` may be safely rerun and verifies an existing cache. Never load untrusted checkpoints.


## Outputs

- `data/processed/stage10_embeddings/{train,validation}.npy` and `manifest.json` (train array is ordered by classifier fitting indices, not entire training split).
- `artifacts/hybrid/{frozen_cnn,frozen_hybrid,joint_cnn,joint_hybrid}/`: checkpoint.pt, best.pt, training_summary.json, history.csv, validation_scores.npz.
- `reports/stage10/evaluation/`: hybrid_evaluation_report.txt, hybrid_selection.json, all_validation_metrics.csv, model_comparison.csv, ablation_differences.csv, ROC/PR plots, per-model learning curves and confusion matrices.

