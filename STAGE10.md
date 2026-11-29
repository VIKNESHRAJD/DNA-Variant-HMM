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

## JupyterLab and Colab

Local: open `notebooks/stage10_jupyter.ipynb` with your project kernel. Colab: run `python src/make_stage10_colab_bundle.py --output ~/Downloads/DNA-Variant-HMM_Stage10_Colab.zip`, upload bundle to My Drive, open `notebooks/stage10_colab.ipynb`, select GPU runtime and run cells. No test arrays are included. The notebook extracts input data to `/content/DNA-Variant-HMM-stage10-input` and stores outputs in `/content/drive/MyDrive/DNA-Variant-HMM-stage10-run`. It auto-resumes completed checkpoints. Export results to a ZIP on Drive, including the embedding cache so the local copy can verify/reuse it. Back up existing local Stage 10 directories before extracting. Do not mix different runs. Drive interruption can still damage files; keep backups. GPU availability is not guaranteed.

## Outputs

- `data/processed/stage10_embeddings/{train,validation}.npy` and `manifest.json` (train array is ordered by classifier fitting indices, not entire training split).
- `artifacts/hybrid/{frozen_cnn,frozen_hybrid,joint_cnn,joint_hybrid}/`: checkpoint.pt, best.pt, training_summary.json, history.csv, validation_scores.npz.
- `reports/stage10/evaluation/`: hybrid_evaluation_report.txt, hybrid_selection.json, all_validation_metrics.csv, model_comparison.csv, ablation_differences.csv, ROC/PR plots, per-model learning curves and confusion matrices.

Keep data/model binaries out of Git. Freeze thresholds/model selection before final test evaluation in Stage 11. Validation threshold and model selection are exploratory; class-weighted scores are not clinically calibrated. HMM parameters are fixed even in joint mode. Frozen features are learned on the same supervised fitting pool; this is transfer/fine-tuning, not out-of-fold stacking. No validation fitting or test access. Single seed and one pretrained encoder do not establish statistical significance. CPU synthetic tests verify actual Stage 9 interfaces, alignment, normalization, cache, masking, gradients, resume, frozen weights, evaluation, and corrupted input rejection. Real ClinVar and accelerator runs remain unverified.
