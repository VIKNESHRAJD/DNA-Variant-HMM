# Model card — Fine-tuned CNN + HMM

- Intended use: academic binary classification of ClinVar-labelled centred SNVs, not clinical decision making.
- Inputs: 201-base paired DNA, four HMM likelihood features; GRCh38 orientation.
- Output: score and development-calibrated score, with a frozen threshold.
- Evaluation: 230,849 held-out variants; AP 0.504368; ROC-AUC 0.835793; F1 0.493736.
- Matched comparison: positive interval excluding zero; see group-bootstrap intervals.
- Limitations: local sequence context only, ascertainment bias, dependent groups, training-seed uncertainty, no clinical calibration or external cohort validation.
- Prohibited interpretation: a model score is not a diagnosis or validated pathogenicity assessment.
- Provenance: protocol `c30ae29c1a5e1b57f96a82ad173b997c5c6566f4f827fbfe0677d1c38d6f27ea`; trained model hash `c68a871e50cb7df58b4c0f4a95b51c81c4dda6b6ca6371482c23712ec681e6de`.
