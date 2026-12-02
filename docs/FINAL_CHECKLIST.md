# GeneInsight AI — release acceptance checklist

Record date, commit hash, environment snapshot, actual outcomes, reviewer, and any deviations. Do not mark unrun tests as passed.

## Research integrity
- [ ] Original ClinVar snapshot and GRCh38 FASTA/index identified; acquisition checksums retained.
- [ ] Dataset split/encoding manifests preserved; held-out test protocol unchanged.
- [ ] Stage 11 final report and frozen protocol checksum verified; actual metrics reviewed.
- [ ] Stage 12 explanations and completeness diagnostics reviewed.
- [ ] No retraining or test-driven tuning performed for deployment.

## Technical acceptance
- [ ] Existing environment recorded; `pip check` passes.
- [ ] `stage140_release.py check --live --qa` passes.
- [ ] All earlier UI tests and four deployment tests run; skipped/failed tests documented.
- [ ] Stage 139 parity/benchmark report shows actual validation-only results; XAI warnings reviewed.
- [ ] Artifact inventory generated, backed up securely and verified.
- [ ] Local launcher binds 127.0.0.1 only.

## Interface and demonstration
- [ ] Dark Molecular Observatory theme displays; light option remains accessible.
- [ ] All seven pages navigate correctly; keyboard and narrow-width checks complete.
- [ ] Public sample single/CSV/VCF predictions succeed; invalid inputs are rejected.
- [ ] Attribution views, frozen performance dashboard, report generation and downloads verified.
- [ ] Optional history persists, duplicate handling and deletion verified.
- [ ] Supervised demonstration uses public examples; no exposed network service.

## User evaluation
- [ ] Supervisor/institutional approval and consent obtained as required.
- [ ] UAT task outcomes, errors, times and SUS questionnaire collected from real participants.
- [ ] Analytics checked against submitted responses; no fabricated metrics.
- [ ] Aggregate report and limitations reviewed before dissemination.

## GitHub release
- [ ] README and dependencies reviewed; source and artwork staged explicitly.
- [ ] `git-check` passes; manual secret/large-file/history review complete.
- [ ] No data, weights, SQLite databases, private participant exports or secrets committed.
- [ ] Remote repository and branch verified; commit pushed.
- [ ] Optional release tag created only after tests and approval.

## Sign-off

| Item | Result / evidence |
|---|---|
| Date | |
| Git commit | |
| Python / OS | |
| Automated tests (passed / skipped / failed) | |
| Real validation parity | |
| Benchmark summary | |
| UAT sample size and mean SUS | |
| Outstanding issues | |
| Reviewer | |

Academic research only; no clinical diagnostic claims.
