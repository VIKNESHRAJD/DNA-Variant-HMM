# GeneInsight AI — Application testing and usability evaluation

**Status: template — no real participant or local model benchmark results are supplied.**

## 1. Aim and environment

Evaluate application functionality, fidelity to the frozen research model, responsiveness, and perceived usability. Record application commit, OS, Python/Streamlit versions, hardware, browser, date, protocol hash, participant inclusion and ethics/consent procedure. Do not include identities.

## 2. Automated verification

| Test | Observed result |
|---|---|
| Unit tests (passed / failed / skipped) | [enter actual local log] |
| AppTest (passed / failed / skipped) | [enter actual local log] |
| Development parity sample count | [verification.json] |
| Maximum raw/calibrated absolute difference | [verification.json] |
| Class mismatches at frozen operating points | [verification.json] |
| Single/batch parity | [verification.json status] |
| XAI numerical completeness | [verification.json xai] |
| Manual browser QA | [completed checklist and defects] |

## 3. Performance benchmarking

| Measurement | Observed |
|---|---|
| Startup seconds | [actual] |
| Single variant median / p95 seconds | [actual] |
| Batch median / p95 seconds; batch size | [actual] |
| Variants per second | [actual] |
| Peak process RSS MiB | [actual] |
| XAI seconds | [actual] |

## 4. User acceptance study

Study version, recruitment, N consented, N submitted, withdrawals, missing or unattempted tasks, deviations. Insert aggregate task table (counts, completion/unassisted rates, median times, errors) exported from the Usability study page. Report mean/median SUS, sample SD when applicable, and anonymous qualitative themes. Describe assistance and failed tasks. Include only aggregate participant results; never invent scores or publish private exports.

## 5. Findings and limitations

[Describe actual defects, actions and unresolved issues.] Convenience sample, manual timing, possible learning effects, device-specific benchmark results, limited SNV scope and unencrypted single-user local storage. Usability is not clinical validity. No model or threshold selection based on held-out test data. Preserve the Stage 11 results.

## 6. Conclusion

[Summarize actual evidence and recommendations; distinguish observed results from goals.]
