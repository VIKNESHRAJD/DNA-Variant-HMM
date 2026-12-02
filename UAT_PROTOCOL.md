# GeneInsight AI — Supervised usability evaluation protocol

**Study version:** stage139-v1. **Purpose:** evaluate usability and task completion of the research application, not clinical accuracy. **Design:** exploratory convenience sample of approximately 10–15 consenting adults (computing students, life-science students, faculty/researchers, other users). Target is a plan, not a completed sample. Obtain supervisor/institutional ethics guidance before recruitment or publication; no patient data or personal identifiers. Use the same app build, device, browser, model and development examples for each participant. Record deviations and limitations. Participation is voluntary; stopping carries no penalty. Provide the random withdrawal code after submission; agree on retention and withdrawal dates with the supervisor before collecting data. Export aggregates only for public reporting.

## Session script

1. Explain research purpose, data storage, voluntary participation and the application limitations. Obtain consent before any observations. Do not show SUS score or prior responses before the participant submits. Offer a brief neutral orientation, not a worked task demonstration.
2. Start a fresh participant session. Observer reads each task verbatim, starts a stopwatch when the participant begins, stops at completion, abandonment or the prespecified 3-minute per-task cap. Do not coach unless requested or necessary; any guidance on a task counts as assistance. An error is an incorrect action that requires correction, produces an invalid result, or misinterprets the requested output. Count errors consistently; deliberately entering invalid input for T2 is not itself an error. If a prerequisite failed, mark a dependent task not attempted or use a clearly documented facilitator reset before proceeding.
3. Record `Unassisted success`, `Assisted success`, `Failed` or `Not attempted`, elapsed seconds for attempted tasks, and errors. Mark unattempted tasks with no time or error count. Ask the participant to independently answer the 10 SUS statements after tasks and before discussing results. Optional feedback should not include names, identifiers or genetic data.
4. Submit the combined observation/questionnaire in Usability study. Provide withdrawal code privately. Clear UI fields with Start next participant; remove any saved practice history separately before next participant to avoid interference. Only the facilitator may operate history deletion and exports.

| ID | Task / success criterion |
|---|---|
| T1 | Load a development example; actual prediction and frozen score appear. |
| T2 | Set REF=ALT, submit with consent; error shown and participant recognizes reason. |
| T3 | Restore valid variant; correctly identify predicted class, score, threshold and research-only interpretation. |
| T4 | Download sample CSV, upload and run; complete table and valid results appear. |
| T5 | Return to a valid single analysis, generate IG; identify largest absolute HMM attribution and sign, not biological causation. |
| T6 | Find deployed joint_hybrid held-out AP and ROC-AUC; do not confuse them with accuracy or the blend. |
| T7 | With public example and storage consent, save history and download/open PDF. |
| T8 | Switch between light/dark using native settings. |

## Measures and analysis

- SUS: use the original 10 item wording and 1–5 scale. Score odd items as response−1 and even items as 5−response, sum then multiply by 2.5. Require all ten responses; report N, mean, median, and sample SD if N≥2. The scale is 0–100, not a percentage. Do not use an arbitrary score to claim clinical acceptance.
- Task completion = (unassisted successes + assisted successes) / attempted; unassisted completion = unassisted successes / attempted. Report counts and denominators for each task. Report median successful-task time, median attempted-task time, observed errors, failures and unattempted counts. No completed trials means missing rates rather than zero. Report qualitative feedback as deidentified themes, not raw comments. Do not compare participants' individual identities or infer clinical effectiveness.
- Keep the same build for this study. If the UI changes, run a new versioned study rather than mixing results. If someone withdraws, remove their stored row and update exported aggregates. Data can remain in backups or exports; handle those separately.

## Manual QA checklist (operator, not participant)

- [ ] Seven pages reachable and sidebar navigation / buttons function; no unexpected session-state leakage.
- [ ] Light/dark rendering, narrow viewport and zoom, keyboard tab/Enter, readable charts and contrast.
- [ ] Valid example, invalid chromosome/position, REF=ALT, REF mismatch, unsupported variants all handled.
- [ ] Real sample CSV and site-only VCF upload; mixed valid/invalid rows, size limit, download and inspect CSV.
- [ ] XAI follows latest variant; diagnostics and warnings shown; export complete JSON/CSV.
- [ ] Actual Stage 11 metrics agree with saved report; no fabrication when report is missing.
- [ ] History persists, exact duplicate prevention, PDF layout, individual deletion, consent controls.
- [ ] UAT rejects incomplete/no-consent form, saves valid response, resets next participant, analytics and withdrawal work.
- [ ] Real parity and benchmark script completes; document exceptions without tuning on held-out test.

## Reference

Brooke, J. (1996). SUS: A quick and dirty usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & A. L. McClelland (Eds.), *Usability Evaluation in Industry*, pp. 189–194. Taylor & Francis. The scale is used with acknowledgement. https://germanupa.de/sites/default/files/2021-12/brooke1996sus.pdf
