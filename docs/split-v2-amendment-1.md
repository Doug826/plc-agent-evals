# Split v2, amendment 1: shared calibration files do not count as a shared plant

Approved by Doug in chat on 17 Dec 2026, before any test run.

Date: 17 Dec 2026. Signed: Doug

## What changes

In docs/split-v2-rule.md (committed in d2e408c before the audit), section a, step 3, the
file `calibration.json` is removed from the list of plant files. A shared plant is now a
shared package, a shared declared parent, or a byte-identical `plant.json` or
`mechanism-contract.json`. Nothing else in the rule changes. The floor of 50 test tasks is
unchanged.

## Why

The audit under the rule as written (commit 951160c, tasks/plant-clusters-v2.json) found 71
clusters, 11 of them shared, and would quarantine 20 of the 60 test tasks, leaving 40. That
is below the floor, so the process stopped and was flagged, as section c requires.

The cause is three `calibration.json` files that are each shared by several Material Medium
tasks:

- one file shared by MAT-M03 and MAT-M04
- one file shared by MAT-M06, MAT-M07, MAT-M08, MAT-M09 and MAT-M10
- one file shared by MAT-M11, MAT-M13, MAT-M16, MAT-M17, MAT-M19 and MAT-M20

Each of these is a table of default parameters for a whole generation of tasks, not the
model of one machine. The second file, for example, holds fields for dosing, handshakes,
pitch, racks and pushers, which belong to different machines. Each task's own `plant.json`
is different. Counting these files as a shared plant chained unrelated tasks into clusters
of 8 and 12, which is not what the rule was written to catch.

## What was and was not looked at

The change rests only on the structure of PLCWorld's files. No test task has ever been run.
No test results exist, and no dev scores were used to make this decision. Dev is unchanged.

## Result under the amended rule

81 clusters, 18 shared, 5 of them in Motion. Six test tasks are quarantined: MAT-E09,
MAT-E12, MAT-M09, MAT-M10, MOT-E04 and MOT-M03. This gives dev 40, test 54, quarantine 6.

Test tasks per stratum, v1 to v2:

| Stratum | v1 | v2 |
| --- | --- | --- |
| Material Easy | 9 | 7 |
| Material Medium | 12 | 10 |
| Material Hard | 9 | 9 |
| Motion Easy | 9 | 8 |
| Motion Medium | 12 | 11 |
| Motion Hard | 9 | 9 |
| Total | 60 | 54 |

## Results that will be reported (to go in the analysis plan)

- Primary: the 54 test tasks under the amended rule.
- Sensitivity 1: all 60 v1 test tasks.
- Sensitivity 2: the 40 test tasks left under the rule as originally written, which also
  sets aside MAT-E05, E06, E07, E11, E14, E15, M03, M07, M08, M11, M13, M16, M19 and M20.

If C against B points the same way across all three, the change of rule does not drive the
result.

## Confirming check

For each pair linked only by a shared calibration file, compare the calibration values that
each task's plant actually reads. This check can only confirm. If a pair matches on those
values, it is reported and added as a further named sensitivity set. It does not change the
primary list of 54.

## Stated limitation

The shared default tables link some dev tasks and some test tasks whatever the split, so
quarantine cannot remove that link. It will be stated as a limitation in the write-up.

## Also recorded

- Dataset version bumped for split-v2, noted in notes/PROGRESS.md.
- The bootstrap resamples plant clusters, with the task-weighted mean as the estimand.
