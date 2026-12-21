# Split v2: quarantine rule for shared plants

Fixed on 17 Dec 2026, before the audit was run. Split v2 is made from split v1
(tasks/split-v1.json, 40 dev and 60 test, seed 20261209) by quarantining test tasks.
Nothing is moved into dev and nothing is redrawn.

Why: the PLCWorld authors note that 13 of the 15 Material Easy tasks reuse a Material
Medium plant model. Where one of a pair is in dev and the other in test, work tuned on the
dev task can carry over to the test task, so the test result is not clean.

## a. What "same plant" means

Two tasks share a plant if they resolve to the same plant model package, or if their plant
model files are byte for byte the same. The audit applies this exact test to all 100 tasks
in PLCWorld 85e3537 (evaluator/manifest.json), Material and Motion, every backend.

1. Packages of a task. Start from the task's `package` in evaluator/manifest.json, resolved
   in its backend (common: evaluator/common/groups/<group>/runtime, with the group from
   evaluator/common/manifest.json; motion: evaluator/motion; priority: evaluator/priority).
   Add any `legacy_package`, `hard_policy.package` and `original_entry.task_path` given for
   it in evaluator/common/manifest.json. All of these are the task's packages.
2. Declared parents. In every JSON file of each of those packages, scenarios included, read
   the keys `parent_path`, `source_task`, `parent_medium` and `legacy_package`. A path value
   names a package in the same group. A `parent_medium` value is an internal Motion id such
   as MOT-V07-D08; it is the same package as a path `tasks/mot_v07_d08_*`, so a path of that
   form and that id count as one key.
3. Same files. For each package, take the SHA-256 of `plant.json`, `mechanism-contract.json`
   and `calibration.json` where they exist. Two tasks match if a file of the same name has
   the same hash.
4. Clusters. Every package from 1, every parent from 2 and every hash from 3 is a key. Two
   tasks that share any key are linked, and clusters are the connected groups of tasks
   (union-find). A task linked to nothing is a cluster of one. A parent that is not itself
   one of the 100 tasks still links the tasks that name it.

Not counted: simulator library code shared by a whole backend, scene and visual geometry
(`source_scene`, `geometry_profile`, visual variants), and scene hierarchy keys such as
`parent: CELL`. These are shared by many unrelated tasks and are not a task's plant model.

## b. The rule

Any plant cluster with members in both dev and test has its test members quarantined.
Dev is unchanged.

## c. Floor

If the primary test set would fall below 50 tasks, stop and flag it for Doug rather than
quarantine further.

## d. How quarantined tasks are handled

Quarantined tasks stay locked exactly like test, are run alongside test, and are reported
as a labelled secondary set. The full 60 task v1 test result is reported as a sensitivity
check.

## e. Notes for the analysis plan

- Plant clusters are the primary resampling unit of the bootstrap. The estimand stays the
  task-weighted mean. Resampling single tasks is a sensitivity check.
- Results are also given per stratum (family x tier).
- The power simulation is rerun at the final test size with cluster resampling. That
  simulation is Doug's own work.
- Shakedown results already run belong to split-v1 and are labelled that way.
