# Split v2: calibration confirming check

17 Dec 2026. A confirming check under docs/split-v2-amendment-1.md. It adds one named
sensitivity set and does not change the primary test set of 54.

## What it checks

Amendment 1 stopped counting a shared `calibration.json` as a shared plant. This check looks
at the pairs of tasks that were linked only by such a file, and asks whether the two plants
actually read the same shared values.

## Inclusion rule

A test task goes in the `calibration_match` set if it pairs with a dev task such that:

1. both tasks build the same plant class (found through the `PLANTS` table, or the fixed
   class choice in `material_redesign`; an Easy task builds its parent's plant), and
2. at least one key of the shared calibration file is read by that class, where "read" means
   the key's name appears as a string literal in the class, its bases or
   `material_inventory.Base`.

Values are equal by construction, because the file is byte-identical. The Easy tasks in
question don't override any of the shared keys.

## Known limits

- It can include too much. A class that serves several modes is read as a whole, so a key
  used only in one mode's branch still counts for the other mode. A literal that matches a
  key but is used for something else also counts.
- It can include too little. A key read through a computed name, or in code outside the class,
  its bases and `Base`, is missed. Scenario parameters that override calibration values are
  not looked at.

## Result

Run by tasks/check_calibration_reads.py. There are two matches with a dev task:

- MAT-M07 (test, pitch) and dev MAT-E03 use the same transfer plant class and share 5 keys.
- MAT-M03 and MAT-E05 (test, datum) and dev MAT-M04 (classification) use the same redesign
  plant class and share all 14 keys.

The `calibration_match` set is the 54 test tasks without these three, so 51 tasks. It is
written to tasks/split-v2.json. Every other calibration-only pair uses a different plant
class.
