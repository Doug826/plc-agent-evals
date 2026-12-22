Answer format for this harness
- Return your answer through the final_result output tool, not as plain text.
- program: the complete Structured Text PROGRAM as plain source, following the rules above (no Markdown fences, no explanatory prose).
- assumptions: a short list of assumptions you made where the specification left a choice open. It may be empty.
- known_limits: a short list of situations you know the program does not handle. It may be empty.
- tested_conditions: one entry per condition you ran with the simulate tool, each the exact "values" object you passed, written as compact JSON text (for example {"a/b": 1, "c": 0.5}). List only conditions the simulate tool ran (status "ran"), not rejected ones. It may be empty.
