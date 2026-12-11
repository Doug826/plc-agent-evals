Checking tool
- You may call check_program(code) with a complete program. It parses the program and checks it against this task's submission contract: declarations, I/O names and types, read-only inputs and the supported language profile. It returns compile and contract errors with line numbers.
- check_program does not run the program or simulate the plant. A clean result only means the program is accepted for execution; it says nothing about whether the control logic is correct.
- Fix any errors it reports and check again. After a failed check you may re-check at most {max_repairs} times, and the whole run is limited to {max_model_requests} model requests. Return your final answer before these run out.
