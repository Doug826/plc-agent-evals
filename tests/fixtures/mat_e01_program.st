PROGRAM Main
VAR
    X10 : BOOL;
    D10 : INT;
    Y2 : BOOL;
    Y20 : BOOL;
    X20 : BOOL;
    startEdge : R_TRIG;
    requested : BOOL;
    holdConfirm : TON;
    done : BOOL;
END_VAR
startEdge(CLK := X10);
IF startEdge.Q THEN
    requested := TRUE;
END_IF;
Y20 := requested;
holdConfirm(IN := requested AND X20, PT := T#50ms);
IF holdConfirm.Q THEN
    done := TRUE;
END_IF;
Y2 := done;
END_PROGRAM
