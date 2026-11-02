#!/bin/bash
# Runs every method in Table 2 of the paper on the full dataset, one at a time.
# Each run uses about 13 GB of memory, so don't run them side by side.
# Run it from this folder with: ./run_all.sh
set -e
DATA=data/settles.acl16.learning_traces.13m.csv.gz
PY=.venv/bin/python

run() {
    echo "=== $* ==="
    SECONDS=0
    $PY experiment_py3.py "$@" "$DATA"
    echo "finished in ${SECONDS}s"
}

run -m hlr          # HLR
run -m hlr -l       # HLR -lex
run -m hlr -t       # HLR -h
run -m hlr -l -t    # HLR -lex -h
run -m leitner
run -m pimsleur
run -m lr           # LR
run -m lr -l        # LR -lex
