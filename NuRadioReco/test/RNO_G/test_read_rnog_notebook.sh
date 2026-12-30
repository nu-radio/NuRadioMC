#!/bin/bash

# Without pipefail, the exit code of jupyter would be lost in the pipe
set -eo pipefail

LOG=$(mktemp "${TMPDIR:-/tmp}/rnog_notebook.XXXXXX")
trap 'rm -f "$LOG"' EXIT

if ! jupyter execute NuRadioReco/examples/Interactive/read_RNOG_data.ipynb 2>&1 | tee "$LOG"; then
    # The notebook queries the hardware database. An unreachable server says nothing about our code
    if grep -qE "ServerSelectionTimeoutError|AutoReconnect|NetworkTimeout" "$LOG"; then
        # "::warning::" shows up in the summary of the CI run
        echo "::warning title=RNO-G notebook skipped::Database not reachable"
    else
        exit 1
    fi
fi
