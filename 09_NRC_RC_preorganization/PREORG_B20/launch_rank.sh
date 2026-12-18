#!/bin/bash
set -eo pipefail

RANK="${OMPI_COMM_WORLD_RANK:?Missing MPI rank}"

case "$RANK" in
    0) WALKER=W1 ;;
    1) WALKER=W2 ;;
    *) exit 1 ;;
esac

cd "$RUN_ROOT/$WALKER"

STATE="$PWD/.qm_emma"

export QM_EMMA_BRIDGE_REQ_FIFO="$STATE/request.fifo"
export QM_EMMA_BRIDGE_DONE_FIFO="$STATE/done.fifo"
export QM_EMMA_BRIDGE_RESULT_FIFO="$STATE/result.fifo"
export QM_EMMA_BRIDGE_ERROR_FILE="$STATE/error.log"
export QM_EMMA_BRIDGE_PID="$(cat "$STATE/daemon.pid")"

export PATH="$STATE/bin:$PATH"

test -p "$QM_EMMA_BRIDGE_REQ_FIFO"
test -p "$QM_EMMA_BRIDGE_DONE_FIFO"
test -p "$QM_EMMA_BRIDGE_RESULT_FIFO"

echo "MPI rank $RANK | $WALKER | $PWD"
echo "QM_eMMa PID: $QM_EMMA_BRIDGE_PID"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-UNSET}"

exec "$AMBERHOME/bin/sander.MPI" \
    -ng 2 \
    -groupfile "$RUN_ROOT/groupfile"
