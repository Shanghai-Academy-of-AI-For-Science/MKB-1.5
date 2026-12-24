#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo 'Usage: bash run_examples.sh MODEL_DIR [check|check-gpu|molecule]' >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime="$root/code/inference.py"
python_bin="${PY:-python}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
case "${2:-check}" in
    check)
        export CUDA_VISIBLE_DEVICES=''
        exec "$python_bin" "$runtime" "$1" --check-science
        ;;
    check-gpu)
        exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 "$runtime" "$1" --check-gpu
        ;;
    molecule)
        exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 "$runtime" "$1" --molecule 'The molecule is ethanol.'
        ;;
    *)
        echo 'Choose check, check-gpu or molecule.' >&2
        exit 2
        ;;
esac
