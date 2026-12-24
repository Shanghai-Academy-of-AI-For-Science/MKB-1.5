#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo 'Usage: bash run_examples.sh MODEL_DIR [check|molecule]' >&2
    exit 2
fi

runtime="$(dirname "${BASH_SOURCE[0]}")/runtime.py"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
case "${2:-check}" in
    check)
        export CUDA_VISIBLE_DEVICES=''
        exec python "$runtime" "$1" --check-science
        ;;
    molecule)
        exec torchrun --standalone --nproc-per-node=8 "$runtime" "$1" --molecule 'The molecule is ethanol.'
        ;;
    *)
        echo 'Choose check or molecule.' >&2
        exit 2
        ;;
esac
