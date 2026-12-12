#!/usr/bin/env bash

script_path=$(realpath -- "${BASH_SOURCE[0]}") || exit 1
script_dir=${script_path%/*}
exec "$script_dir/.venv/bin/python" "$script_dir/benchmark.py" "$@"
