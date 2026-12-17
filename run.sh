#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"
python3 main.py --camera 0 --quality high "$@"
