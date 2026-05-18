#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

./isaaclab.sh -p my_projects/kitchen_piper_grasp_orange_demo.py "$@"
