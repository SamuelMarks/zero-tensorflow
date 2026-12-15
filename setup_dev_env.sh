#!/bin/bash
set -euo pipefail
export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"
echo "Setting up local editable environment..."
python -m pip install --upgrade pip
grep -vhE '^(#|-r |ml-ecosystem-snapshots|zero-|$)' requirements.txt requirements-test.txt requirements-dev.txt | pip install -r /dev/stdin
pip install colorama "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99rc46/cdd-0.0.99rc46-py3-none-any.whl"
pip install --ignore-requires-python --no-deps \
  "griffelib @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffelib" \
  "griffecli @ git+https://github.com/SamuelMarks/griffe.git@rest#subdirectory=packages/griffecli" \
  "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest"
grep -hE '^(ml-ecosystem-snapshots|zero-)' requirements.txt requirements-test.txt | pip install --no-deps -r /dev/stdin
pip install --no-build-isolation --no-deps -e .
echo "Done!"
