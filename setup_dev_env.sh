#!/bin/bash
set -euo pipefail
export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"
echo "Setting up local editable environment..."
pip install "ml-ecosystem-snapshots @ https://github.com/SamuelMarks/ml-ecosystem-snapshots/releases/download/v0.0.9/ml_ecosystem_snapshots-0.0.9-py3-none-any.whl"
pip install "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.9/ml_switcheroo_ir-0.0.9-py3-none-any.whl"
pip install "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.4/ml_switcheroo_compiler-0.0.4-py3-none-any.whl"
pip install -r requirements-test.txt
pip install -e ../zero-keras
pip install -e .
echo "Done!"
