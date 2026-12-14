#!/bin/bash
set -euo pipefail
export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"
echo "Setting up local editable environment..."
pip install -e ../zero-keras
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
echo "Done!"
