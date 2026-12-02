#!/bin/bash
# Verifies the integrity of the package (SHA256SUMS.txt) and the checksums of the analysis plans that are included as fixed.
set -uo pipefail
source "$(dirname "$0")/common.sh"
status=0
step "all files of the package (SHA256SUMS.txt)"
( cd "$PKG" && sha256sum -c --quiet SHA256SUMS.txt && echo "all files unchanged" ) || status=1
step "analysis plans of 23 November 2026"
( cd "$PKG/plans" && sha256sum -c --ignore-missing SHA256SUMS_plans.txt ) || status=1
step "class file of the independent selection (written before the orientation measurement)"
( cd "$PKG/results" && echo "$(head -1 ind_classes.sha256 | cut -d' ' -f1)  ind_classes.json" | sha256sum -c - ) || status=1
echo; if [ $status -eq 0 ]; then echo "RESULT: all checksums agree"; else echo "RESULT: AT LEAST ONE CHECKSUM DIFFERS"; fi
exit $status
