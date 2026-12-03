#!/usr/bin/env bash
# Zip what the moderator-prompt study needs on Colab: code, prompts (v1 + pe1, frozen), configs,
# the processed datasets, the IKS gold, the rendered jobs and the notebook.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p dist
rm -f dist/pe-judges.zip
zip -qr dist/pe-judges.zip README.md pyproject.toml uv.lock src prompts configs scripts/pe_paper data/processed \
    results/pe_paper/judge_jobs.jsonl.gz results/iks_labels/iks_gold_human.csv notebooks/colab_pe_judges.ipynb \
    -x '*__pycache__*' '*.DS_Store' '*.pyc'
echo "wrote dist/pe-judges.zip ($(du -h dist/pe-judges.zip | cut -f1))"
echo "upload it to Google Drive as: MyDrive/pramana-panel/pe-judges.zip"
