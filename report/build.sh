#!/usr/bin/env bash
# Build report.docx (Arial 12 pt, double spaced, 1-inch margins, footnotes) and report.pdf from report.md.
# Needs pandoc and LibreOffice (soffice); python-docx only if reference.docx must be regenerated.
set -euo pipefail
cd "$(dirname "$0")"
python3 make_figures.py
[ -f reference.docx ] || python3 make_reference_docx.py
pandoc report.md --columns=60 --reference-doc=reference.docx --resource-path=. -o report.docx
soffice --headless --convert-to pdf report.docx >/dev/null
