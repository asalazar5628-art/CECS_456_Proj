#!/usr/bin/env bash
# Build report.pdf (12 pt, 1-inch margins) and an editable report.docx from report.md.
# Needs pandoc; the PDF step needs Node + Playwright (Chromium).
set -euo pipefail
cd "$(dirname "$0")"
python3 make_figures.py
pandoc report.md -s --css style.css --embed-resources --resource-path=. --metadata pagetitle=report -o report.html
node html_to_pdf.js "$PWD/report.html" "$PWD/report.pdf"
pandoc report.md --reference-doc=reference.docx --resource-path=. -o report.docx
rm -f report.html
