#!/usr/bin/env bash
# Build the whitepaper PDF.
# Steps:
#   1. Render mermaid diagrams to PNG (idempotent).
#   2. Pre-process WHITEPAPER.md → WHITEPAPER_for_pdf.md, swapping
#      mermaid blocks for image references.
#   3. Run md-to-pdf with the project stylesheet.
#   4. Rename to Driftgraph_Whitepaper_v0.4.pdf.
#
# Prereqs:
#   npm install -g @mermaid-js/mermaid-cli md-to-pdf
set -euo pipefail

DOCS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DOCS_DIR"

echo ">> Rendering mermaid diagrams to PNG..."
bash figures/_render.sh

echo ">> Pre-processing markdown for PDF..."
python figures/_md_for_pdf.py

echo ">> Generating PDF..."
md-to-pdf WHITEPAPER_for_pdf.md \
    --stylesheet figures/_pdf_style.css \
    --pdf-options '{"format":"Letter","printBackground":true,"margin":{"top":"0.75in","bottom":"0.85in","left":"0.7in","right":"0.7in"}}'

mv WHITEPAPER_for_pdf.pdf Driftgraph_Whitepaper_v0.4.pdf
echo ">> Wrote: docs/Driftgraph_Whitepaper_v0.4.pdf"
ls -lh Driftgraph_Whitepaper_v0.4.pdf
