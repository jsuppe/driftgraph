#!/usr/bin/env python3
"""Pre-process WHITEPAPER.md for PDF rendering.

Walks the whitepaper, replaces every ```mermaid ... ``` block with an
inline image reference pointing to the PNG already rendered under
docs/figures/. Naming logic must match figures/_render.sh.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent  # docs/
SRC = ROOT / "WHITEPAPER.md"
OUT = ROOT / "WHITEPAPER_for_pdf.md"
FIG_DIR = ROOT / "figures"


def slug(s: str) -> str:
    s = re.sub(r"[^\w\s-]", "", s).strip().lower()
    return re.sub(r"[\s-]+", "-", s)[:48] or "fig"


def main():
    src_lines = SRC.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    current_section = "intro"
    current_subsection = ""
    fig_idx_in_section = 0
    in_mermaid = False

    for line in src_lines:
        if not in_mermaid:
            m = re.match(r"^##\s+(\d+)\.\s+(.*)$", line)
            if m:
                current_section = f"sec{m.group(1)}-{slug(m.group(2))}"
                fig_idx_in_section = 0
                current_subsection = ""
                out_lines.append(line)
                continue
            m = re.match(r"^###\s+(\d+\.\d+)\s+(.*)$", line)
            if m:
                current_subsection = (
                    f"-{slug(m.group(1) + '-' + m.group(2))}")
                fig_idx_in_section = 0
                out_lines.append(line)
                continue
            m = re.match(r"^##\s+(.*)$", line)
            if m and not re.match(r"^##\s+\d+\.", line):
                current_section = slug(m.group(1))
                fig_idx_in_section = 0
                current_subsection = ""
                out_lines.append(line)
                continue
            if line.strip() == "```mermaid":
                in_mermaid = True
                continue
            out_lines.append(line)
            continue
        # in mermaid: discard until closing fence, then emit image
        if line.strip() == "```":
            in_mermaid = False
            fig_idx_in_section += 1
            name = (f"{current_section}{current_subsection}"
                    f"-{fig_idx_in_section:02d}")
            if len(name) > 80:
                name = name[:80]
            png = FIG_DIR / f"{name}.png"
            if not png.exists():
                print(f"WARNING: missing {png}", file=sys.stderr)
            # Use forward-slash path relative to docs/
            out_lines.append(f"![Figure]({png.as_posix().split('docs/')[-1]})")
            continue
        # else: skip mermaid body

    OUT.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(out_lines)} lines)")


if __name__ == "__main__":
    main()
