#!/usr/bin/env bash
# Extract mermaid blocks from WHITEPAPER.md and render each to PNG.
# Names follow the section in which the block appears.
set -euo pipefail

cd "$(dirname "$0")/.."
src="WHITEPAPER.md"
out_dir="figures"
mkdir -p "$out_dir"

python <<'PY'
import re, pathlib, subprocess, sys, os

src = pathlib.Path("WHITEPAPER.md").read_text(encoding="utf-8")

# Section heading just before each mermaid block becomes the basename.
# Walk the file once, tracking the most-recent ## or ### heading.
blocks = []
current_section = "intro"
current_subsection = ""
fig_idx_in_section = 0
in_mermaid = False
buf = []

def slug(s):
    s = re.sub(r"[^\w\s-]", "", s).strip().lower()
    return re.sub(r"[\s-]+", "-", s)[:48] or "fig"

for line in src.splitlines():
    if not in_mermaid:
        m = re.match(r"^##\s+(\d+)\.\s+(.*)$", line)
        if m:
            current_section = f"sec{m.group(1)}-{slug(m.group(2))}"
            fig_idx_in_section = 0
            current_subsection = ""
            continue
        m = re.match(r"^###\s+(\d+\.\d+)\s+(.*)$", line)
        if m:
            current_subsection = f"-{slug(m.group(1) + '-' + m.group(2))}"
            fig_idx_in_section = 0
            continue
        m = re.match(r"^##\s+(.*)$", line)
        if m and not re.match(r"^##\s+\d+\.", line):
            # Top-level non-numbered headings (Abstract, References, ...)
            current_section = slug(m.group(1))
            fig_idx_in_section = 0
            current_subsection = ""
            continue
        if line.strip() == "```mermaid":
            in_mermaid = True
            buf = []
        continue
    # in mermaid block
    if line.strip() == "```":
        in_mermaid = False
        fig_idx_in_section += 1
        name = f"{current_section}{current_subsection}-{fig_idx_in_section:02d}"
        # Strip very long names
        if len(name) > 80:
            name = name[:80]
        blocks.append((name, "\n".join(buf)))
        buf = []
        continue
    buf.append(line)

print(f"Found {len(blocks)} mermaid blocks", flush=True)

out_dir = pathlib.Path("figures")
out_dir.mkdir(exist_ok=True)
for i, (name, body) in enumerate(blocks, 1):
    src_path = out_dir / f"{name}.mmd"
    out_path = out_dir / f"{name}.png"
    src_path.write_text(body + "\n", encoding="utf-8")
    print(f"[{i}/{len(blocks)}] rendering {name}.png ...", flush=True)
    res = subprocess.run(
        ["mmdc.cmd", "-i", str(src_path), "-o", str(out_path),
         "-w", "1400", "-b", "white"],
        capture_output=True, text=True, shell=False,
    )
    if res.returncode != 0:
        print(f"  FAIL ({res.returncode}): {res.stderr[:400]}", flush=True)
    else:
        print(f"  ok -> {out_path}", flush=True)
PY
