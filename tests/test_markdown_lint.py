"""GitHub Markdown rendering linter (GFM inline/display math, underscores, fences, links)."""

from __future__ import annotations

import glob
import os
import re
import unittest
from typing import List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lint_markdown_file(rel_path: str) -> List[str]:
    """Check a single Markdown file for GitHub rendering errors."""
    abs_path = os.path.join(REPO_ROOT, rel_path)
    with open(abs_path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    errors: List[str] = []
    in_fence = False
    in_math_fence = False

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()

        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                in_math_fence = stripped.startswith("```math")
            else:
                in_fence = False
                in_math_fence = False
            continue

        if in_fence:
            if in_math_fence and (r"\_" in line or re.search(r"\\text\{[^}]*_", line)):
                errors.append(
                    f"{rel_path}:{idx}: Underscore inside \\text{{...}} or escaped '\\_' in math block."
                )
            continue

        # Prefer ```math fenced blocks over $$ to avoid GFM list/underscore conflicts
        if "$$" in stripped:
            errors.append(
                f"{rel_path}:{idx}: Use fenced '```math' blocks instead of '$$' for reliable GFM rendering."
            )

        # No underscores inside \text{...} in inline math
        if r"\_" in line or re.search(r"\\text\{[^}]*_", line):
            errors.append(
                f"{rel_path}:{idx}: Underscore inside \\text{{...}} or escaped '\\_' in math mode."
            )

        # Strip GitHub backtick-fenced inline math $`...`$ first, then regular inline code `...`
        no_bt_math = re.sub(r"\$`[^`]+`\$", "", line)
        no_code = re.sub(r"`[^`]*`", "", no_bt_math)

        # Any remaining plain inline $...$ containing '_' breaks GFM emphasis parsing!
        for m in re.finditer(r"(?<!\$)\$([^$\n]+?)\$(?!\$)", no_code):
            if "_" in m.group(1):
                errors.append(
                    f"{rel_path}:{idx}: Inline math '{m.group(0)}' contains '_'; use GitHub $`...`$ syntax to prevent GFM italics mangling."
                )

        # Check balanced remaining '$' delimiters
        if no_code.count("$") % 2 != 0:
            errors.append(f"{rel_path}:{idx}: Unbalanced inline '$' math delimiter.")

        # Check relative .md links resolve to existing files
        for target in re.findall(r"\[[^\]]*\]\(([^)]+\.md)(?:#[^)]*)?\)", no_code):
            if target.startswith(("http://", "https://")):
                continue
            resolved = os.path.normpath(os.path.join(os.path.dirname(abs_path), target))
            if not os.path.exists(resolved):
                errors.append(f"{rel_path}:{idx}: Broken relative Markdown link '{target}'.")

        # Check bare un-backticked underscore pairs in prose (GFM turns _..._ into italics)
        prose = re.sub(r"\$[^$]*\$", "", no_code)
        prose = re.sub(r"\[[^\]]*\]\([^)]*\)", "", prose)
        if prose.count("_") >= 2 and not (rel_path == "README.md" and idx == 1):
            errors.append(
                f"{rel_path}:{idx}: Multiple bare '_' in prose may render as italics on GitHub; wrap identifiers in backticks."
            )

    if in_fence:
        errors.append(f"{rel_path}: Unclosed fenced code/math block ('```').")

    return errors


class TestMarkdownRenderingLint(unittest.TestCase):
    def test_all_markdown_files_pass_github_rendering_lint(self) -> None:
        md_files = sorted(
            os.path.relpath(p, REPO_ROOT)
            for p in glob.glob(os.path.join(REPO_ROOT, "**", "*.md"), recursive=True)
        )
        self.assertGreater(len(md_files), 0)

        all_errors: List[str] = []
        for rel_path in md_files:
            all_errors.extend(lint_markdown_file(rel_path))

        self.assertEqual(
            all_errors,
            [],
            msg="Markdown rendering errors found:\n  " + "\n  ".join(all_errors),
        )


if __name__ == "__main__":
    unittest.main()
