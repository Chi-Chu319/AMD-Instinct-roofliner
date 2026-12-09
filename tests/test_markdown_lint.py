"""GitHub Markdown rendering linter (math underscores, display blocks, fences, links)."""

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
    in_display_math = False

    for idx, line in enumerate(lines, 1):
        stripped = line.strip()

        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        # Display math delimiters must be on their own lines for reliable GFM rendering
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if "$$" in stripped and not in_display_math:
            errors.append(
                f"{rel_path}:{idx}: Single-line '$$...$$' breaks GFM math rendering when underscores appear; put '$$' on separate lines."
            )

        # No underscores inside \text{...} (breaks GitHub KaTeX/MathJax or renders inconsistently)
        if r"\_" in line or re.search(r"\\text\{[^}]*_", line):
            errors.append(
                f"{rel_path}:{idx}: Underscore inside \\text{{...}} or escaped '\\_' in math mode."
            )

        if not in_display_math:
            # Strip inline code, inline math, and markdown link targets before checking prose
            no_code = re.sub(r"`[^`]*`", "", line)

            # Check balanced inline '$' delimiters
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
        errors.append(f"{rel_path}: Unclosed fenced code block ('```').")
    if in_display_math:
        errors.append(f"{rel_path}: Unclosed display math block ('$$').")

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
