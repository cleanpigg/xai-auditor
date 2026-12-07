"""Sphinx configuration for xai-auditor documentation."""

from __future__ import annotations

import sys
from pathlib import Path

# Resolve package directly from repository src/ directory
DOCS_SOURCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_SOURCE_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from xai_auditor.__version__ import __author__, __license__, __version__  # noqa: E402

# -- Project information -----------------------------------------------------

project = "xai-auditor"
author = __author__
copyright = f"2026, {__author__} ({__license__})"
version = __version__
release = __version__

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

# -- MyST & MyST-NB configuration --------------------------------------------

nb_execution_mode = "off"
myst_enable_extensions = [
    "colon_fence",
    "deflist",
]
myst_heading_anchors = 3

# -- Autodoc & Napoleon configuration ----------------------------------------

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_mock_imports = ["shap", "lime", "sklearn", "pandas"]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_use_ivar = True
napoleon_use_param = True
napoleon_use_rtype = True

# -- Intersphinx configuration -----------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}
intersphinx_timeout = 10

# -- Options for HTML output -------------------------------------------------

html_theme = "furo"
html_title = f"xai-auditor {release}"
html_theme_options = {
    "source_repository": "https://github.com/cleanpigg/xai-auditor/",
    "source_branch": "main",
    "source_directory": "docs/source/",
}


def _normalize_autodoc_docstring(
    app: object,
    what: str,
    name: str,
    obj: object,
    options: object,
    lines: list[str],
) -> None:
    """Normalize plain-text list/math/code patterns in unchanged docstrings for docutils."""
    import re

    list_item_re = re.compile(r"^(\s*)(?:[-*]|\d+\.)\s+")
    bare_abs_re = re.compile(r"(?<![`|])\|([^|\n`]+)\|(?![`|])")

    new_lines: list[str] = []
    for idx, raw_line in enumerate(lines):
        # Wrap bare |...| expressions outside backticks/double-bars so docutils
        # does not interpret them as RST substitution references.
        parts = raw_line.split("`")
        for p_idx in range(0, len(parts), 2):
            parts[p_idx] = bare_abs_re.sub(r"``|\1|``", parts[p_idx])
        line = "`".join(parts)

        prev = new_lines[-1] if new_lines else ""
        # Convert `Heading:\n    code` blocks into RST literal blocks when followed by indented non-list lines
        if (
            prev.strip().endswith(":")
            and not prev.strip().endswith("::")
            and idx < len(lines)
            and raw_line.startswith("    ")
            and not list_item_re.match(raw_line)
            and not new_lines[-1].lstrip().startswith(("-", "*", "Parameters", "Returns", "Raises", "Attributes"))
        ):
            new_lines[-1] = prev + ":"
            new_lines.append("")
        # Insert blank line before list items immediately following prose or parent items with deeper indent
        elif list_item_re.match(line) and prev.strip():
            prev_match = list_item_re.match(prev)
            cur_indent = len(line) - len(line.lstrip())
            prev_indent = len(prev) - len(prev.lstrip())
            if prev_match is None or cur_indent > prev_indent:
                new_lines.append("")
        # Insert blank line when unindenting out of an indented block directly into prose
        elif (
            prev.startswith("    ")
            and line.strip()
            and not line.startswith(" ")
            and not list_item_re.match(line)
            and not (idx + 1 < len(lines) and lines[idx + 1].startswith("---"))
        ):
            new_lines.append("")

        new_lines.append(line)

    lines[:] = new_lines


def setup(app: object) -> None:
    """Register build-time docstring normalization before Napoleon runs."""
    app.connect("autodoc-process-docstring", _normalize_autodoc_docstring, priority=400)

