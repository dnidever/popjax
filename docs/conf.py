"""Sphinx configuration for the popjax documentation (Read the Docs)."""

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "popjax"
author = "David Nidever"
copyright = "2026, David Nidever"
try:
    from popjax import __version__ as release
except Exception:  # pragma: no cover - docs build without the package
    release = "0.0.1"
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "results", "logo/*.svg", "Thumbs.db", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "dollarmath", "deflist"]
myst_heading_anchors = 3
# the technical notes link to scripts outside docs/ (benchmarks/...), which
# are not Sphinx documents
suppress_warnings = ["myst.xref_missing", "myst.header", "ref.python"]

autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": False}
autodoc_typehints = "description"
autodoc_mock_imports = ["optax", "blackjax", "matplotlib"]
napoleon_google_docstring = False
napoleon_numpy_docstring = True
# Attributes sections become fields of the class entry, not separate objects
# (dataclass fields are already listed by autodoc)
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://jax.readthedocs.io/en/latest/", None),
}

html_theme = "furo"
html_title = f"popjax {release}"
html_logo = "logo/popjax_logo_256.png"
html_favicon = "logo/popjax_logo_256.png"
html_static_path = []
html_theme_options = {
    "source_repository": "https://github.com/dnidever/popjax/",
    "source_branch": "main",
    "source_directory": "docs/",
}
