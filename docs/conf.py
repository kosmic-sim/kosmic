"""Sphinx configuration for the Kosmic Collaboration documentation."""

from __future__ import annotations

project = "Kosmic Collaboration"
copyright = "2026, Kosmic Collaboration"
author = "Kosmic Collaboration"
release = "0.2.0"

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autosectionlabel",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

# MyST Markdown configuration
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3
myst_dmath_allow_labels = True
myst_dmath_double_inline = True

# Avoid duplicate label warnings across pages
autosectionlabel_prefix_document = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# MathJax v3 configuration for crisp LaTeX rendering
mathjax3_config = {
    "tex": {
        "inlineMath": [["$", "$"], ["\\(", "\\)"]],
        "displayMath": [["$$", "$$"], ["\\[", "\\]"]],
        "processEscapes": True,
    }
}

# Theme: Furo with minimalist IBM Plex typography
html_theme = "furo"
html_title = "Kosmic Documentation"
html_static_path = ["_static"]
html_css_files = [
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@400;600&display=swap",
    "custom.css",
]

html_theme_options = {
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "top_of_page_buttons": ["view", "edit"],
    "source_repository": "https://github.com/kosmic-sim/kosmic-docs",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {
        "font-stack": "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif",
        "font-stack--monospace": "'IBM Plex Mono', ui-monospace, monospace",
        "color-brand-primary": "#0f62fe",
        "color-brand-content": "#0f62fe",
    },
    "dark_css_variables": {
        "font-stack": "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif",
        "font-stack--monospace": "'IBM Plex Mono', ui-monospace, monospace",
        "color-background-primary": "#0e1116",
        "color-background-secondary": "#161b22",
        "color-brand-primary": "#78a9ff",
        "color-brand-content": "#78a9ff",
    },
}
