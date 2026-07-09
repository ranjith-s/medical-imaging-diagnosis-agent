from __future__ import annotations

from pathlib import Path


def resolve_explainer_html(root: Path | None = None) -> Path:
    """Return the built explainer HTML artifact if it exists."""
    base = Path(root or Path(__file__).resolve().parent.parent)
    candidates = [
        base / "visualization" / "pneumoscan_explainer.html",
        base / "visualization" / "template.html",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def load_explainer_html(root: Path | None = None) -> str:
    """Load the explainer HTML artifact as a string."""
    path = resolve_explainer_html(root)
    if not path.exists():
        raise FileNotFoundError(f"Explainer artifact not found: {path}")
    return path.read_text(encoding="utf-8")
