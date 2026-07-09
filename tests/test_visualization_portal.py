from pathlib import Path

from visualization.portal_utils import resolve_explainer_html


def test_resolve_explainer_html_prefers_built_artifact() -> None:
    root = Path(__file__).resolve().parents[1]
    path = resolve_explainer_html(root)

    assert path.name == "pneumoscan_explainer.html"
    assert path.exists()
