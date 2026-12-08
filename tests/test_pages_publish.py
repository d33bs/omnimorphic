import importlib.util
from pathlib import Path

WORKFLOW = Path(__file__).parents[1] / ".github/workflows/publish-report.yml"


def test_pages_links_the_repository_and_the_model_hub():
    spec = importlib.util.spec_from_file_location(
        "bis", Path(__file__).parents[1] / "scripts/build_interim_summary.py"
    )
    assert spec is not None and spec.loader is not None
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    source = (
        Path(__file__)
        .parents[1]
        .joinpath("scripts/build_interim_summary.py")
        .read_text()
    )
    assert 'href="https://github.com/d33bs/omnimorphic"' in source
    assert 'href="https://huggingface.co/d33bs/omnimorphic"' in source


def test_pages_serves_one_summary_instead_of_the_reports():
    text = WORKFLOW.read_text()
    assert "cp reports/summary.html _site/index.html" in text
    assert "cp -R reports/figures _site/figures" in text
    assert ".nojekyll" in text
    for stray in ("crop-smoke", "segmenter-wide-144", "native-watershed"):
        assert stray not in text


def test_the_summary_links_reports_to_the_repository_not_to_missing_pages():
    spec = importlib.util.spec_from_file_location(
        "bis", Path(__file__).parents[1] / "scripts/build_interim_summary.py"
    )
    assert spec is not None and spec.loader is not None
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    source = (
        Path(__file__)
        .parents[1]
        .joinpath("scripts/build_interim_summary.py")
        .read_text()
    )
    assert "report_link('segmenter-wide-144')" in source
    assert 'href="index.html"' not in source
    assert 'href="report/' not in source
