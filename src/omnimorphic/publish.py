"""Publish a bounded, dated HTML snapshot of an evaluation or data JSON file.

Large per-candidate lists are truncated with a recorded original count so
the committed snapshot stays small. Each publish overwrites the previous
snapshot for the same slug: the repository keeps the most recent run per
report, not an unbounded history.
"""

import argparse
import hashlib
import html
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .report import write_report


def summarize_for_report(data: Any, *, max_items: int = 200) -> Any:
    """Recursively cap long lists, recording their true length alongside."""
    if isinstance(data, Mapping):
        result = {}
        for key, item in data.items():
            if isinstance(item, list) and len(item) > max_items:
                result[key] = [
                    summarize_for_report(x, max_items=max_items)
                    for x in item[:max_items]
                ]
                result[f"{key}_total_count"] = len(item)
                result[f"{key}_truncated"] = True
            else:
                result[key] = summarize_for_report(item, max_items=max_items)
        return result
    if isinstance(data, list):
        return [summarize_for_report(x, max_items=max_items) for x in data]
    return data


def _git_revision() -> str | None:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if revision.returncode != 0:
        return None
    status = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True
    )
    dirty = status.returncode == 0 and bool(status.stdout.strip())
    return revision.stdout.strip() + ("-dirty" if dirty else "")


def _package_version() -> str | None:
    try:
        return version("omnimorphic")
    except PackageNotFoundError:
        return None


_STYLE = (
    ":root{color-scheme:dark;font-family:system-ui,sans-serif;background:#101820;color:#e5ecec}"
    "body{margin:0;padding:clamp(1rem,4vw,3rem);max-width:1100px;line-height:1.5}"
    "h1,h2{line-height:1.2;font-weight:600}h1{font-size:clamp(1.8rem,4vw,3rem)}h2{margin-top:0}"
    "section{background:#17232d;border:1px solid #334551;border-radius:12px;padding:1.25rem;margin:1.25rem 0}"
    ".muted{color:#afc1c5}pre{white-space:pre-wrap;overflow-wrap:anywhere}"
)


def _metadata_block(metadata: Mapping) -> str:
    shown = {
        k: v for k, v in metadata.items() if k not in ("source_sha256", "source_bytes")
    }
    return f"<pre>{html.escape(json.dumps(shown, indent=2, ensure_ascii=False))}</pre>"


def _data_page(title: str, metadata: Mapping, trimmed: object) -> str:
    body = html.escape(json.dumps(trimmed, indent=2, ensure_ascii=False, default=str))
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head><body><main>"
        f'<header><p class="muted">Published snapshot</p><h1>{html.escape(title)}</h1></header>'
        f"<section><h2>Run metadata</h2>{_metadata_block(metadata)}</section>"
        f"<section><h2>Data</h2><pre>{body}</pre></section>"
        "</main></body></html>"
    )


def _inject_banner(page: str, title: str, metadata: Mapping) -> str:
    banner = (
        "<section><h2>Published snapshot</h2>"
        f"<p>{html.escape(title)} — generated {html.escape(metadata['generated_at'])}, "
        f"git <code>{html.escape(metadata.get('git_revision') or 'unknown')}</code>.</p>"
        f"{_metadata_block(metadata)}</section>"
    )
    marker = "<header>"
    index = page.index(marker)
    return page[:index] + banner + page[index:]


def write_summary_report(
    source: str | Path,
    destination: str | Path,
    *,
    title: str,
    command: Sequence[str],
    config: Mapping,
    max_items: int = 200,
) -> dict:
    """Write a bounded summary.json, report.html, and metadata.json for one slug.

    Overwrites any existing content at ``destination`` so the repository holds
    only the most recent snapshot per slug.
    """
    source = Path(source)
    destination = Path(destination)
    raw = source.read_bytes()
    data = json.loads(raw)
    trimmed = summarize_for_report(data, max_items=max_items)
    test = trimmed.get("test") if isinstance(trimmed, dict) else None
    methods = test.get("methods") if isinstance(test, dict) else None
    is_evaluation = isinstance(methods, dict) and bool(methods)
    metadata = {
        "slug": destination.name,
        "title": title,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_revision": _git_revision(),
        "command": list(command),
        "config": dict(config),
        "source": str(source),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_bytes": len(raw),
        "package_version": _package_version(),
        "python_version": sys.version.split()[0],
        "kind": "evaluation" if is_evaluation else "data",
    }
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    summary_path = destination / "summary.json"
    summary_path.write_text(
        json.dumps(trimmed, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    report_path = destination / "report.html"
    if is_evaluation:
        write_report(summary_path, report_path)
        report_path.write_text(
            _inject_banner(report_path.read_text(encoding="utf-8"), title, metadata),
            encoding="utf-8",
        )
    else:
        report_path.write_text(_data_page(title, metadata, trimmed), encoding="utf-8")
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def build_index(root: str | Path) -> Path:
    """Rewrite reports/index.html from every slug's metadata.json, newest first."""
    root = Path(root)
    entries = [
        json.loads(path.read_text()) for path in sorted(root.glob("*/metadata.json"))
    ]
    entries.sort(key=lambda m: m.get("generated_at", ""), reverse=True)
    rows = "".join(
        f'<li><a href="{html.escape(m["slug"])}/report.html">'
        f"<b>{html.escape(m.get('title', m['slug']))}</b></a>"
        f'<span class="muted"> · {html.escape(m.get("generated_at", ""))} '
        f"· git {html.escape(m.get('git_revision') or 'unknown')}</span></li>"
        for m in entries
    )
    summary_link = (
        '<p><a href="summary.html">Start here: interim summary</a></p>'
        if (root / "summary.html").is_file()
        else ""
    )
    page = (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Omnimorphic reports</title><style>{_STYLE}"
        "ul{list-style:none;padding:0}li{background:#17232d;border:1px solid #334551;"
        "border-radius:10px;padding:1rem;margin:.75rem 0}"
        "a{color:#9ee5da;text-decoration:none;font-size:1.1rem}a:hover{text-decoration:underline}"
        "</style></head><body><main>"
        "<header><h1>Omnimorphic reports</h1>"
        '<p class="muted">Most recent run per report slug. Regenerate with '
        "<code>python -m omnimorphic.publish</code>.</p></header>"
        f"{summary_link}<ul>{rows}</ul></main></body></html>"
    )
    destination = root / "index.html"
    destination.write_text(page, encoding="utf-8")
    return destination


def main() -> None:
    """Run the command line publisher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument(
        "--command", required=True, help="Shell command string for provenance display"
    )
    parser.add_argument("--config", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--max-items", type=int, default=200)
    args = parser.parse_args()
    config = dict(item.partition("=")[::2] for item in args.config)
    write_summary_report(
        args.input,
        args.root / args.slug,
        title=args.title,
        command=[args.command],
        config=config,
        max_items=args.max_items,
    )
    build_index(args.root)


if __name__ == "__main__":
    main()
