"""Write a self-contained HTML summary of an evaluation JSON file."""

import argparse
import hashlib
import html
import json
import math
from pathlib import Path


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _number(value: object, *, signed: bool = False) -> str:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        return "Not available"
    return f"{value:+.6f}" if signed else f"{value:.6f}"


def _rows(methods: dict) -> str:
    result = []
    for name, data in sorted(methods.items()):
        if not isinstance(data, dict):
            continue
        pq = data.get("pq")
        width = (
            max(0, min(100, float(pq) * 100))
            if isinstance(pq, (int, float)) and math.isfinite(pq)
            else 0
        )
        result.append(
            f'<tr><th scope="row">{_escape(name)}</th><td class="value">{_number(pq)}</td>'
            f'<td><div class="track" aria-hidden="true"><span style="width:{width:.4f}%"></span></div></td></tr>'
        )
    return "".join(result)


def _delta_plot(rows):
    if not rows:
        return ""
    scale = max(abs(value) for _, _, value in rows) or 1.0
    bars = []
    for name, specimen, value in rows:
        size = abs(value) / scale * 48
        left = 50 if value >= 0 else 50 - size
        bars.append(
            f"<tr><th>{_escape(name)}</th><td>{_escape(specimen)}</td>"
            f'<td class="value">{_number(value, signed=True)}</td><td><div class="delta" aria-hidden="true">'
            f'<span class="{"negative" if value < 0 else "positive"}" style="left:{left:.3f}%;width:{size:.3f}%"></span></div></td></tr>'
        )
    return "".join(bars)


def _comparison_rows(test: dict) -> str:
    comparisons = test.get("comparisons", test.get("paired", {}))
    rows = []
    if not isinstance(comparisons, dict):
        return ""
    for name, data in sorted(comparisons.items()):
        if not isinstance(data, dict):
            continue
        mean = data.get("mean")
        interval = data.get("bootstrap_95_ci", data.get("ci"))
        ci_text = ""
        if isinstance(interval, (list, tuple)) and len(interval) == 2:
            ci_text = f"; 95% CI {_number(interval[0], signed=True)} to {_number(interval[1], signed=True)}"
        rows.append(
            f'<tr><th scope="row">{_escape(name.replace("_minus_", " - "))}</th><td>{_number(mean, signed=True)}{ci_text}</td></tr>'
        )
    return "".join(rows)


def _details(methods: dict) -> str:
    fields = (
        "tp",
        "fp",
        "fn",
        "count_error",
        "split",
        "merge",
        "delete",
        "grow",
        "erode",
        "volume_error_um3",
        "diameter_error_um",
    )
    rows = []
    for name, method in sorted(methods.items()):
        if not isinstance(method, dict):
            continue
        for image in method.get("images", []):
            if not isinstance(image, dict):
                continue
            cells = "".join(
                f"<td>{_escape(image[key])}</td>"
                if key in image and image[key] is not None
                else "<td>—</td>"
                for key in fields
            )
            rows.append(
                f'<tr><th scope="row">{_escape(name)}</th><td>{_escape(image.get("image_id", "—"))}</td>{cells}</tr>'
            )
    if not rows:
        return ""
    heads = "".join(
        f'<th scope="col">{_escape(field.replace("_", " "))}</th>' for field in fields
    )
    return f'<section><h2>Counts and morphology</h2><p>Per image values from the input. A dash means the field is absent.</p><div class="scroll"><table><thead><tr><th>Method</th><th>Image</th>{heads}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>'


def write_report(input_path: str | Path, output: str | Path) -> None:
    """Read evaluation JSON and write an offline HTML report."""
    source = Path(input_path)
    raw = source.read_bytes()
    data = json.loads(raw)
    test = data.get("test", {})
    methods = test.get("methods", {}) if isinstance(test, dict) else None
    if not isinstance(methods, dict) or not methods:
        raise ValueError("Expected test.methods to be an object")
    comparisons = _comparison_rows(test)
    specimen_rows = []
    for name, method in sorted(methods.items()):
        if isinstance(method, dict):
            for specimen, pq in sorted(method.get("specimen_pq", {}).items()):
                specimen_rows.append(
                    f'<tr><th scope="row">{_escape(name)}</th><td>{_escape(specimen)}</td><td>{_number(pq)}</td></tr>'
                )
    specimen_table = (
        f"<section><h2>Specimen PQ</h2><table><thead><tr><th>Method</th><th>Specimen</th><th>PQ</th></tr></thead><tbody>{''.join(specimen_rows)}</tbody></table></section>"
        if specimen_rows
        else ""
    )
    delta_rows = []
    for first, second in (("E4", "E2"), ("E4", "E0"), ("E5", "E0")):
        left = methods.get(first, {}).get("specimen_pq", {})
        right = methods.get(second, {}).get("specimen_pq", {})
        if isinstance(left, dict) and isinstance(right, dict):
            for specimen in sorted(left.keys() & right.keys()):
                a, b = left[specimen], right[specimen]
                if (
                    isinstance(a, (int, float))
                    and isinstance(b, (int, float))
                    and math.isfinite(a)
                    and math.isfinite(b)
                ):
                    delta_rows.append((f"{first} - {second}", specimen, a - b))
    delta_table = (
        "<section><h2>Paired specimen differences</h2><p>Signed PQ difference for specimens in both methods. Positive means the first method is higher.</p>"
        "<table><thead><tr><th>Comparison</th><th>Specimen</th><th>PQ difference</th><th>Centered at zero</th></tr></thead><tbody>"
        + _delta_plot(delta_rows)
        + "</tbody></table></section>"
        if delta_rows
        else ""
    )
    risk = test.get("risk_coverage")
    risk_text = ""
    if isinstance(risk, list) and risk:
        valid = [
            point
            for point in risk
            if isinstance(point, dict)
            and isinstance(point.get("coverage"), (int, float))
            and isinstance(point.get("error_rate"), (int, float))
        ]
        if valid:
            first, last = valid[0], valid[-1]
            points = " ".join(
                f"{50 + 350 * p['coverage']:.3f},{150 - 120 * p['error_rate']:.3f}"
                for p in valid
                if 0 <= p["coverage"] <= 1 and 0 <= p["error_rate"] <= 1
            )
            chart = f'<svg viewBox="0 0 420 190" role="img" aria-label="Error rate by retained coverage, 0 to 100 percent"><path d="M50 30V150H400" stroke="#9aafba" fill="none"/><text x="3" y="35">100%</text><text x="19" y="153">0%</text><text x="50" y="174">0%</text><text x="360" y="174">100%</text><polyline points="{points}" fill="none" stroke="#77c9bd" stroke-width="3"/></svg>'
            risk_text = f"<section><h2>Risk and coverage</h2><p>{len(valid)} observed points. First: coverage {_number(first['coverage'])}, error rate {_number(first['error_rate'])}. Last: coverage {_number(last['coverage'])}, error rate {_number(last['error_rate'])}.</p>{chart}</section>"
    direction = "No paired comparison is available."
    if comparisons:
        pairs = test.get("comparisons", test.get("paired", {}))
        statements = []
        for name, item in sorted(pairs.items()):
            mean = item.get("mean") if isinstance(item, dict) else None
            if isinstance(mean, (int, float)) and math.isfinite(mean):
                word = "higher" if mean > 0 else "lower" if mean < 0 else "unchanged"
                statements.append(
                    f"{_escape(name.replace('_minus_', ' - '))} is {word} ({_number(mean, signed=True)} PQ)."
                )
        direction = " ".join(statements) or direction
    provenance = dict(data.get("provenance", {}))
    for key in (
        "image_id",
        "specimen_id",
        "shape_zyx",
        "voxel_size_um_zyx",
        "source_receipt",
        "input_sha256",
        "timing_seconds",
        "roi_policy",
    ):
        if key in data:
            provenance[key] = data[key]
    counts = data.get("counts", {})
    edit_text = ""
    if isinstance(counts, dict) and "proposed" in counts:
        proposed, accepted = counts["proposed"], counts["accepted"]
        edit_text = f"<section><h2>Proposals and accepted edits</h2><p>Splits: {proposed['split']:,} proposed, {accepted['split']:,} accepted. Merges: {proposed['merge']:,} proposed, {accepted['merge']:,} accepted.</p></section>"
    note = (
        "Engineering only — development pilot. These numbers are not a held-out accuracy result."
        if data.get("engineering_only") is True
        else "Evaluation run. Check the manifest and provenance before drawing conclusions."
    )
    heading = {
        "native_volume_oracle_pilot": "Native-volume proposal check",
        "native_volume_baseline_probe": "Noise-filtered baseline probe",
    }.get(data.get("kind"), "Method evaluation")
    provenance_text = (
        f"<section><h2>Provenance</h2><pre>{_escape(json.dumps(provenance, indent=2, ensure_ascii=False))}</pre></section>"
        if provenance
        else ""
    )
    title = _escape(source.name)
    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation report · {title}</title>
<style>
:root{{color-scheme:dark;font-family:system-ui,sans-serif;background:#101820;color:#e5ecec}}
body{{margin:0;padding:clamp(1rem,4vw,3rem);max-width:1100px;line-height:1.5}}
h1,h2{{line-height:1.2;font-weight:600}}h1{{font-size:clamp(1.8rem,4vw,3rem)}}h2{{margin-top:0}}svg{{width:100%;max-width:620px;height:auto}}svg text{{fill:#afc1c5}}.delta{{position:relative;height:.8rem;min-width:5rem;background:linear-gradient(to right,#34434b 49.5%,#afc1c5 49.5%,#afc1c5 50.5%,#34434b 50.5%)}}.delta span{{position:absolute;height:100%}}.positive{{background:#77c9bd}}.negative{{background:#e8ae68}}
section,.notice{{background:#17232d;border:1px solid #334551;border-radius:12px;padding:1.25rem;margin:1.25rem 0}}
.notice{{border-left:5px solid #e8ae68}}.muted,caption{{color:#afc1c5}}table{{border-collapse:collapse;width:100%;text-align:left}}
th,td{{border-bottom:1px solid #334551;padding:.55rem;vertical-align:top}}th{{font-weight:600}}.value{{font-variant-numeric:tabular-nums}}
.track{{height:.8rem;background:#34434b;min-width:8rem;border-radius:1rem}}.track span{{display:block;height:100%;background:#77c9bd;border-radius:1rem}}
.scroll{{overflow-x:auto}}pre{{white-space:pre-wrap}}pre,code,td,th{{overflow-wrap:anywhere}}p{{max-width:75ch}}@media(max-width:600px){{th,td{{padding:.35rem;font-size:.9rem}}.track,.delta{{min-width:2rem}}}}
</style></head><body><main>
<header><p class="muted">Evaluation / static report</p><h1>{heading}</h1><p>Input: {title}<br>SHA-256: <code>{hashlib.sha256(raw).hexdigest()}</code></p></header>
<aside class="notice"><strong>{_escape(note)}</strong> E5 is an offline local proposal oracle, not a global theoretical bound and not deployable.</aside>
<section><h2>Conclusion</h2><p>{direction}</p></section>
<section><h2>Method PQ</h2><p>PQ is shown on a 0 to 1 scale. Bar length uses the same scale.</p><table><thead><tr><th>Method</th><th>PQ</th><th>Scale</th></tr></thead><tbody>{_rows(methods)}</tbody></table></section>
{f"<section><h2>Paired differences</h2><p>Signed PQ difference. Positive means the first method is higher. Confidence intervals appear only when supplied.</p><table><thead><tr><th>Comparison</th><th>Mean difference</th></tr></thead><tbody>{comparisons}</tbody></table></section>" if comparisons else ""}
{specimen_table}{delta_table}{_details(methods)}{edit_text}{risk_text}{provenance_text}
</main></body></html>"""
    with Path(output).open("x", encoding="utf-8") as out:
        out.write(content)


def main() -> None:
    """Run the command line report writer."""
    parser = argparse.ArgumentParser(description="Write an offline evaluation report")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    write_report(args.input, args.output)


if __name__ == "__main__":
    main()
