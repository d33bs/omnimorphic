"""Build the offline development dashboard from measurement JSON, never from hardcoded scores."""

import argparse
import html
import json
from pathlib import Path


def build(root: Path, native_path: Path) -> None:
    native = json.loads(native_path.read_text())
    filtered = json.loads((root / "noise-filtered-baseline.json").read_text())
    audit = json.loads((root / "allocation-v2.json").read_text())
    e0 = native["test"]["methods"]["E0"]
    gain = native["test"]["paired"]["E5_minus_E0"]["mean"]
    cleaned = filtered["test"]["methods"]["E0"]
    clean_gain = filtered["test"]["paired"]["E5_minus_E0"]["mean"]
    bars = "".join(
        f'<li><b>{html.escape(key)}</b><span>{value:.4f}</span><div aria-hidden="true" class="track">'
        f'<i style="width:{max(0, min(value, 1)) * 100:.3f}%"></i></div></li>'
        for key, value in sorted(cleaned["specimen_pq"].items())
    )
    for name in (
        "native-watershed.html",
        "noise-filtered-baseline.html",
        "crop-smoke.html",
    ):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    with (root / "index.html").open("x") as stream:
        stream.write(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Omnimorphic · Development results</title>
<style>
:root{{color-scheme:dark;background:#101820;color:#e5ecec;font:16px/1.55 system-ui}}
body{{margin:0 auto;max-width:58rem;padding:clamp(1rem,5vw,3rem)}}
h1,h2,h3,p{{margin:.5rem 0}}h1{{font-size:clamp(2rem,6vw,3.6rem);line-height:1.08}}
header{{margin-bottom:1.5rem}}section{{background:#17232d;padding:1.1rem;border:1px solid #334551;border-radius:.7rem;margin-top:1rem}}
.muted{{color:#afc1c5}}a{{color:#9ee5da;text-underline-offset:.2em}}.flag{{color:#ffc77f;font-weight:650}}
ul{{padding:0;list-style:none}}li{{margin:.7rem 0}}.bars li{{display:grid;grid-template-columns:3rem 4rem 1fr;align-items:center;gap:.5rem}}
.track{{background:#34434b;height:.65rem;border-radius:1rem}}.track i{{height:100%;display:block;background:#77c9bd;border-radius:1rem}}
</style><main><header><p class="muted">OMNIMORPHIC / DEVELOPMENT CHECKPOINT</p>
<h1>Can the proposals fix the baseline?</h1><p class="flag">Not on these volumes. No scientific test set was opened.</p></header>
<section><h2>Watershed: no usable starting point</h2><p>On M3_005, watershed found {e0["tp"]:,} matched nuclei, {e0["fp"]:,} unmatched predictions and missed {e0["fn"]:,}. Panoptic quality (PQ) was {e0["pq"]:.4f}; using the reference to choose proposals changed it by <b>{gain:+.4f}</b>.</p><p><a href="native-watershed.html">Open the original native-volume comparison</a></p></section>
<section><h2>Noise filtering helped one development series</h2><p>Same filtering settings on three full volumes. Baseline PQ ranges from 0 (none matched) to 1 (perfect); longer is better. Mean PQ was {cleaned["pq"]:.4f}. The oracle still added <b>{clean_gain:+.4f} PQ</b>.</p><ul class="bars">{bars}</ul><p><a href="noise-filtered-baseline.html">Open the noise-filtered comparison</a></p></section>
<section><h2>The split is not locked</h2><p>The archive inventory contains {len(audit["published_frames"]):,} frames over {len(audit["series_allocation"]):,} series IDs. The publication reports 31 distinct embryos. A series ID is not verified as a biological embryo ID. Published archive labels also overlap by series.</p><p><a href="allocation-v2.json">Read the provisional allocation and source receipts</a></p></section>
<section><h2>What this means for the next run</h2><p>Resolve biological embryo identity and test a stronger baseline and broader proposals on development volumes. Recheck oracle headroom before spending GPU time. These measurements are not held-out accuracy or a claim that learned scoring works.</p><p><a href="crop-smoke.html">Open the earlier E0-E5 engineering report</a></p></section>
</main></html>""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--native", required=True, type=Path)
    args = parser.parse_args()
    build(args.root, args.native)


if __name__ == "__main__":
    main()
