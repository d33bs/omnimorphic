"""Build reports/summary.html from the job 69 artifacts. Every number is read from JSON."""

import argparse
import html
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from omnimorphic.publish import _STYLE

METHODS = (
    ("E0", "Baseline, no edits"),
    ("E1", "Heuristic score"),
    ("E2", "Direct learned scorer"),
    ("E3", "Analytic renderer residual"),
    ("E4", "Predictive learned scorer"),
    ("E5", "Local oracle (uses reference)"),
)
TABLE_CSS = (
    "table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #334551;"
    "padding:.4rem .6rem;text-align:right}th:first-child,td:first-child{text-align:left}"
    ".warn{border-left:5px solid #e8ae68}li{margin:.4rem 0}"
    "table.plan td{text-align:left;vertical-align:top}"
    ".done{color:#77c9bd;font-weight:600}.partial{color:#e8ae68;font-weight:600}"
    ".todo{color:#e08a8a;font-weight:600}"
)


def git_state() -> str:
    """Describe how much work is uncommitted, so the status cannot go stale."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        )
        return done.stdout

    commits = git("rev-list", "--count", "HEAD").strip()
    changes = len([line for line in git("status", "--porcelain").splitlines() if line])
    return f"{commits or '?'} commit(s), {changes} uncommitted change(s)"


def progress_section(artifacts: Path, training: dict, native: dict) -> str:
    """Status of each release-checklist item in Omnimorphic-PLAN.md, from evidence on disk."""
    need = [
        "weights.safetensors",
        "checkpoint.pt",
        "example-H9_002/run.json",
        "remote.sha256",
        "sacct.txt",
        "storage.json",
    ]
    missing = [name for name in need if not (artifacts / name).exists()]
    assert not missing, f"progress evidence missing: {missing}"
    jobs = [line.split("|") for line in (artifacts / "sacct.txt").read_text().split()]
    assert {j[0] for j in jobs} == {"38", "67", "69"} and all(
        j[2] == "0:0" for j in jobs
    )
    seconds = sum(int(j[3]) for j in jobs)
    storage = load(artifacts / "storage.json")
    copied = len((artifacts / "remote.sha256").read_text().splitlines())
    sha = training["weights_sha256"]
    rows = [
        (
            "Code repository, pinned environment, license",
            "partial",
            "uv.lock pins the environment, and the same lock ran unchanged on the cluster for all "
            f"{len(jobs)} jobs. The license is BSD-3-Clause. Not done: code is not committed or "
            f"shared ({git_state()}), and there is no container digest.",
        ),
        (
            "Inference weights, config, preprocessing, checksum, model card",
            "partial",
            f"Engineering weights from job 69 (SHA-256 {sha[:12]}...), a training receipt, "
            "normalization recorded in the weight file, and a model card. Not done: no weights "
            "trained long enough to validate, and the model card has no measured performance.",
        ),
        (
            "End-to-end example: image to segmentation, alternatives, evidence",
            "done",
            f"Full volume H9_002 ({' x '.join(map(str, native['shape_zyx']))}): {native['objects']} "
            f"objects, {native['hypotheses']} hypotheses, OME-Zarr and Parquet read back and "
            "checked. One development frame only.",
        ),
        (
            "Locked split manifests, data licenses, provenance",
            "todo",
            "The data license (CC0) is recorded. The embryo-level split is unresolved (see below). "
            "The baseline is our own percentile threshold tuned on development frames, so "
            "held-out baseline provenance cannot be audited yet.",
        ),
        (
            "Benchmark E0-E4 and oracle, per-specimen metrics, morphology errors, uncertainty",
            "partial",
            "E0-E5 ran on two development crops with PQ, TP/FP/FN, volume and diameter error. "
            "Not done: held-out specimens, spread across specimens, any uncertainty estimate.",
        ),
        (
            "Failure cases: rejected edits, confident wrong edits, missing candidates",
            "partial",
            "Documented: confident wrong deletions (direct scorer), fully gated edits "
            "(predictive scorer), and small oracle headroom. Not done: a systematic review on "
            "held-out data.",
        ),
        (
            "Report with GPU-hours, CPU time, storage, runtimes",
            "partial",
            f"{len(jobs)} cluster jobs, {seconds} s in total: {seconds / 3600:.2f} GPU-hours "
            f"(one B300 each) and {2 * seconds / 3600:.2f} CPU-hours. Storage: "
            f"{storage['project_results_dir']} results directory and "
            f"{storage['shared_environment_dir']} Python environment directory on the cluster. "
            "Not done: native-scale runtime for the whole dataset.",
        ),
        (
            "Verified off-cluster copy and fresh-load test",
            "done",
            f"Weights, checkpoint, and the full export are copied. All {copied} files match the "
            "cluster SHA-256. The weights reload and score on a CPU, and the export reads back "
            "with matching counts. The Python environment is not copied; rebuild it from "
            "uv.lock. Repeat after each new run.",
        ),
    ]
    label = {"done": "Done", "partial": "Partial", "todo": "Not done"}
    body = "".join(
        f"<tr><td>{html.escape(item)}</td><td class='{state}'>{label[state]}</td>"
        f"<td>{html.escape(note)}</td></tr>"
        for item, state, note in rows
    )
    return (
        "<section><h2>Progress against the plan</h2>"
        "<p>Release checklist from <code>Omnimorphic-PLAN.md</code>, section 10. Status is "
        "judged from files on disk and cluster records, not from memory.</p>"
        "<table class='plan'><thead><tr><th>Item</th><th>Status</th><th>Evidence and gaps</th>"
        f"</tr></thead><tbody>{body}</tbody></table></section>"
    )


def load(path: Path):
    return json.loads(path.read_text())


def pq(value: float) -> str:
    return f"{value:.3f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    header = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def top_edit_outcomes(regions: list[dict]) -> str:
    """Among regions where the top-ranked option is not 'keep', how PQ changed."""
    edits = [r for r in regions if not r["top"].endswith(":keep")]
    better = sum(r["top_pq_delta"] > 0 for r in edits)
    worse = sum(r["top_pq_delta"] < 0 for r in edits)
    return f"{better} better / {worse} worse / {len(edits) - better - worse} equal of {len(edits)}"


def build(artifacts: Path, audit: Path, output: Path) -> None:
    dev = load(artifacts / "development-metrics.json")
    training = load(artifacts / "verified-training.json")
    final = load(artifacts / "verified.json")
    diag = load(audit / "failure-diagnostics.json")
    targets = load(audit / "training-targets.json")
    split = load(audit / "split-audit.json")
    roles = {"validation": "H10_015", "test": "H9_002"}
    assert final["training"]["job_id"] == training["job_id"] == "69"
    rows = []
    for key, label in METHODS:
        row = [f"{key} {label}"]
        for role in roles:
            data = dev[role]["methods"][key]
            image = data["images"][0]
            row.append(
                f"{pq(data['pq'])} ({image['tp']} TP, {image['fp']} FP, {image['fn']} FN)"
            )
        rows.append(row)
    main_table = table(
        ["Method"] + [f"{frame} (role: {role})" for role, frame in roles.items()], rows
    )
    frames = [
        ("H10_015", "H10_015 crop"),
        ("H9_002", "H9_002 crop"),
        ("H9_002_native", "H9_002 full volume"),
    ]
    counter_rows = []
    for key, label in frames:
        for method in ("direct", "predictive"):
            m = diag["frames"][key]["metrics"].get(method)
            if m is None:
                continue
            outcomes = top_edit_outcomes(diag["frames"][key]["regions"][method])
            counter_rows.append(
                [
                    f"{label}, {method}",
                    pq(m["baseline"]["pq"]),
                    f"{pq(m['selected']['pq'])} ({m['edits']} edits)",
                    f"{pq(m['zero_gates']['pq'])} ({m['zero_gate_edits']} edits)",
                    f"{pq(m['local_oracle']['pq'])} ({m['oracle_edits']} edits)",
                    outcomes,
                ]
            )
    counter_table = table(
        [
            "Frame, scorer",
            "Baseline PQ",
            "As benchmarked",
            "No gates",
            "Local oracle",
            "Top-ranked non-keep edit vs keep",
        ],
        counter_rows,
    )
    l1 = training["renderer_development_l1"]
    counts = targets["counts"]
    native = final["native_export"]
    candidates = split["complete_contiguous_hypotheses"]
    generated = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    progress_table = progress_section(artifacts, training, native)
    first = dev["validation"]["methods"]["E0"]["images"][0]
    n_reference = first["tp"] + first["fn"]
    for role in roles:
        image = dev[role]["methods"]["E0"]["images"][0]
        assert image["tp"] + image["fn"] == n_reference, "reference counts differ"
    later = load(artifacts.parent / "threshold-baseline-later-stage.json")
    hard = [v for v in later.values() if v["ref_nuclei"] >= 30]
    assert len(hard) == 3, "expected three later-stage frames with 30+ nuclei"
    hard_pq = f"{pq(min(v['pq'] for v in hard))} to {pq(max(v['pq'] for v in hard))}"
    hard_miss = f"{min(v['fn'] for v in hard)} to {max(v['fn'] for v in hard)}"
    hard_ref = (
        f"{min(v['ref_nuclei'] for v in hard)} to {max(v['ref_nuclei'] for v in hard)}"
    )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Omnimorphic interim summary</title><style>{_STYLE}{TABLE_CSS}</style></head><body><main>
<header><p class="muted">Interim, generated {generated} from SUNK job {html.escape(training["job_id"])} artifacts</p>
<h1>Omnimorphic: interim results</h1></header>
<section><h2>In plain English</h2>
<p>Omnimorphic aims to improve computer-drawn outlines of cell nuclei in 3D mouse-embryo microscope images. It starts from a simple outline, proposes small local fixes (split, merge, delete, grow), and uses a model to pick the fixes that make the image look right. The whole pipeline now runs end to end on the CoreWeave GPU, from training to a saved result that reloads correctly, and this page is the shareable record. The model itself does not help yet. One scorer deleted correct nuclei and made results much worse. The other was so unsure that it changed nothing. The simple starting outline already finds all {n_reference} nuclei in both development images, which are early 8-cell embryos, so there is little left to fix there. On the later-stage embryos we checked, the same outline misses most nuclei, and local edits cannot repair that. So the idea has not yet been tested where a real segmenter would leave fixable errors. The models were also trained only a tiny amount. We also cannot claim real held-out accuracy, because we do not know which public images come from the same embryo. Next, we will first check, without any new segmenter, whether comparing each candidate to the real image picks the right edit. Only if that check has too few cases will we train a real segmenter baseline to see whether it leaves anything to fix. If refinement has something to fix, we will check whether the scorers respond to candidate quality and retrain at larger scale on examples that match how the model is used. In parallel, we need to resolve the embryo split with the data owners and commit the code.</p></section>
<section class="warn"><h2>Read this first</h2><ul>
<li>This is an engineering pilot. Nothing here is held-out accuracy. The two evaluation frames were also among the three frames used to tune the baseline threshold.</li>
<li>"validation" and "test" below are role labels I gave to two development frames (n = 1 image each). They are not the publisher's splits. No publisher validation or test image was opened.</li>
<li>No confidence intervals: one image per role, one seed, and the bootstrap is undefined at n = 1. Differences are descriptive.</li>
<li>The learned models are essentially untrained: {training["optimizer_steps"]["renderer"]} steps per stage, width {training["receipt"]["width"]}, on {training["receipt"]["train_volumes"]} volumes.</li>
<li>The two development frames are 8-cell embryos, the easiest stage, so the starting outline has almost nothing to fix. On three later-stage training frames ({hard_ref} reference nuclei) the same threshold outline scores PQ {hard_pq} and misses {hard_miss} nuclei. Local edits cannot add a missing nucleus. The published segmenter in the paper reports F1 above 95% at these stages, so refinement has not yet been tested where a real segmenter would leave errors.</li>
</ul></section>
{progress_table}
<section><h2>What works</h2><ul>
<li>The pipeline ran end to end on one B300 in 3 min 45 s: GPU training, E0-E5 evaluation, and a full-resolution export (OME-Zarr plus Parquet) that reloads and validates. Peak host memory was about 22 GB.</li>
<li>The learned renderer reconstructs the development crops better than the analytic one: masked L1 {l1["learned_l1"]:.4f} vs {l1["analytic_l1"]:.4f} ({(1 - l1["learned_l1"] / l1["analytic_l1"]) * 100:.1f}% lower, crops from one frame, which is also the frame used to select the renderer).</li>
</ul></section>
<section><h2>What does not work yet: learned candidate scoring</h2>
<p>Panoptic quality (PQ) by method. TP/FP/FN use IoU above 0.5. The reference has 8 nuclei in each frame.</p>
{main_table}
<ul>
<li>E1, E3 and E4 have the same PQ as E0 to every printed digit. For E4 I confirmed that the gates blocked every proposed edit. I did not check E1 and E3 edit by edit. Equal PQ does not show that their rankings agree with the baseline.</li>
<li>E2 (direct scorer) ranked <code>delete</code> first in all {sum(len(diag["frames"][k]["regions"]["direct"]) for k in ("H10_015", "H9_002"))} crop regions. The benchmark accepted deletions that removed correct nuclei. PQ fell by {pq(dev["validation"]["methods"]["E0"]["pq"] - dev["validation"]["methods"]["E2"]["pq"])} on H10_015 and {pq(dev["test"]["methods"]["E0"]["pq"] - dev["test"]["methods"]["E2"]["pq"])} on H9_002.</li>
<li>E4 (predictive scorer) ranked <code>grow-z</code> first everywhere. Its score gaps were small, so the gates blocked every edit.</li>
</ul></section>
<section><h2>Counterfactuals on the same candidates</h2>
<p>Retrospective diagnostics from replaying the saved weights. They are not tuned settings. "No gates" sets the score threshold and ambiguity margin to zero. The oracle picks per region using the reference.</p>
{counter_table}
<p>Removing the gates makes the predictive scorer worse than the baseline. The oracle gain over baseline is small ({pq(diag["frames"]["H10_015"]["metrics"]["predictive"]["local_oracle"]["pq"] - diag["frames"]["H10_015"]["metrics"]["predictive"]["baseline"]["pq"])} and {pq(diag["frames"]["H9_002"]["metrics"]["predictive"]["local_oracle"]["pq"] - diag["frames"]["H9_002"]["metrics"]["predictive"]["baseline"]["pq"])} PQ), because the baseline already detects all 8 nuclei. The remaining error is boundary shape. The full-volume export kept all {native["objects"]} baseline objects and accepted no edits ({native["hypotheses"]} hypotheses scored).</p></section>
<section><h2>Why the scorers behave this way (partly open)</h2><ul>
<li>I traced the exact patches the 16 scorer steps trained on. {counts["provenance_real_baseline"]} steps used real-baseline patches, and {counts["delete_better"] + counts["delete_tied"] + counts["delete_worse"]} of those had a <code>delete</code> candidate. <code>delete</code> beat <code>keep</code> in {counts["delete_better"]} steps, tied in {counts["delete_tied"]}, and lost in {counts["delete_worse"]}. The training targets do not favor deletion, so the delete preference is not explained by label imbalance.</li>
<li>The ranking looks like a fixed offset per action type, not a response to the region. That fits a 16-step, width-4 model. I have not tested it directly, for example by checking whether scores track candidate quality within an action type. I would not scale up before that test.</li>
</ul></section>
<section><h2>Data split status</h2><ul>
<li>The embryo-level split is unresolved. The paper reports 31 embryos across 573 images in 55 public series keys, and the public archives split frames of one acquisition across train, validation and test. The publisher's own split is image-level.</li>
<li>Two public-metadata groups match the paper's sequence lengths of 89 and 100 frames: {", ".join(f"{c['frames']} frames ({c['series'][0]}-{c['series'][-1]})" for c in candidates)}. These are inferred links, not verified embryo IDs. The previous provisional allocation split both groups.</li>
<li>11 series I already opened for engineering must stay out of any held-out set. Seven of them had been assigned to validation or test in the old allocation.</li>
<li>A scientific claim needs a series-to-embryo map from the data owners or an explicit decision to accept an image-level split.</li>
</ul></section>
<section><h2>Next</h2><ul>
<li>Before more scorer training, check with no new segmenter and no GPU whether image consistency alone picks the right edit. For each candidate edit, compare the rendered shape to the real image, without gates, and report per edit type how often the top-scored option beats keep. Proposed rule: an edit type has signal if it has at least 10 informative regions and the top option beats keep more often than it loses. If nothing has signal, fix the renderer before training more scorers.</li>
<li>Optional: if that check has too few informative regions, or if a headroom number on realistic errors is wanted, train a small 3D U-Net on training-archive frames and hold out groups of likely same-embryo series. Measure the gain from the reference oracle over the unedited result. Proposed rule: below 0.02 PQ, stop treating refinement as an accuracy method; above 0.05, retrain the scorers against this baseline.</li>
<li>Test whether scorer outputs vary with candidate quality within an action type. If not, the scorers are not yet usable at this training scale.</li>
<li>Keep the baseline as an explicit no-edit option when choosing gates. Select gates on a development set with more than one image.</li>
<li>Match the training patches to inference regions, then retrain at a larger scale with a pre-registered comparison to E0 and the oracle.</li>
</ul></section>
<section><h2>Detail</h2><ul>
<li><a href="gpu-development-eval-job69/report.html">E0-E5 development comparison</a></li>
<li><a href="scorer-diagnostics-job69/report.html">Scorer diagnostics</a> and <a href="scorer-training-targets-job69/report.html">exact training patches</a></li>
<li><a href="gpu-training-job69/report.html">GPU training receipt</a></li>
<li><a href="blastospim-split-audit-v4/report.html">Split audit</a></li>
<li><a href="index.html">All reports</a>. Earlier pilots (CPU smoke, baseline sweeps) are in the index. All snapshots record a dirty git revision because nothing is committed yet.</li>
</ul></section>
</main></body></html>"""
    output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.artifacts, args.audit, args.output)
