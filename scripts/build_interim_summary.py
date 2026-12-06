"""Build reports/summary.html from the job 69 artifacts and the Part 1 run snapshot."""

import argparse
import base64
import html
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from omnimorphic.interactive import combine_layers, viewer_scripts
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
    ".consistency-table{overflow-x:auto}"
    ".consistency-table th,.consistency-table td{text-align:left}"
    ".done{color:#77c9bd;font-weight:600}.partial{color:#e8ae68;font-weight:600}"
    ".todo{color:#e08a8a;font-weight:600}"
    "#vtk-stage{position:relative;height:clamp(300px,55vh,560px);background:#000;border-radius:8px;overflow:hidden}"
    "#vtk-overlay{position:absolute;inset:0;visibility:hidden}"
    "#vtk-status{color:#afc1c5}#vtk-status:empty{display:none}"
    ".figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:1rem}"
    ".figs figure{margin:0}.figs img{width:100%;height:auto}"
    ".controls{min-width:0;margin:0 0 .7rem;padding:0;border:0}"
    ".vtk-options{display:flex;flex-wrap:wrap;gap:.45rem 1rem;margin:.3rem 0 .65rem}"
    ".controls button{background:#223541;color:#e5ecec;border:1px solid #334551;"
    "border-radius:6px;padding:.3rem .7rem;cursor:pointer}"
    ".controls button:hover{border-color:#9ee5da}.figs figcaption{font-size:.9rem;color:#afc1c5;margin-top:.3rem}"
    ".legend ul{list-style:none;padding:0;margin:0}"
    ".sw{display:inline-block;width:1rem;height:1rem;border-radius:3px;margin-right:.5rem;"
    "vertical-align:-.15rem}"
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


def segmenter_section(
    pilot_metrics: Path,
    scorer_metrics: Path,
    cellpose_metrics: Path | None = None,
    delete_weighted_metrics: Path | None = None,
    wide_paths: tuple[Path, ...] | None = None,
    diagnostic_paths: tuple[Path, Path, Path, Path] | None = None,
) -> str:
    """Render the Part 2 pilot and refit-scorer results from saved run JSONs."""
    pilot = load(pilot_metrics)
    scorers = load(scorer_metrics)
    for key in ("groups", "mean_oracle_gain", "headroom", "frames"):
        if key not in pilot:
            raise ValueError("expected the job 90 pilot metrics")
    if not pilot["engineering_only"] or scorers.get("engineering_only") is not True:
        raise ValueError("expected engineering-only Part 2 runs")
    gains = {r["frame"]: r["oracle_gain"] for r in pilot["frames"]}
    assert all(g > 0 for g in gains.values()), "pilot gains are all positive"
    test = scorers["test"]["methods"]
    oracle_rows = [
        [
            r["frame"],
            str(r["baseline"]["objects"]),
            pq(r["baseline"]["pq"]),
            pq(r["oracle"]["pq"]),
            f"{r['oracle_gain']:+.3f}",
            f"{r['baseline']['fp']} false positives, "
            f"{r['baseline']['missed_entirely']} missed, {r['baseline']['merges']} merges",
        ]
        for r in pilot["frames"]
    ]
    scorer_rows = [
        [
            key,
            pq(test[key]["pq"]),
            ", ".join(f"{i['image_id']} {pq(i['pq'])}" for i in test[key]["images"]),
        ]
        for key in ("E0", "E1", "E2", "E3", "E4", "E5")
    ]
    runtime = f"{pilot['runtime']['gpu']} (job 90); benchmark 2 h 10 m (job 102)"
    oracle_mean = pq(pilot["mean_oracle_gain"])
    cellpose = load(cellpose_metrics) if cellpose_metrics else None
    baseline_pq = {r["frame"]: r["baseline"]["pq"] for r in pilot["frames"]}
    groups_note = f"{len(pilot['groups'])} inferred groups, one evaluation frame each"
    return (
        f'<section id="part2"><h2>Part 2: a real segmenter baseline (provisional groups)</h2>'
        "<p>A small 3D U-Net was trained on nine training frames and run on four held-out "
        f"evaluation frames from four inferred embryo groups ({html.escape(groups_note)}). "
        "Groups come from file-metadata similarity, not verified embryos, so this is a "
        "feasibility result. Two runs: the U-Net pilot (job 90), then scorer training on the "
        "same baseline's candidate pools and a full E0-E5 benchmark (jobs 99 and 102). "
        f"Runtime: {html.escape(runtime)}.</p>"
        "<h3>Is there headroom? Reference-guided edits (job 90)</h3>"
        + table(
            ["Frame", "Objects", "Baseline PQ", "Oracle PQ", "Gain", "Baseline errors"],
            oracle_rows,
        )
        + f"<p>Group-weighted mean oracle gain +{oracle_mean} (above the 0.05 'real headroom' "
        "threshold in the plan). The largest gains are on frames where the U-Net found real "
        "nuclei; on the two frames where it found none, the oracle can only clean up fragments "
        "of what was predicted wrong, so the mean gain partly reflects a weak segmenter.</p>"
        "<h3>Do the scorers capture it? (jobs 99 and 102)</h3>"
        + table(["Method", "Test PQ", "Per frame"], scorer_rows)
        + "<ul><li>Gate settings were chosen on one held-out frame used as the benchmark's "
        "validation role; the test role reports the other three frames.</li>"
        "<li>Every tested scorer again scored worse than doing nothing. The selected gates "
        "were maximally permissive (threshold 0), and under them the predictive scorer "
        "accepted edits that removed essentially all nuclei.</li>"
        "<li>The analytic renderer's ranking also fails here in the opposite way from Part 1: "
        "grow, its Part 1 winner, loses against keep in 13 of 13 informative regions on these "
        "candidates.</li>"
        "<li>Conclusion: refinement has measured headroom, but none of the score-based "
        "selection methods tested has been shown to capture any of it. As an accuracy method "
        "it stays unproven; the 16-step scorers were harmful, and the defensible result is "
        "this negative finding plus the quantified headroom.</li></ul>"
        + delete_weighted_note(
            load(delete_weighted_metrics) if delete_weighted_metrics else None
        )
        + wide_note(wide_paths, delete_weighted_metrics, diagnostic_paths)
        + cellpose_note(cellpose, baseline_pq)
        + "<p>Per-image method details: <a href='segmenter-baseline-job90/report.html'>U-Net pilot"
        "</a> and <a href='segmenter-scorers-102/report.html'>scorer refit benchmark</a>.</p>"
        "</section>"
    )


def _diagnostics_from_files(paths: tuple[Path, Path, Path, Path]) -> tuple:
    """Summarize two per-region record files and read each scorer run's step budget."""
    from omnimorphic.diagnostics import summarize

    records9, records51, receipt9, receipt51 = paths
    training = {}
    for key, receipt in (("9", receipt9), ("51", receipt51)):
        data = load(receipt)
        training[key] = (data["steps"], data["train_volumes"])
    return summarize(load(records9)), summarize(load(records51)), training


def wide_note(
    wide_paths: tuple[Path, ...] | None,
    previous_path: Path | None,
    diagnostic_paths: tuple[Path, Path, Path, Path] | None = None,
) -> str:
    if wide_paths is None:
        return ""
    if previous_path is None:
        raise ValueError("the wide-training section needs the earlier benchmark")
    candidates, final, wide, *rest = (load(path) for path in wide_paths)
    diagnostics = (
        _diagnostics_from_files(diagnostic_paths) if diagnostic_paths else None
    )
    return wide_segmenter_section(
        candidates, final, load(previous_path), wide, *rest, diagnostics=diagnostics
    )


def interval_reading(low: float, high: float) -> str:
    """Where a paired interval sits against zero: 'above', 'below' or 'spans'."""
    if low > 0:
        return "above"
    if high < 0:
        return "below"
    return "spans"


def part2_headline(
    oracle_gain: float,
    delete_weighted: dict | None,
    wide: dict | None = None,
    candidates: dict | None = None,
    all_frames: dict | None = None,
) -> str:
    """The plain-English Part 2 paragraph for the top of the page."""
    text = _part2_headline(oracle_gain, delete_weighted)
    if wide is None:
        return text
    if delete_weighted is None or candidates is None:
        raise ValueError(
            "the wide-training headline needs the earlier run and the sweep"
        )
    test = wide["test"]
    low, high = test["paired"]["E4_minus_E0"]["bootstrap_95_ci"]
    count = len(test["methods"]["E0"]["images"])
    ending = {
        "spans": (
            "That interval includes zero, so the result is not distinguishable from no "
            "change."
        ),
        "above": (
            "That interval is above zero, but these are provisional groups, so this is "
            "not a held-out result."
        ),
        "below": "That interval is below zero: the scorer is worse than doing nothing.",
    }[interval_reading(low, high)]
    more = ""
    if all_frames is not None:
        every = all_frames["test"]
        more = (
            " Retraining the scorers on all 51 training frames instead of 9, at the "
            "same 2,000 steps, made no difference: the predictive scorer scored "
            f"{pq(every['methods']['E4']['pq'])}, no better than the unedited baseline. "
            "That is about this step budget (each frame was seen about six times less "
            "often), not proof that more data cannot help."
        )
    return text + (
        " The weak U-Net turned out to be the larger problem. Retrained on "
        f"{WIDE_LABELS.get(candidates['best'], ('', '?'))[1]} volumes instead of 9 "
        "(a setting chosen on separate validation frames), it "
        "raised the unedited baseline from "
        f"{pq(delete_weighted['test']['methods']['E0']['pq'])} to "
        f"{pq(test['methods']['E0']['pq'])} on the same {count} test frames. With "
        "scorers retrained against it, the predictive scorer scored "
        f"{pq(test['methods']['E4']['pq'])} against {pq(test['methods']['E0']['pq'])} "
        f"for the unedited baseline (paired 95% interval [{low:+.3f}, {high:+.3f}]). "
        f"{ending}" + more
    )


def _part2_headline(oracle_gain: float, delete_weighted: dict | None) -> str:
    lead = (
        'The <a href="#part2">Part 2 pilot</a> answered the remaining question with two '
        "runs. A 3D U-Net we trained left real errors for refinement on three of four "
        "held-out test frames, and reference-guided edits captured some of them "
        f"(mean oracle gain {pq(oracle_gain)}). "
    )
    if delete_weighted is None:
        return lead + (
            "But when the scorers were retrained against this baseline and benchmarked "
            "again, all of them still scored worse than the unedited baseline. Refinement "
            "therefore has measured headroom but no working scorer to capture it."
        )
    test = delete_weighted["test"]
    low, high = test["paired"]["E4_minus_E0"]["bootstrap_95_ci"]
    count = len(test["methods"]["E0"]["images"])
    reading = interval_reading(low, high)
    ending = {
        "spans": (
            "That interval includes zero, so the result is not distinguishable from no "
            "change. Refinement therefore has measured headroom but no scorer shown to "
            "capture it."
        ),
        "above": (
            f"That interval is above zero on these {count} test frames, but they come from "
            "provisional groups, so this is not a held-out result. Refinement has "
            "measured headroom, and one scorer that beat doing nothing on this small test."
        ),
        "below": (
            "That interval is below zero. Refinement therefore has measured headroom but "
            "no scorer that captures it."
        ),
    }[reading]
    return lead + (
        "The scorers were retrained twice. After a first retrain of 16 steps, all of "
        "them scored worse than the unedited baseline. A longer, delete-weighted retrain "
        "(2,000 steps) stopped the predictive scorer from deleting nearly everything: it "
        f"scored {pq(test['methods']['E4']['pq'])} against "
        f"{pq(test['methods']['E0']['pq'])} for the unedited baseline, with a paired 95% "
        f"interval of [{low:+.3f}, {high:+.3f}] over {count} test frames. {ending}"
    )


def delete_weighted_note(metrics: dict | None) -> str:
    """A second scorer table for the longer delete-weighted retrain, if present."""
    if metrics is None:
        return ""
    if metrics.get("engineering_only") is not True:
        raise ValueError("expected an engineering-only delete-weighted run")
    test = metrics["test"]
    methods = test["methods"]
    paired = test["paired"]["E4_minus_E0"]
    low, high = paired["bootstrap_95_ci"]
    frames = methods["E0"]["images"]
    count = len(frames)
    unmatched = sum(1 for frame in frames if frame["tp"] == 0)
    reading = interval_reading(low, high)
    if reading == "above":
        verdict = (
            f"The interval excludes zero: on these {count} test frames the predictive "
            "scorer beats doing nothing (engineering-only, provisional groups, so not "
            "a held-out claim)."
        )
    elif reading == "below":
        verdict = "The interval excludes zero: the predictive scorer is worse than doing nothing."
    else:
        verdict = (
            "The interval includes zero, so this run does not separate the predictive scorer "
            "from doing nothing; it has not been shown to beat doing nothing."
        )
    rows = [
        [
            name,
            pq(methods[key]["pq"]),
            ", ".join(f"{i['image_id']} {pq(i['pq'])}" for i in methods[key]["images"]),
        ]
        for name, key in (
            ("E0 unedited baseline", "E0"),
            ("E2 direct scorer", "E2"),
            ("E4 predictive scorer", "E4"),
            ("E5 reference oracle", "E5"),
        )
    ]
    return (
        "<h3>Does longer, delete-weighted training help? (jobs 110 and 138)</h3>"
        "<p>The scorers were retrained for 2,000 steps (instead of 16) with candidate pairs "
        "that involve a delete weighted 4 times in the ranking loss. The benchmark then ran "
        f"on {count} test frames, one per inferred group. The first delete-weighted benchmark "
        "(job 122) used three; three more came from groups that were still unused. The "
        "validation frame and gate settings did not change.</p>"
        + table(["Method", "Mean test PQ", "Per frame"], rows)
        + f"<p>Predictive minus unedited baseline: {paired['mean']:+.3f} mean PQ "
        f"(95% bootstrap interval [{low:+.3f}, {high:+.3f}] over {count} test frames). "
        f"{verdict} The U-Net matched no reference nucleus on {unmatched} of {count} test "
        "frames, and local edits cannot add a missing nucleus, so no scorer could improve "
        "those frames. Unlike the 16-step predictive scorer, the delete-weighted one no "
        "longer removes essentially every object. See the "
        "<a href='segmenter-scorers-138/report.html'>delete-weighted benchmark</a>.</p>"
    )


def _per_frame(metrics: dict, key: str) -> dict[str, float]:
    return {i["image_id"]: i["pq"] for i in metrics["test"]["methods"][key]["images"]}


WIDE_LABELS = {
    "a9-s500": ("9 volumes, 500 steps (reference)", "9"),
    "w-s500": ("51 volumes, 500 steps", "51"),
    "w-s2000": ("51 volumes, 2000 steps", "51"),
    "w-s6000": ("51 volumes, 6000 steps", "51"),
}


def _all_frames_note(wide: dict, all_frames: dict, diagnosed: bool = False) -> str:
    """The scorers retrained on all 51 training frames, against the 9-frame ones."""
    count = len(all_frames["test"]["methods"]["E0"]["images"])
    e0 = _per_frame(all_frames, "E0")
    e4 = _per_frame(all_frames, "E4")
    same = sum(abs(e4[f] - e0[f]) < 0.0005 for f in e0)
    paired = all_frames["test"]["paired"]["E4_minus_E0"]
    low, high = paired["bootstrap_95_ci"]
    methods = all_frames["test"]["methods"]
    nine = wide["test"]["paired"]["E4_minus_E0"]["mean"]
    return (
        "<p>The scorers had only seen 9 training frames, so the same recipe (2,000 steps, "
        "delete weight 4) was run again on all 51 training frames (job 165; the loader "
        "holds every volume in memory, so this needed about 245 GB). Nothing else "
        f"changed. Mean test PQ: unedited baseline {pq(methods['E0']['pq'])}, direct "
        f"scorer {pq(methods['E2']['pq'])}, predictive scorer {pq(methods['E4']['pq'])}, "
        f"reference oracle {pq(methods['E5']['pq'])}. Predictive minus unedited baseline: "
        f"{paired['mean']:+.3f} (95% bootstrap interval [{low:+.3f}, {high:+.3f}] over "
        f"{count} test frames). The predictive scorer's PQ is identical to the unedited "
        f"baseline on {same} of {count} test frames, and it is not better on any. The "
        f"{nine:+.3f} seen with 9 frames did not hold up. "
        + (
            "At the same 2,000 steps, more scorer training frames did not help; it made "
            "the direct scorer harmless instead of harmful, and left both scorers about "
            "equal to doing nothing. The next paragraph shows what they accepted. "
            if diagnosed
            else "More scorer training data did not help here; it made the direct scorer "
            "harmless instead of harmful, and left both scorers about equal to doing "
            "nothing. The metrics do not record how many edits each scorer accepted, so "
            "I have not confirmed that they accept almost none. Whether that is the "
            "cause is untested. "
        )
        + "</p>"
    )


MIN_POSITIVES = 5


def _diagnostics_note(nine: dict, fifty_one: dict, training: dict) -> str:
    """What each scorer accepted on the test regions, and how well it ranked."""
    test9, test51 = nine["test"], fifty_one["test"]
    rows = []
    for label, test in (("9 frames", test9), ("51 frames", test51)):
        for key, name in (("E2", "direct"), ("E4", "predictive")):
            d = test["methods"][key]
            rows.append(
                [
                    f"{name}, trained on {label}",
                    str(sum(d["accepted"].values())),
                    ", ".join(f"{n} {a}" for a, n in d["accepted"].items()) or "none",
                    str(d["accepted_improved"]),
                    str(d["accepted_worse"]),
                    str(d["accepted_neutral"]),
                    f"{d['ranking']['auroc']:.3f}",
                ]
            )
    oracle = test9["methods"]["E5"]
    rows.append(
        [
            "reference oracle",
            str(sum(oracle["accepted"].values())),
            ", ".join(f"{n} {a}" for a, n in oracle["accepted"].items()),
            str(oracle["accepted_improved"]),
            str(oracle["accepted_worse"]),
            str(oracle["accepted_neutral"]),
            "1.000",
        ]
    )
    opportunity = test9["opportunities"]
    mix = ", ".join(f"{n} {a}" for a, n in opportunity["best_action"].items())

    def by_action(test: dict) -> str:
        parts = test["methods"]["E4"]["ranking"]["by_action"]
        return ", ".join(
            f"{a} {v['auroc']:.2f}"
            for a, v in parts.items()
            if v["auroc"] is not None and v["truly_better"] >= MIN_POSITIVES
        )

    left_out = sorted(
        {
            a
            for test in (test9, test51)
            for a, v in test["methods"]["E4"]["ranking"]["by_action"].items()
            if v["truly_better"] < MIN_POSITIVES
        }
    )
    left_out_note = (
        f" {' and '.join(left_out).capitalize()} are left out: fewer than "
        f"{MIN_POSITIVES} truly better candidates each, too few for an AUROC."
        if left_out
        else ""
    )

    steps9, volumes9 = training["9"]
    steps51, volumes51 = training["51"]
    per9, per51 = round(steps9 / volumes9), round(steps51 / volumes51)
    return (
        "<p>What the scorers actually did, from a rerun of the same benchmark that "
        "reproduced the published scores exactly and recorded every candidate "
        f"(job 167). Of the {test9['regions']} test regions, {opportunity['regions_with_a_better_candidate']} "
        f"have a candidate that truly beats the baseline there (best edits: {mix}). "
        "The table counts edits each scorer accepted, and whether each one raised or "
        "lowered the local score of its region against the reference. The AUROC asks "
        "whether the score gap to the keep option ranks truly better candidates "
        "above worse ones; 0.5 is chance.</p>"
        + table(
            [
                "Scorer",
                "Edits accepted",
                "By action",
                "Improved",
                "Worse",
                "Neutral",
                "AUROC (all candidates)",
            ],
            rows,
        )
        + "<p>The 9-frame predictive scorer took 23 deletes and most of them helped, "
        "but that is a quarter of what the oracle takes. The 9-frame direct scorer "
        "took many more edits with about as many harmful as helpful, which is the "
        "collapse seen in the PQ. The 51-frame scorers accept almost nothing useful. "
        "Pooled over all candidates, every learned scorer ranks near chance. Within "
        "one action type there is some signal, which the pooled number hides. The "
        f"51-frame predictive scorer's AUROC by action is {by_action(test51)}; the "
        f"9-frame one is {by_action(test9)}.{left_out_note} A possible reason is that scores are not "
        "calibrated across action types, so one shared gate cannot use them. Separate "
        "gates per action type are not tested: the validation set has too few regions "
        "to tune them without peeking at the test frames. For the 51-frame scorers the "
        "largest score gap to keep is close to the abstain margins "
        f"({test51['methods']['E2']['ranking']['largest_gap_to_keep']:.3f} for the "
        f"direct scorer, {test51['methods']['E4']['ranking']['largest_gap_to_keep']:.3f} "
        "for the predictive scorer, against margins of 0.05 and 0.1), so the gates "
        "reject nearly every edit.</p>"
        f"<p>One confound: both scorer runs used {steps9:,} steps, which is {per9} steps "
        f"per training volume with 9 frames but only {per51} steps per training volume "
        "with 51. The 51-frame scorers may have been undertrained, so the null result "
        "is about this step budget, not about more data in general. Training them for "
        "about as many steps per volume (roughly 11,000 steps) is untested.</p>"
    )


def wide_segmenter_section(
    candidates: dict,
    final: dict,
    previous: dict,
    wide: dict,
    all_frames: dict | None = None,
    diagnostics: tuple[dict, dict, dict] | None = None,
) -> str:
    """Render the wide-training U-Net result (jobs 140 to 148) from saved run JSONs."""
    if not candidates["proceed"]:
        raise ValueError("the pre-set rule was not met; this section assumes it was")
    for run in (final, previous, wide):
        if run.get("engineering_only") is not True:
            raise ValueError("expected engineering-only runs")
    old, new = _per_frame(previous, "E0"), _per_frame(wide, "E0")
    if set(old) != set(new):
        raise ValueError("the two benchmarks must score the same test frames")
    frames = sorted(new)
    count = len(frames)
    mean_old, mean_new = (sum(v[f] for f in frames) / count for v in (old, new))
    improved = sum(new[f] > old[f] for f in frames)
    setting_rows = [
        [
            WIDE_LABELS.get(label, (label, "?"))[0],
            pq(entry["mean_pq"]),
            pq(entry["mean_oracle_pq"]),
        ]
        for label, entry in candidates["candidates"].items()
    ]
    frame_rows = [[f, pq(old[f]), pq(new[f])] for f in frames]
    methods = wide["test"]["methods"]
    scorer_rows = [
        [
            name,
            pq(previous["test"]["methods"][key]["pq"]),
            pq(methods[key]["pq"]),
            ", ".join(f"{i['image_id']} {pq(i['pq'])}" for i in methods[key]["images"]),
        ]
        for name, key in (
            ("E0 unedited baseline", "E0"),
            ("E2 direct scorer", "E2"),
            ("E4 predictive scorer", "E4"),
            ("E5 reference oracle", "E5"),
        )
    ]
    paired = wide["test"]["paired"]["E4_minus_E0"]
    low, high = paired["bootstrap_95_ci"]
    reading = interval_reading(low, high)
    verdict = {
        "spans": (
            "The interval includes zero, so the result is not distinguishable from no "
            "change; the predictive scorer has not been shown to beat doing nothing."
        ),
        "above": (
            f"The interval excludes zero: the predictive scorer beats doing nothing on "
            f"these {count} test frames (engineering-only, provisional groups, so not a "
            "held-out claim)."
        ),
        "below": "The interval excludes zero: the predictive scorer is worse than doing nothing.",
    }[reading]
    run_scores = {r["frame"]: r["baseline"]["pq"] for r in final["frames"]}
    differ = [f for f in frames if abs(run_scores[f] - new[f]) > 0.005]
    agree = count - len(differ)
    if differ:
        gap = (
            "The segmenter run and the scorer benchmark score the same masks separately. "
            + " ".join(
                f"They disagree on {f}: {pq(run_scores[f])} against {pq(new[f])}."
                for f in differ
            )
            + f" The other {agree} frames agree to within 0.005. The difference is not "
            "explained. The tables use the benchmark's numbers throughout."
        )
    else:
        gap = (
            "The segmenter run and the scorer benchmark score the same masks "
            "separately, and agree to within 0.005 on every test frame."
        )
    e4, e0 = methods["E4"]["pq"], methods["E0"]["pq"]
    return (
        "<h3>Does a better base segmenter change the picture? (jobs 140 to 148)</h3>"
        "<p>The earlier results suggested that the weak U-Net, trained on 9 frames, was the "
        "bottleneck. The U-Net was retrained on 51 volumes: the original 9 plus 42 new "
        "frames, two per series from groups that are not test groups. Two extra groups "
        "were held back as validation. The rule for moving on was chosen before any "
        f"result: the best setting must beat the reference by {candidates['margin']:.2f} "
        "mean PQ on the validation frames only.</p>"
        + table(["Setting", "Mean validation PQ", "Mean oracle PQ"], setting_rows)
        + f"<p>The rule picked {candidates['best_steps']} steps (gain "
        f"{candidates['gain']:+.3f}). It was the largest setting tried, so longer than "
        f"{candidates['best_steps']} steps is untested. The test frames were scored "
        "once, after the setting was chosen.</p>"
        + table(["Test frame", "9-volume U-Net PQ", "51-volume U-Net PQ"], frame_rows)
        + f"<p>Mean baseline PQ on the {count} test frames rose from {pq(mean_old)} to "
        f"{pq(mean_new)}, and {improved} of {count} frames improved. {html.escape(gap)}</p>"
        "<p>The scorers were then retrained on the new U-Net's baselines, using the same "
        "recipe as before (2,000 steps, delete weight 4).</p>"
        + table(
            [
                "Method",
                "Mean test PQ, 9-volume U-Net",
                "Mean test PQ, 51-volume U-Net",
                "Per frame",
            ],
            scorer_rows,
        )
        + f"<p>Predictive minus unedited baseline: {paired['mean']:+.3f} mean PQ "
        f"({pq(e4)} against {pq(e0)}; 95% bootstrap interval [{low:+.3f}, {high:+.3f}] "
        f"over {count} test frames). {verdict} The reference oracle reaches "
        f"{pq(methods['E5']['pq'])}, so refinement has real headroom, but the learned "
        "scorers capture almost none of it. The direct scorer is still worse than doing "
        "nothing.</p>"
        + (
            _all_frames_note(wide, all_frames, diagnostics is not None)
            if all_frames is not None
            else ""
        )
        + (_diagnostics_note(*diagnostics) if diagnostics is not None else "")
        + "<p>Limits: "
        + (
            "the first scorer run used 9 training frames because training on all of them "
            "ran out of memory at a 192 GB request; the second used all 51. "
            if all_frames is not None
            else "the scorers were trained on 9 training frames, not 51, because "
            "training on all of them ran out of memory (the loader holds every training "
            "volume at full resolution); more scorer training data is untested. "
        )
        + "This is "
        f"engineering-only: the groups are inferred, not verified embryos, and {count} "
        "test frames is a small set. See the "
        "<a href='segmenter-wide-144/report.html'>wide U-Net run</a> and the "
        "<a href='segmenter-wide-148/report.html'>scorer benchmark</a>"
        + (
            ", and the <a href='segmenter-wide-165/report.html'>51-frame scorer "
            "benchmark</a>"
            if all_frames is not None
            else ""
        )
        + ".</p>"
    )


def cellpose_note(cellpose: dict | None, baseline_pq: dict[str, float]) -> str:
    """A short paragraph for the optional pretrained Cellpose comparison."""
    if not cellpose or not cellpose.get("metrics", {}).get("pq"):
        return ""
    metrics = cellpose["metrics"]
    return (
        "<p><b>Pretrained comparison (untuned):</b> Cellpose 4 (cpsam, 3D) on the same "
        f"frame {html.escape(str(cellpose['frame']))} scored PQ {pq(metrics['pq'])} with "
        f"{metrics['fp']} false positives and {metrics['fn']} misses against "
        f"{cellpose['reference_nuclei']} reference nuclei, below the U-Net baseline's "
        f"{pq(baseline_pq[cellpose['frame']])} on that frame. Lower bound, single config. "
        "See the <a href='cellpose-cp4-112/report.html'>Cellpose snapshot</a>.</p>"
    )


def top_edit_outcomes(regions: list[dict]) -> str:
    """Among regions where the top-ranked option is not 'keep', how PQ changed."""
    edits = [r for r in regions if not r["top"].endswith(":keep")]
    better = sum(r["top_pq_delta"] > 0 for r in edits)
    worse = sum(r["top_pq_delta"] < 0 for r in edits)
    return f"{better} better / {worse} worse / {len(edits) - better - worse} equal of {len(edits)}"


def image_consistency_section(snapshot: Path) -> str:
    """Render the recorded Part 1 comparisons without re-running the scorer."""
    run = load(snapshot)
    if run["kind"] != "image_consistency_check" or not (
        run["engineering_only"] and not run["held_out"]
    ):
        raise ValueError("expected the engineering-only image consistency run")

    default, fitted = (
        run["renderers"][key]["summaries"] for key in ("default", "fit_to_baseline")
    )
    main, fit = default["0.01"], fitted["0.01"]
    all_regions = main["all"]
    development = [f for f in run["frames"] if f["group"] == "development"]
    # The run's legacy group key covers extra archive frames of mixed stages.
    archive = [f for f in run["frames"] if f["group"] == "later_stage"]
    fewest = min(archive, key=lambda f: f["reference_nuclei"])

    def outcomes(result: dict) -> str:
        return " / ".join(str(result[key]) for key in ("beats", "ties", "loses"))

    statuses = {"signal": "Pass", "no_signal": "No pass", "underpowered": "Too few"}
    rows = [
        [
            label,
            action,
            str(result["informative"]),
            str(result["kept"]),
            outcomes(result),
            f"{result['mean_gain']:+.3f}",
            f"{result['chance_gain']:+.3f}",
            statuses[result["status"]],
        ]
        for label, group in (("Default", main), ("Per-image fit", fit))
        for action, result in group["all"]["by_action"].items()
    ]
    action_table = table(
        [
            "Renderer",
            "Edit type",
            "Informative",
            "Kept",
            "Better / tied / worse",
            "Mean local ΔPQ",
            "Random edit ΔPQ",
            "Rule",
        ],
        rows,
    )
    ranks = all_regions["rank_correlation"]
    fitted_ranks = fit["all"]["rank_correlation"]
    split = fit["later_stage"]["by_action"]["split"]
    tighter = [r["0.001"]["all"]["by_action"] for r in (default, fitted)]

    return f"""<section id="image-consistency"><h2>Part 1: can image consistency rank local edits?</h2>
<p>The CPU check used {len(development)} development frames and {len(archive)} additional training-archive frames. The extra frames span stages: <code>{html.escape(fewest["frame"])}</code> has {fewest["reference_nuclei"]} reference nuclei. We used the same fixed threshold settings on all frames. The run scored {all_regions["regions"]:,} regions and {all_regions["candidates"]:,} candidates (including keep) per renderer.</p>
<p>In each region, the analytic renderer drew each candidate mask as an image. The smallest mean absolute intensity error ranked first, with no gates. We compared the existing default with foreground and background intensities fit separately to each image and its baseline mask. Reference labels measured local panoptic quality (PQ) only. They did not fit the renderer or select edits.</p>
<p>For each edit type, only those edits and the unedited mask (keep) competed. A region was informative if the PQ range exceeded {all_regions["tolerance"]:g}. The rule required at least {all_regions["min_informative"]} informative regions and more wins than losses. The better/tied/worse counts exclude picks of keep. Mean local ΔPQ includes keep as zero and compares each pick to the unedited mask.</p>
<div class="consistency-table" role="region" aria-label="Local edit results" tabindex="0">{action_table}</div>
<p><b>Grow was the only pooled pass, but the rule is weak.</b> Random grow would also pass: a uniformly chosen grow candidate, without keep, beats keep more often than it loses in expectation. Both renderers selected grow in every informative grow region. They had larger mean local PQ gains than random grow, but this is not a statistical test.</p>
<p>The default and per-image fit gave {outcomes(main["development"]["by_action"]["grow"])} and {outcomes(fit["development"]["by_action"]["grow"])} grow outcomes on development frames. On the extra archive frames, the counts were {outcomes(main["later_stage"]["by_action"]["grow"])} and {outcomes(fit["later_stage"]["by_action"]["grow"])}, respectively. Fitted split passed in that subset only, from {split["edit_chosen"]} selected edit among {split["informative"]} informative regions. At a {default["0.001"]["all"]["tolerance"]:g} PQ tolerance, pooled grow stayed ahead ({outcomes(tighter[0]["grow"])} default, {outcomes(tighter[1]["grow"])} fit). Merge still had too few regions ({tighter[0]["merge"]["informative"]}).</p>
<p>Median within-region Spearman rank correlation was {ranks["median"]:.3f} (default) and {fitted_ranks["median"]:.3f} (fit) across {ranks["regions"]} regions with enough variation to rank. These are local rankings, not whole-volume improvement. The check did not apply the edits together. The counts are regions, not independent embryos, and the frames were not held out.</p>
<p><a href="image-consistency.json">Part 1 run data (JSON)</a>: frame counts, baseline settings, both tolerances and the full per-group results.</p></section>"""


def figure_section(figures: Path) -> str:
    """Embed registered raw, mask and diff layers in one self-contained viewer."""
    spec = load(figures / "diff-figure.json")
    colors = spec["colors"]

    def swatch(name: str, label: str) -> str:
        r, g, b = colors[name]
        return (
            f'<li><span class="sw" style="background:rgb({r},{g},{b})"></span>'
            f"{html.escape(label)}</li>"
        )

    cells = []
    checks = []
    notes = []
    scenes = {}
    for panel in spec["panels"]:
        stem = Path(panel["file"]).stem
        encoded = base64.b64encode((figures / panel["file"]).read_bytes()).decode()
        scenes[stem] = (figures / panel["scene"]).read_text().strip()
        diff = panel.get("diff")
        if diff is None:
            note = (
                f"{panel['objects']} objects"
                if "objects" in panel
                else "intensity only"
            )
        else:
            if diff["changed"] == 0:
                change = "no edits, identical to the initial mask"
            else:
                parts = [
                    f"{diff[key]:,} voxels {verb}"
                    for key, verb in (
                        ("removed", "removed"),
                        ("added", "added"),
                        ("relabelled", "relabelled"),
                    )
                    if diff[key]
                ]
                change = ", ".join(parts)
            note = (
                f"{change}; objects {diff['objects_before']} → {diff['objects_after']}; "
                f"PQ {pq(panel['pq'])} (initial {pq(spec['initial_pq'])})"
            )
        title = html.escape(panel["title"])
        note = html.escape(note)
        checked = " checked" if stem in ("raw", "initial") else ""
        checks.append(
            f'<label><input type="checkbox" data-vtk-layer="{html.escape(stem)}"{checked}> {title}</label>'
        )
        notes.append(f"<li><b>{title}:</b> {note}</li>")
        cells.append(
            f'<figure><img alt="{title}: {note}" src="data:image/png;base64,{encoded}">'
            f"<figcaption><b>{title}</b><br>{note}</figcaption></figure>"
        )
    legend = "".join(
        (
            swatch("initial", "Initial mask (green)"),
            swatch("unchanged", "Unchanged by the model (dim gray, see-through)"),
            swatch("removed", "Removed by the model (neon red)"),
            swatch("added", "Added by the model (neon cyan)"),
            swatch("relabelled", "Relabelled: split or merged (neon orange)"),
        )
    )
    controls = (
        '<fieldset class="controls" id="vtk-controls" disabled>'
        "<legend><b>Layers to show together</b></legend>"
        f'<div class="vtk-options">{"".join(checks)}</div><div class="vtk-options">'
        '<button type="button" data-vtk-zoom="in">Zoom in (+)</button>'
        '<button type="button" data-vtk-zoom="out">Zoom out (&minus;)</button>'
        '<button type="button" data-vtk-zoom="reset">Reset view</button>'
        '<button type="button" data-vtk-view="oblique">Oblique view</button>'
        '<button type="button" data-vtk-view="top">Top-down view</button></div></fieldset>'
    )
    viewer = (figures / spec["viewer"]).read_text()
    # Trim trailing whitespace only on standalone comments in the inlined viewer.
    viewer = re.sub(r"(?m)^([ \t]*//[^\n]*?)[ \t]+$", r"\1", viewer)
    scripts = viewer_scripts(viewer, combine_layers(scenes))
    z, y, x = spec["spacing_zyx_um"]
    reduction = f"{spec['mesh_reduction'] * 100:.0f}%"
    return (
        "<section><h2>What the model changes: 3D view</h2>"
        f"<p>One development crop, {html.escape(spec['frame'])} (not held-out), drawn to physical "
        f"scale ({z:g} by {y:g} by {x:g} µm per voxel, z first). Check any layers to overlay them in the same box. "
        "Drag to rotate. Scroll the mouse wheel while over the view to zoom in or out "
        "(outside the view, the wheel scrolls the page as usual); "
        "overlaid surfaces are more transparent so more layers can show through. "
        "View one diff at a time to read its colors on their own. "
        "The raw image is lightly smoothed and drawn "
        "as two intensity surfaces, with levels chosen from the image, not the masks. "
        "Each diff compares the initial mask with one model result, not with the other diffs. "
        "To keep this page small, "
        f"{reduction} of the surface triangles were removed, so shapes are slightly smoother "
        "than the voxel masks. The voxel counts and PQ values come from the full masks.</p>"
        f'{controls}<p id="vtk-status" role="status">Loading 3D layers…</p>'
        '<div id="vtk-stage"><div id="vtk-overlay"></div></div>'
        f'<div class="legend"><ul>{legend}</ul></div>'
        f"<details><summary>What each layer shows</summary><ul>{''.join(notes)}</ul></details>"
        '<details id="vtk-stills" open><summary>Still images of each layer</summary>'
        f'<div class="figs">{"".join(cells)}</div></details>{scripts}</section>'
    )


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
    figure_html = figure_section(output.parent / "figures")
    consistency_html = image_consistency_section(
        output.with_name("image-consistency.json")
    )
    part2_html = segmenter_section(
        artifacts.parent / "segmenter-baseline-job90" / "pilot" / "metrics.json",
        artifacts.parent / "segmenter-scorers-102" / "scorer-metrics.json",
        artifacts.parent / "cellpose-job-112" / "metrics.json",
        artifacts.parent / "segmenter-scorers-138" / "scorer-metrics.json",
        wide_paths=(
            artifacts.parent
            / "segmenter-wide-144"
            / "candidates"
            / "candidates-summary.json",
            artifacts.parent
            / "segmenter-wide-144"
            / "final"
            / "final"
            / "metrics.json",
            artifacts.parent / "segmenter-wide-148" / "scorer-metrics.json",
            artifacts.parent / "segmenter-wide-165" / "scorer-metrics.json",
        ),
        diagnostic_paths=(
            artifacts.parent / "segmenter-wide-167" / "records-scorers-9.json",
            artifacts.parent / "segmenter-wide-167" / "records-scorers-51.json",
            artifacts.parent
            / "segmenter-wide-148"
            / "scorers.safetensors.training.json",
            artifacts.parent
            / "segmenter-wide-165"
            / "scorers.safetensors.training.json",
        ),
    )
    part2_gain = load(
        artifacts.parent / "segmenter-baseline-job90" / "pilot" / "metrics.json"
    )["mean_oracle_gain"]
    part2_headline_html = part2_headline(
        part2_gain,
        load(artifacts.parent / "segmenter-scorers-138" / "scorer-metrics.json"),
        load(artifacts.parent / "segmenter-wide-148" / "scorer-metrics.json"),
        load(
            artifacts.parent
            / "segmenter-wide-144"
            / "candidates"
            / "candidates-summary.json"
        ),
        load(artifacts.parent / "segmenter-wide-165" / "scorer-metrics.json"),
    )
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
<header><p class="muted">Interim, generated {generated} from SUNK job {html.escape(training["job_id"])} artifacts and the Part 1 CPU check</p>
<h1>Omnimorphic: interim results</h1></header>
<section><h2>In plain English</h2>
<p>Omnimorphic aims to improve computer-drawn outlines of cell nuclei in 3D mouse-embryo microscope images. The pipeline runs end to end on the GPU, but the briefly trained scorers did not improve the threshold baseline. One deleted correct nuclei, and the other made no changes. The baseline found all {n_reference} nuclei in each of the two development images. On three denser training frames it missed most nuclei, which these local edits cannot recover.</p>
<p>The <a href="#image-consistency">Part 1 CPU check</a> ranked edits by how closely their rendered shapes matched the image. Only grow passed the pooled local rule, but random grow also passed that rule in expectation. This does not show that applying edits improves a whole volume.</p>
<p>{part2_headline_html}</p></section>
<section class="warn"><h2>Read this first</h2><ul>
<li>This is an engineering pilot. Nothing here is held-out accuracy. The two evaluation frames were also among the three frames used to tune the baseline threshold.</li>
<li>"validation" and "test" below are role labels I gave to two development frames (n = 1 image each). They are not the publisher's splits. No publisher validation or test image was opened.</li>
<li>No confidence intervals for the learned-scorer comparison: one image per role, one seed, and the bootstrap is undefined at n = 1. Differences are descriptive.</li>
<li>Part 1 counts local regions on development and training-archive frames, not independent embryos. Its threshold baseline was tuned on the development frames. It does not measure whole-volume gains.</li>
<li>The job {html.escape(training["job_id"])} learned models are essentially untrained: {training["optimizer_steps"]["renderer"]} steps per stage, width {training["receipt"]["width"]}, on {training["receipt"]["train_volumes"]} volumes. The Part 2 scorers were trained longer (up to 2,000 steps, 9 volumes); see Part 2.</li>
<li>The two development frames are 8-cell embryos, the easiest stage, so the starting outline has almost nothing to fix. On three later-stage training frames ({hard_ref} reference nuclei) the same threshold outline scores PQ {hard_pq} and misses {hard_miss} nuclei. Local edits cannot add a missing nucleus. The published segmenter in the paper reports F1 above 95% at these stages, so the development comparison did not test refinement where a real segmenter would leave errors; Part 2 below does, using a U-Net we trained.</li>
</ul></section>
{figure_html}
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
{consistency_html}
{part2_html}
<section><h2>Data split status</h2><ul>
<li>The embryo-level split is unresolved. The paper reports 31 embryos across 573 images in 55 public series keys, and the public archives split frames of one acquisition across train, validation and test. The publisher's own split is image-level.</li>
<li>Two public-metadata groups match the paper's sequence lengths of 89 and 100 frames: {", ".join(f"{c['frames']} frames ({c['series'][0]}-{c['series'][-1]})" for c in candidates)}. These are inferred links, not verified embryo IDs. The previous provisional allocation split both groups.</li>
<li>11 series I already opened for engineering must stay out of any held-out set. Seven of them had been assigned to validation or test in the old allocation.</li>
<li>A scientific claim needs a series-to-embryo map from the data owners or an explicit decision to accept an image-level split.</li>
</ul></section>
<section><h2>Next</h2><ul>
<li>The Part 2 U-Net was retrained on 51 volumes and the unedited baseline tripled on the test frames; the scorers still are not shown to help. Retraining them on all 51 training frames at the same step count made no difference, which is confounded with seeing each frame about six times less often.</li>
<li>Part 2 is measured: headroom exists (+{pq(part2_gain)} mean oracle gain across the four held-out evaluation frames), but no tested scorer captures it. Retraining at job 69's training scale is not sufficient.</li>
<li>If refinement work continues: train the scorers much longer on this error mix, consider a delete-aware objective (delete is where the headroom is), and treat the analytic ranking as insufficient for these candidates.</li>
<li>A scientific claim still needs verified embryo groups. The current groups come from file sizes and time ranges.</li>
<li>Otherwise, the defensible next step is to reframe the project around the negative result and the measured headroom, not another scorer round at the same scale.</li>
</ul></section>
<section><h2>Detail</h2><ul>
<li><a href="gpu-development-eval-job69/report.html">E0-E5 development comparison</a></li>
<li><a href="scorer-diagnostics-job69/report.html">Scorer diagnostics</a> and <a href="scorer-training-targets-job69/report.html">exact training patches</a></li>
<li><a href="gpu-training-job69/report.html">GPU training receipt</a></li>
<li><a href="blastospim-split-audit-v4/report.html">Split audit</a></li>
<li><a href="segmenter-baseline-job90/report.html">Part 2 U-Net pilot</a>, <a href="segmenter-scorers-102/report.html">scorer refit benchmark</a>, <a href="segmenter-scorers-138/report.html">delete-weighted retrain benchmark</a>, <a href="segmenter-wide-144/report.html">wide-training U-Net run</a> and <a href="segmenter-wide-148/report.html">scorer benchmark on the wide U-Net</a> and <a href="segmenter-wide-165/report.html">scorers trained on all 51 frames</a></li>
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
