"""Build reports/summary.html from the job 69 artifacts and the Part 1 run snapshot."""

import argparse
import base64
import html
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from omnimorphic.compare import paired
from omnimorphic.diagnostics import summarize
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
    ".world-model-example{margin:1rem 0}.world-model-example img{width:100%;height:auto}"
    ".world-model-example figcaption{color:#afc1c5;margin-top:.5rem}"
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
            f"Job 69 engineering weights (SHA-256 {sha[:12]}...) and a training receipt. "
            "Job 148 produced the trained single-channel prototype and a verified real-image example. "
            "Neither bundle has an independent segmentation gain.",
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
    longer_path: Path | None = None,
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
        + wide_note(wide_paths, delete_weighted_metrics, diagnostic_paths, longer_path)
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
    longer_path: Path | None = None,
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
        candidates,
        final,
        load(previous_path),
        wide,
        *rest,
        diagnostics=diagnostics,
        longer=load(longer_path) if longer_path else None,
    )


def interval_reading(low: float, high: float) -> str:
    """Where a paired interval sits against zero: 'above', 'below' or 'spans'."""
    if low > 0:
        return "above"
    if high < 0:
        return "below"
    return "spans"


def _longer_result(longer: dict) -> tuple[str, str, float, float]:
    """Reading, interval text, scorer PQ and baseline PQ for the 11,000-step run."""
    test = longer["test"]
    low, high = test["paired"]["E4_minus_E0"]["bootstrap_95_ci"]
    return (
        interval_reading(low, high),
        f"[{low:+.3f}, {high:+.3f}]",
        test["methods"]["E4"]["pq"],
        test["methods"]["E0"]["pq"],
    )


def part2_headline(
    oracle_gain: float,
    delete_weighted: dict | None,
    wide: dict | None = None,
    candidates: dict | None = None,
    all_frames: dict | None = None,
    longer: dict | None = None,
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
        )
        if longer is None:
            more += (
                "That is about this step budget (each frame was seen about six times "
                "less often), not proof that more data cannot help."
            )
        else:
            reading, interval, scored, baseline = _longer_result(longer)
            more += (
                "Training them for 11,000 steps, about as many steps per volume as the "
                "9-frame run, "
                + {
                    "above": "did better: ",
                    "spans": "did not help either: ",
                    "below": "made it worse: ",
                }[reading]
                + f"the predictive scorer scored {pq(scored)} against {pq(baseline)} "
                f"for the baseline (paired interval {interval})."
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


def _confound_ending(longer: dict | None) -> str:
    if longer is None:
        return (
            "The 51-frame scorers may have been undertrained, so the null result "
            "is about this step budget, not about more data in general. Training them "
            "for about as many steps per volume (roughly 11,000 steps) is untested."
        )
    reading, interval, scored, baseline = _longer_result(longer)
    outcome = {
        "above": "so it beat doing nothing on these frames.",
        "spans": (
            "which includes zero, so it is not distinguishable from no change: "
            "more steps did not rescue it."
        ),
        "below": (
            "which is below zero, so it was worse than doing nothing: more steps "
            "did not rescue it."
        ),
    }[reading]
    return (
        "To test that, job 169 trained the 51-frame scorers for 11,000 steps (about as "
        "many steps per volume as the 9-frame run). The predictive scorer scored "
        f"{pq(scored)} against {pq(baseline)} for the baseline, with a paired 95% "
        f"interval of {interval}, {outcome}"
    )


def _diagnostics_note(
    nine: dict, fifty_one: dict, training: dict, longer: dict | None = None
) -> str:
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
        "with 51. " + _confound_ending(longer) + "</p>"
    )


def wide_segmenter_section(
    candidates: dict,
    final: dict,
    previous: dict,
    wide: dict,
    all_frames: dict | None = None,
    diagnostics: tuple[dict, dict, dict] | None = None,
    longer: dict | None = None,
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
        + (
            _diagnostics_note(*diagnostics, longer=longer)
            if diagnostics is not None
            else ""
        )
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


RUN_NAMES = {
    "w9": "scorers trained on 9 frames, 2,000 steps (job 148)",
    "w51": "scorers trained on 51 frames, 2,000 steps (job 165)",
    "w11k": "scorers trained on 51 frames, 11,000 steps (job 169)",
}
METHOD_LABELS = {
    "E0": "E0 unedited baseline",
    "E2": "E2 direct scorer",
    "E3": "E3 analytic renderer, whole-patch residual",
    "E4": "E4 predictive scorer",
    "E5": "E5 reference oracle (uses the answer)",
    "E6": "E6 learned renderer, whole-patch residual",
    "E7": "E7 analytic renderer, change-local evidence",
    "E8": "E8 learned renderer, change-local evidence",
}
READING_WORDS = {
    "above": "the interval is above zero",
    "spans": "the interval includes zero, so this is not distinguishable from no change",
    "below": "the interval is below zero, so it is worse than doing nothing",
}


def _fit_text(setting: dict) -> str:
    text = f"gate {setting['threshold']:g}, margin {setting['ambiguity_margin']:g}"
    offsets = [f"{a} {v:+g}" for a, v in setting.get("action_bias", {}).items() if v]
    return text + (f"; offsets {', '.join(offsets)}" if offsets else "")


def _delta(result: dict) -> str:
    low, high = result["bootstrap_95_ci"] or (float("nan"), float("nan"))
    return f"{result['mean']:+.3f} [{low:+.3f}, {high:+.3f}]"


def _frames(count: int) -> str:
    return f"{count} frame{'' if count == 1 else 's'}"


def _split(result: dict) -> str:
    return f"{result['improved']} / {result['same']} / {result['worse']}"


def _test_specimens(run: dict, method: str) -> dict:
    return run["cal"]["test"]["methods"][method]["specimen_pq"]


def _versus(run: dict, first: str, second: str) -> dict:
    return paired(_test_specimens(run, first), _test_specimens(run, second))


def _reading(result: dict) -> str:
    low, high = result["bootstrap_95_ci"]
    return READING_WORDS[interval_reading(low, high)]


def _compare_runs(runs: dict[str, dict], first: str, second: str) -> tuple[str, str]:
    """One phrase for 'first versus second' across every run, plus a size summary."""
    results = {key: _versus(run, first, second) for key, run in runs.items()}
    readings = {
        key: interval_reading(*r["bootstrap_95_ci"]) for key, r in results.items()
    }
    verbs = {
        "above": "beat",
        "spans": "was not distinguishable from",
        "below": "was worse than",
    }
    means = [r["mean"] for r in results.values()]
    low, high = min(means), max(means)
    size = f"{low:+.3f}" if low == high else f"{low:+.3f} to {high:+.3f}"
    if len(set(readings.values())) == 1:
        reading = next(iter(readings.values()))
        return (
            verbs[reading],
            f"in all {len(results)} scorer runs ({first} minus {second} {size}; "
            f"every interval {READING_PHRASE[verbs[reading]]})",
        )
    parts = [
        f"{RUN_NAMES.get(key, key)}: {verbs[readings[key]]} ({_delta(results[key])})"
        for key in results
    ]
    return "compared with", f"run by run: {'; '.join(parts)}"


READING_PHRASE = {
    "beat": "is above zero",
    "was not distinguishable from": "includes zero",
    "was worse than": "is below zero",
}


def _learned_vs_analytic(runs: dict[str, dict]) -> list[str]:
    sentences = []
    for learned, analytic, what in (
        ("E6", "E3", "whole-patch residual"),
        ("E8", "E7", "change-local evidence"),
    ):
        words, detail = _compare_runs(runs, learned, analytic)
        extra = ""
        if analytic == "E7" and all(
            v == 0
            for run in runs.values()
            for v in run["cal"]["settings"]["E7"].get("action_bias", {}).values()
        ):
            extra = " The analytic version's validation fit chose no offsets."
        sentences.append(
            f"The learned renderer's {what} ({learned}) {words} the analytic one "
            f"({analytic}) {detail}.{extra}"
        )
    checks = [run["renderer"]["validation"] for run in runs.values()]
    better = sum(c["learned_l1"] < c["analytic_l1"] for c in checks)
    if better:
        learned = [c["learned_l1"] for c in checks]
        analytic = [c["analytic_l1"] for c in checks]
        sentences.append(
            "On validation volumes the learned renderer reconstructs the image better "
            f"than the analytic one in {better} of {len(checks)} runs (L1 "
            f"{min(learned):.3f} to {max(learned):.3f} against {min(analytic):.3f} to "
            f"{max(analytic):.3f}, {checks[0]['volumes']} volumes)."
        )
    else:
        sentences.append(
            "On validation volumes the learned renderer did not reconstruct the image "
            "better than the analytic one in any run."
        )
    return sentences


def _frame_table_rows(
    run: dict, methods: tuple[str, ...]
) -> tuple[list[list[str]], list[tuple]]:
    cal = run["cal"]["test"]["methods"]
    frames = [i["image_id"] for i in cal["E0"]["images"]]
    pqs = {m: {i["image_id"]: i["pq"] for i in cal[m]["images"]} for m in methods}
    rows = [[html.escape(f), *[pq(pqs[m][f]) for m in methods]] for f in frames]
    gains = sorted(((pqs["E3"][f] - pqs["E0"][f], f) for f in frames), reverse=True)
    return rows, gains


def calibration_section(
    runs: dict[str, dict],
    records: dict[str, list],
    part2: dict[str, dict] | None = None,
) -> str:
    """Part 3: calibrated, change-local observation evidence (jobs 167 to 181).

    ``runs`` maps a run key to its uncalibrated report, calibrated report and
    renderer check. ``records`` maps the same keys to the calibrated run's
    per-candidate records.
    """
    first = next(iter(runs))
    lead = runs[first]
    base_pq = lead["cal"]["test"]["methods"]["E0"]["pq"]
    n_test = len(lead["cal"]["test"]["methods"]["E0"]["specimen_pq"])
    n_validation = len(lead["cal"]["validation"]["methods"]["E0"]["specimen_pq"])
    # These methods use no learned weights, so every run must give identical numbers.
    for method in ("E0", "E3", "E7", "E5"):
        for key, run in runs.items():
            for kind in ("uncal", "cal"):
                got = run[kind]["test"]["methods"][method]["pq"]
                want = lead[kind]["test"]["methods"][method]["pq"]
                if abs(got - want) > 1e-9:
                    raise ValueError(
                        f"{method} differs between runs {first} and {key} ({kind}); "
                        "it should not depend on learned weights"
                    )

    def row(label, method, run, name=None):
        calibrated = run["cal"]["test"]["methods"][method]
        uncalibrated = run["uncal"]["test"]["methods"][method]
        vs = _versus(run, method, "E0")
        return [
            html.escape(name or label),
            html.escape(_fit_text(run["cal"]["settings"][method])),
            pq(uncalibrated["pq"]),
            pq(calibrated["pq"]),
            _delta(vs),
            _split(vs),
        ]

    rows = [
        [
            METHOD_LABELS["E0"],
            "none",
            pq(base_pq),
            pq(base_pq),
            "",
            "",
        ]
    ]
    for method in ("E3", "E7"):
        rows.append(row(METHOD_LABELS[method], method, lead))
    for key, run in runs.items():
        for method in ("E2", "E4", "E6", "E8"):
            rows.append(
                row(
                    METHOD_LABELS[method],
                    method,
                    run,
                    f"{METHOD_LABELS[method]}, {RUN_NAMES.get(key, key)}",
                )
            )
    oracle = row(METHOD_LABELS["E5"], "E5", lead)
    oracle[1] = "uses the reference"
    rows.append(oracle)
    method_table = table(
        [
            "Method",
            "Fitted on validation",
            "Test PQ, one gate",
            "Test PQ, calibrated",
            "Calibrated minus E0 (paired 95% interval)",
            "Frames better / same / worse",
        ],
        rows,
    )

    render_rows = []
    for key, run in runs.items():
        check = run["renderer"]
        render_rows.append(
            [
                html.escape(RUN_NAMES.get(key, key)),
                f"{check['validation']['learned_l1']:.3f} vs {check['validation']['analytic_l1']:.3f}",
                f"{check['validation']['volumes']} / {check['validation']['crops']}",
                f"{check['test']['learned_l1']:.3f} vs {check['test']['analytic_l1']:.3f}",
                "learned" if check["decision"]["keep_learned_renderer"] else "analytic",
            ]
        )
    render_table = table(
        [
            "Renderer run",
            "Validation L1, learned vs analytic",
            "Validation volumes / crops",
            "Test L1 (exploratory)",
            "Rule keeps",
        ],
        render_rows,
    )

    summaries = {key: summarize(records[key])["test"] for key in runs}
    edit_rows = []

    def edits(name, method, key):
        d = summaries[key]["methods"][method]
        total = sum(d["accepted"].values())
        by = ", ".join(f"{n} {a}" for a, n in d["accepted"].items()) or "none"
        edit_rows.append(
            [
                html.escape(name),
                str(total),
                html.escape(by),
                str(d["accepted_improved"]),
                str(d["accepted_worse"]),
                str(d["accepted_neutral"]),
            ]
        )

    for method in ("E3", "E7"):
        edits(METHOD_LABELS[method], method, first)
    for key in runs:
        for method in ("E8", "E4"):
            edits(f"{METHOD_LABELS[method]}, {RUN_NAMES.get(key, key)}", method, key)
    edits(METHOD_LABELS["E5"], "E5", first)
    edit_table = table(
        ["Method", "Edits accepted", "By action", "Improved", "Worse", "Neutral"],
        edit_rows,
    )
    test_summary = summaries[first]
    opportunity = test_summary["opportunities"]
    mix = ", ".join(f"{n} {a}" for a, n in opportunity["best_action"].items())

    def auroc_text(method):
        parts = test_summary["methods"][method]["ranking"]["by_action"]
        shown = [
            f"{a} {v['auroc']:.2f} ({v['truly_better']} truly better)"
            for a, v in parts.items()
            if v["auroc"] is not None and v["truly_better"] >= MIN_POSITIVES
        ]
        return ", ".join(shown)

    e3 = _versus(lead, "E3", "E0")
    e7 = _versus(lead, "E7", "E0")
    sentences = [
        "With offsets fitted on validation, the analytic renderer's evidence (E3) scored "
        f"{pq(lead['cal']['test']['methods']['E3']['pq'])} against {pq(base_pq)} for the "
        f"unedited baseline over {n_test} test frames (paired 95% interval {_delta(e3)}; "
        f"{_reading(e3)}; better on {_frames(e3['improved'])}, the same on "
        f"{_frames(e3['same'])}, worse on {_frames(e3['worse'])}). The change-local version (E7) scored "
        f"{pq(lead['cal']['test']['methods']['E7']['pq'])} ({_delta(e7)}; {_reading(e7)})."
    ]
    sentences.extend(_learned_vs_analytic(runs))
    scorer_bullets = []
    for key, run in runs.items():
        e4 = _versus(run, "E4", "E0")
        zero = all(
            v == 0 for v in run["cal"]["settings"]["E4"].get("action_bias", {}).values()
        )
        scorer_bullets.append(
            f"<li>{html.escape(RUN_NAMES.get(key, key))}: the predictive scorer (E4) scored "
            f"{pq(run['cal']['test']['methods']['E4']['pq'])} calibrated against "
            f"{pq(base_pq)} for the baseline ({_delta(e4)}; {_reading(e4)}; better on "
            f"{_frames(e4['improved'])}, the same on {_frames(e4['same'])}, worse on "
            f"{_frames(e4['worse'])}). "
            f"{'Validation gave it no offsets. ' if zero else ''}</li>"
        )
    ranking = (
        f"On the test frames, {opportunity['regions_with_a_better_candidate']} of "
        f"{test_summary['regions']} regions have a candidate that truly beats the baseline "
        f"(best edits: {mix}). Ranking quality by action type for E3 (AUROC; 0.5 is chance; "
        f"types with fewer than {MIN_POSITIVES} truly better candidates left out): "
        f"{auroc_text('E3')}."
    )
    frame_methods = ("E0", "E3", "E6", "E8", "E4", "E5")
    frame_rows, gains = _frame_table_rows(lead, frame_methods)
    frame_table = table(
        [
            "Test frame",
            "E0 baseline",
            "E3 calibrated",
            "E6 calibrated",
            "E8 calibrated",
            "E4",
            "E5 oracle",
        ],
        frame_rows,
    )
    total_gain = sum(max(g, 0.0) for g, _ in gains)
    top_gain, top_frame = gains[0]
    rest = [g for g, _ in gains[1:]]
    share = f"{top_gain / total_gain * 100:.0f}%" if total_gain > 0 else "none"
    concentration = (
        f"The largest single-frame gain for E3 is {top_frame}, {top_gain:+.3f}"
        f" ({share} of the summed positive gains); the other {len(rest)} frames range "
        f"from {min(rest):+.3f} to {max(rest):+.3f}. The mean gain is therefore not typical of "
        f"a single frame. E6, E8 and E4 here come from the run with {RUN_NAMES.get(first, first)}."
    )
    part2_note = ""
    if part2 is not None:
        diffs = []
        for key, run in runs.items():
            for method in ("E2", "E4"):
                one_gate = run["uncal"]["test"]["methods"][method]["pq"]
                earlier = part2[key]["test"]["methods"][method]["pq"]
                diffs.append((abs(one_gate - earlier), method, key))
        size, method, key = max(diffs)
        part2_note = (
            "<p>Gates are chosen on 3 validation frames here and on 1 in Part 2, so the "
            "one-gate E2 and E4 numbers differ from Part 2's: the largest difference is "
            f"{size:.3f} ({method}, {html.escape(RUN_NAMES.get(key, key))}).</p>"
        )
    return (
        '<section id="part3"><h2>Part 3: calibrated observation evidence</h2>'
        "<p>Part 2 left two open questions: why the learned scorers do nothing, and "
        "whether the image evidence itself carries information. The diagnostic rerun "
        "(job 167) recorded every candidate's score and decision. It showed that "
        "the analytic renderer's score ranks deletes well, but its gaps to the keep "
        "option sit below zero, so a single gate that needs a gain above zero rejects "
        "them. This part tests that directly. It fits one score offset per action type "
        f"on {n_validation} validation frames, with a rule fixed in advance: a small grid of "
        "offsets, an offset is kept only if validation PQ rises by at least 0.01, and an "
        "offset on the edge of the grid is doubled while it keeps gaining, up to 0.4. "
        "The earlier benchmarks chose their gates on one validation frame; these use "
        f"{n_validation} validation frames. Four methods are new. E6 scores an edit by the "
        "learned renderer's whole-patch residual, with no ranker. E7 and E8 score an edit "
        "by how much better it explains the image only where it edits (the drop in "
        "absolute residual against keep, over the edited voxels and a two-voxel halo), "
        "using the analytic and the learned renderer.</p>"
        '<p class="warn">All test numbers here are exploratory. The same six test '
        "frames were looked at while this approach was designed, so none of them is a "
        "clean held-out result, and the groups are still provisional.</p>"
        f"<p>Test PQ on the same {n_test} frames as Part 2. The paired interval is a "
        "bootstrap over specimens; with this few it is rough.</p>"
        f"{method_table}{part2_note}"
        f"<p>{' '.join(sentences)}</p>"
        f"<ul>{''.join(scorer_bullets)}</ul>"
        "<h3>Per frame</h3>"
        f"{frame_table}<p>{concentration}</p>"
        "<h3>Does the learned renderer predict images better?</h3>"
        "<p>The plan's independent test for the predictive model: reconstruct the image "
        "from reference masks and compare with the analytic renderer (masked L1, lower "
        "is better). The rule was fixed in advance and uses validation volumes only; "
        "test volumes are shown but never used to decide.</p>"
        f"{render_table}"
        "<h3>What the evidence accepts, and whether it was right</h3>"
        "<p>Each accepted edit is judged against the reference on its own region: "
        "improved, worse or neutral.</p>"
        f"{edit_table}"
        f"<p>{ranking}</p></section>"
    )


def story_so_far(
    old: dict,
    wide: dict,
    part2: dict[str, dict],
    runs: dict[str, dict],
    records: dict[str, list],
) -> str:
    """The plain-English opening: what was built, what worked, what did not."""
    first = next(iter(runs))
    lead = runs[first]
    n_test = len(lead["cal"]["test"]["methods"]["E0"]["specimen_pq"])
    n_validation = len(lead["cal"]["validation"]["methods"]["E0"]["specimen_pq"])
    base = lead["cal"]["test"]["methods"]["E0"]["pq"]
    oracle = wide["test"]["methods"]["E5"]["pq"]
    scorer_scores, readings = [], []
    for key in runs:
        earlier = part2[key]["test"]
        scorer_scores.append(pq(earlier["methods"]["E4"]["pq"]))
        low, high = earlier["paired"]["E4_minus_E0"]["bootstrap_95_ci"]
        readings.append(interval_reading(low, high))
    labels = ", ".join(
        {
            "w9": "9 frames",
            "w51": "51 frames",
            "w11k": "51 frames for 11,000 steps",
        }.get(key, key)
        for key in runs
    )
    if "above" in readings:
        scorers = (
            "A predictive scorer beat doing nothing on these frames in at least one "
            f"run (scores {', '.join(scorer_scores)} against {pq(base)} for the unedited "
            f"baseline; scorers trained on {labels}), so the learned scorers are not "
            "uniformly useless."
        )
    else:
        scorers = (
            "The learned scorers did not beat doing nothing: the predictive scorer "
            f"scored {', '.join(scorer_scores)} against {pq(base)} for the unedited "
            f"baseline (scorers trained on {labels}), so more training data and more "
            "training steps did not help."
        )
    e3 = _versus(lead, "E3", "E0")
    summary_e3 = summarize(records[first])["test"]["methods"]["E3"]
    accepted = summary_e3["accepted"]
    total = sum(accepted.values())
    e8 = [run["cal"]["test"]["methods"]["E8"]["pq"] for run in runs.values()]
    e6 = [run["cal"]["test"]["methods"]["E6"]["pq"] for run in runs.values()]
    e6_words, e6_detail = _compare_runs(runs, "E6", "E3")
    e8_words, e8_detail = _compare_runs(runs, "E8", "E7")
    _, gains = _frame_table_rows(lead, ("E0", "E3"))
    top_gain, top_frame = gains[0]
    rest = [g for g, _ in gains[1:]]
    opportunity = summarize(records[first])["test"]["opportunities"]
    better = opportunity["regions_with_a_better_candidate"]
    regions_total = summarize(records[first])["test"]["regions"]
    best_mix = ", ".join(f"{n} {a}" for a, n in opportunity["best_action"].items())
    accepted_mix = ", ".join(f"{n} {a}" for a, n in accepted.items()) or "none"
    return (
        "<p>Omnimorphic tries to improve computer-drawn outlines of nuclei in 3D "
        "mouse-embryo microscope images. For each object it proposes local edits "
        "(delete, grow, erode, split, merge) and keeps an edit only if a score says it "
        "explains the image better. Here is where it stands.</p>"
        "<ul>"
        "<li>A better base segmenter mattered most. Retraining the 3D U-Net on 51 "
        f"volumes raised the unedited baseline from {pq(old['test']['methods']['E0']['pq'])} "
        f"to {pq(wide['test']['methods']['E0']['pq'])} on the {n_test} test frames.</li>"
        "<li>Edits have headroom. An oracle that picks the best edit using the reference "
        f"reaches {pq(oracle)}.</li>"
        f"<li>{scorers}</li>"
        "<li>What did work is the image evidence itself, once its scores were calibrated "
        f"per edit type with offsets fitted on {n_validation} validation frames. The "
        "analytic renderer's evidence (E3) scored "
        f"{pq(lead['cal']['test']['methods']['E3']['pq'])} against {pq(base)} "
        f"({_delta(e3)}; {_reading(e3)}). The learned renderer's whole-patch residual "
        f"(E6) scored {pq(min(e6))} to {pq(max(e6))} and its change-local evidence "
        f"(E8) {pq(min(e8))} to {pq(max(e8))} across the three scorer runs. "
        f"E6 {e6_words} the analytic whole-patch evidence (E3) {e6_detail}; "
        f"E8 {e8_words} the analytic change-local evidence (E7) {e8_detail}.</li>"
        f"<li>E3 accepted {total} edits ({accepted_mix}). {summary_e3['accepted_improved']} "
        f"improved their region, {summary_e3['accepted_worse']} made it worse and "
        f"{summary_e3['accepted_neutral']} did not change its score. Where an edit "
        f"truly helps ({better} of {regions_total} test regions), the oracle's best edit "
        f"is: {best_mix}. The gain is concentrated: {top_frame} alone gains "
        f"{top_gain:+.3f}, and the other frames {min(rest):+.3f} to {max(rest):+.3f}.</li></ul>"
        "<p>All of these test numbers are exploratory: the six test frames were looked at "
        "while this approach was designed, the embryo groups are provisional, and the "
        "result is not held-out evidence.</p>"
    )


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
    frame = html.escape(spec["frame"])
    stride = (spec.get("raw_display") or {}).get("display_stride_zyx")
    raw_stride = (
        " shown at half resolution in x and y"
        if stride and stride[1:] == [2, 2]
        else ""
    )
    if "crop_zyx" in spec:
        crop = " by ".join(f"{n:,}" for n in spec["shape_zyx"])
        full = " by ".join(f"{n:,}" for n in spec["full_shape_zyx"])
        scope = (
            f"One test frame, {frame}, cropped to the box that holds every edit "
            f"({crop} voxels of {full}). PQ is for the whole frame; voxel counts and "
            "object counts are for the crop. These test frames were looked at while "
            "the method was being designed, so this is an exploratory example, not "
            "held-out evidence."
        )
    else:
        scope = f"One development crop, {frame} (not held-out)."
    if spec.get("note"):
        scope += " " + html.escape(spec["note"])
    return (
        "<section><h2>What the model changes: 3D view</h2>"
        f"<p>{scope} Drawn to physical "
        f"scale ({z:g} by {y:g} by {x:g} µm per voxel, z first). Check any layers to overlay them in the same box. "
        "Drag to rotate. Scroll the mouse wheel while over the view to zoom in or out "
        "(outside the view, the wheel scrolls the page as usual); "
        "overlaid surfaces are more transparent so more layers can show through. "
        "View one diff at a time to read its colors on their own. "
        "The raw image is lightly smoothed and drawn "
        f"as two intensity surfaces{raw_stride}, with levels chosen from the image, not the masks. "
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


def world_model_section(
    model: dict,
    reconstruction: dict,
    development: dict,
    external: dict,
    example: dict,
    figure: Path,
) -> str:
    """Separate learned image prediction from the analytic transfer result."""
    dev = development["test"]["methods"]
    learned_low, learned_high = development["test"]["paired"]["E4_minus_E0"][
        "bootstrap_95_ci"
    ]
    val = reconstruction["validation"]
    transfer = external["paired_E9_minus_E3"]
    low, high = transfer["bootstrap_95_ci"]
    frames = external["rows"]
    empty = sum(
        r["methods"]["E9"]["tp"] + r["methods"]["E9"]["fp"] == 0 for r in frames
    )
    methods = ("E0", "E3", "E9")
    rows = [
        [
            r["image_id"],
            *(pq(r["methods"][m]["pq"]) for m in methods),
            str(r["E9_accepted_actions"].get("delete", 0)),
        ]
        for r in frames
    ]
    rows.append(["Mean", *(pq(external["mean_pq"][m]) for m in methods), ""])
    results = table(
        ["Frame", "No edits (E0)", "Analytic (E3)", "Boundary (E9)", "E9 deletes"], rows
    )
    image = base64.b64encode(figure.read_bytes()).decode()
    return f"""<section id="world-model"><h2>World-model prototype: trained, but not a proven improvement</h2>
<p>Job {model["training_job"]} trained the image predictor for {model["renderer_steps"]:,} steps. It predicts a single fluorescence channel from a proposed nucleus mask. It does not predict a second channel or changes over time.</p>
<p>On the validation crops, mean absolute image error was {pq(val["learned_l1"])} with the learned predictor and {pq(val["analytic_l1"])} with the fixed analytic predictor. Lower image error did not establish better segmentation. Panoptic quality (PQ) measures how well masks find and outline nuclei, with higher scores better. The learned scorer (E4) reached {pq(dev["E4"]["pq"])} versus {pq(dev["E0"]["pq"])} with no edits. The paired 95% interval for the difference was {learned_low:+.3f} to {learned_high:+.3f}.</p>
<figure class="world-model-example"><img src="data:image/png;base64,{image}" alt="Matched image slices showing observed and predicted fluorescence, followed by a separate transfer failure: the starting outlines and E3 retain nuclei, while E9 leaves an empty mask.">
<figcaption>Top: {html.escape(model["frame"])} crop, slice {example["slice_z"]} in the candidate patch. The accepted proposal <code>{html.escape(example["hypothesis"])}</code> removes the outlined starting object. The images come from a saved learned-model run, not an independent accuracy test. Bottom: BBBC050 <code>{html.escape(example.get("external_frame", "Emb2_t251"))}</code>, an example of the separate E9 transfer failure. The outlines mark this slice. Scores below use the full stack.</figcaption></figure>
<h3>The boundary improvement did not transfer</h3>
<p>E9 is a separate analytic method, not the learned predictor. On the exploratory BlastoSPIM frames it reached {pq(dev["E9"]["pq"])}, versus {pq(dev["E3"]["pq"])} for E3. On the frozen BBBC050 test it lost on {transfer["worse"]} of {len(frames)} embryos and left {empty} masks empty. The paired mean difference was {transfer["mean"]:+.3f} PQ (95% bootstrap interval {low:+.3f} to {high:+.3f}). This comparison does not isolate the effect of the boundary edits.</p>
<div class="consistency-table">{results}</div><p class="muted">Image and annotation source for the bottom row: <a href="https://bbbc.broadinstitute.org/BBBC050">BBBC050 v2</a>, Akira Funahashi, CC BY 3.0. The panels show derived views.</p></section>"""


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
        longer_path=artifacts.parent / "segmenter-wide-169" / "scorer-metrics.json",
    )
    calibration = artifacts.parent / "segmenter-wide-calibration"
    runs = {
        key: {
            "uncal": load(calibration / f"metrics-scorers-{key}.json"),
            "cal": load(calibration / f"metrics-cal-scorers-{key}.json"),
            "renderer": load(calibration / f"renderer-scorers-{key}.json"),
        }
        for key in RUN_NAMES
    }
    calibration_records = {
        key: load(calibration / f"records-cal-scorers-{key}.json") for key in RUN_NAMES
    }
    scorer_runs = {
        "w9": load(artifacts.parent / "segmenter-wide-148" / "scorer-metrics.json"),
        "w51": load(artifacts.parent / "segmenter-wide-165" / "scorer-metrics.json"),
        "w11k": load(artifacts.parent / "segmenter-wide-169" / "scorer-metrics.json"),
    }
    part3_html = calibration_section(runs, calibration_records, scorer_runs)
    model_figure = output.parent / "figures" / "world-model-example.png"
    world_model_html = world_model_section(
        load(artifacts.parent / "world-model-148" / "inference-verified.json"),
        runs["w9"]["renderer"],
        load(
            artifacts.parent / "segmenter-wide-183" / "metrics-boundary-scorers-w9.json"
        ),
        load(artifacts.parent / "boundary-bbbc050" / "results-frozen.json"),
        load(model_figure.with_suffix(".json")),
        model_figure,
    )
    story_html = story_so_far(
        load(artifacts.parent / "segmenter-scorers-138" / "scorer-metrics.json"),
        scorer_runs["w9"],
        scorer_runs,
        runs,
        calibration_records,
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
        longer=load(artifacts.parent / "segmenter-wide-169" / "scorer-metrics.json"),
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
<header><p class="muted">Interim, generated {generated} from saved run artifacts (SUNK jobs {html.escape(training["job_id"])} to 183), the Part 1 CPU check, and the BBBC050 transfer test</p>
<h1>Omnimorphic: interim results</h1></header>
<section><h2>In plain English</h2>
<p>The single-channel world-model prototype is trained and runs. Better fluorescence predictions did not establish better segmentation. The separate boundary-aware method improved the exploratory benchmark but failed the independent transfer test. See the <a href="#world-model">worked example and transfer results</a>.</p>
{story_html}
<h3>Earlier work</h3>
<p>Part 1, the first development check: the pipeline runs end to end on the GPU, but the briefly trained scorers did not improve the threshold baseline. One deleted correct nuclei, and the other made no changes. The baseline found all {n_reference} nuclei in each of the two development images. On three denser training frames it missed most nuclei, which these local edits cannot recover.</p>
<p>The <a href="#image-consistency">Part 1 CPU check</a> ranked edits by how closely their rendered shapes matched the image. Only grow passed the pooled local rule, but random grow also passed that rule in expectation. This does not show that applying edits improves a whole volume.</p>
<p>Part 2, with a U-Net we trained: {part2_headline_html}</p></section>
<section class="warn"><h2>Read this first</h2><ul>
<li>The BlastoSPIM results in Parts 1 to 3 and job 183 are engineering results, not embryo-held-out accuracy. The BBBC050 transfer test uses a separate dataset.</li>
<li>The original two development frames also helped tune the baseline threshold. The labels "validation" and "test" in Part 1 refer to local roles, not to the publisher's splits. No BlastoSPIM publisher validation or test image was opened.</li>
<li>Part 1 has no confidence intervals for the learned-scorer comparison: one image per role, one seed, and the bootstrap is undefined at n = 1, so its differences are descriptive. Parts 2 and 3 use paired bootstrap intervals over six test frames, which is rough.</li>
<li>Part 3 is exploratory. After the diagnostic run showed where the evidence works, I chose the calibration approach while having seen per-action ranking on the same six test frames. Calibration itself uses validation frames only, with a rule fixed beforehand, but no Part 3 test number is a clean held-out result, and the embryo groups behind the test frames are provisional.</li>
<li>Part 1 counts local regions on development and training-archive frames, not independent embryos. Its threshold baseline was tuned on the development frames. It does not measure whole-volume gains.</li>
<li>The job {html.escape(training["job_id"])} learned models are essentially untrained: {training["optimizer_steps"]["renderer"]} steps per stage, width {training["receipt"]["width"]}, on {training["receipt"]["train_volumes"]} volumes. The Part 2 scorers were trained longer (up to 11,000 steps, up to 51 volumes); see Part 2.</li>
<li>The two development frames are 8-cell embryos, the easiest stage, so the starting outline has almost nothing to fix. On three later-stage training frames ({hard_ref} reference nuclei) the same threshold outline scores PQ {hard_pq} and misses {hard_miss} nuclei. Local edits cannot add a missing nucleus. The published segmenter in the paper reports F1 above 95% at these stages, so the development comparison did not test refinement where a real segmenter would leave errors; Part 2 below does, using a U-Net we trained.</li>
</ul></section>
{world_model_html}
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
{part3_html}
<section><h2>Data split status</h2><ul>
<li>The embryo-level split is unresolved. The paper reports 31 embryos across 573 images in 55 public series keys, and the public archives split frames of one acquisition across train, validation and test. The publisher's own split is image-level.</li>
<li>Two public-metadata groups match the paper's sequence lengths of 89 and 100 frames: {", ".join(f"{c['frames']} frames ({c['series'][0]}-{c['series'][-1]})" for c in candidates)}. These are inferred links, not verified embryo IDs. The previous provisional allocation split both groups.</li>
<li>11 series I already opened for engineering must stay out of any held-out set. Seven of them had been assigned to validation or test in the old allocation.</li>
<li>An embryo-held-out BlastoSPIM claim needs verified embryo identities. An image-level split cannot establish that embryos are independent.</li>
</ul></section>
<section><h2>Next</h2><ul>
<li>The Part 2 U-Net was retrained on 51 volumes and the unedited baseline nearly tripled on the test frames. The learned scorers are not shown to help at any scale tried: 9 frames, 51 frames, and 51 frames for 11,000 steps (Part 2).</li>
<li>Part 2 is measured: headroom exists (+{pq(part2_gain)} mean oracle gain across the four held-out evaluation frames), but no tested learned scorer captures it.</li>
<li>Open in Part 3: grows and erodes. The counts in its edit table show how many of each the oracle would take and how many the evidence accepted. Not yet checked: whether the erode ranking comes from a boundary mismatch between the baseline masks and the renderer, and whether a second pass (new candidates after the confident deletes are accepted) helps.</li>
<li>Keep E9 opt-in. Test boundary moves with the same delete rule as E3 before attributing any gain or loss to the new proposals.</li>
<li>BlastoSPIM replication still needs verified embryo groups. A paired nuclear and membrane model is a separate next milestone.</li>
</ul></section>
<section><h2>Detail</h2><ul>
<li><a href="gpu-development-eval-job69/report.html">E0-E5 development comparison</a></li>
<li><a href="scorer-diagnostics-job69/report.html">Scorer diagnostics</a> and <a href="scorer-training-targets-job69/report.html">exact training patches</a></li>
<li><a href="gpu-training-job69/report.html">GPU training receipt</a></li>
<li><a href="blastospim-split-audit-v4/report.html">Split audit</a></li>
<li><a href="segmenter-baseline-job90/report.html">Part 2 U-Net pilot</a>, <a href="segmenter-scorers-102/report.html">scorer refit benchmark</a>, <a href="segmenter-scorers-138/report.html">delete-weighted retrain benchmark</a>, <a href="segmenter-wide-144/report.html">wide-training U-Net run</a> and <a href="segmenter-wide-148/report.html">scorer benchmark on the wide U-Net</a> and <a href="segmenter-wide-165/report.html">scorers trained on all 51 frames</a></li>
<li><a href="segmenter-wide-169/report.html">scorers trained on 51 frames for 11,000 steps</a>, and the calibrated benchmarks <a href="segmenter-calibrated-w9/report.html">9-frame scorers</a>, <a href="segmenter-calibrated-w51/report.html">51-frame scorers</a> and <a href="segmenter-calibrated-w11k/report.html">11,000-step scorers</a></li>
<li><a href="index.html">All reports</a>. Earlier pilots (CPU smoke, baseline sweeps) are in the index. A snapshot records a dirty git revision when it was generated from uncommitted changes.</li>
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
