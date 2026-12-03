# Omnimorphic

## A Multimodal World Model for Cellular Morphology

**Seven-day research sprint: evidence-supported 3D nuclear segmentation through predictive observation modeling and hypothesis refinement.**

## 1. Objective and definition of done

Build a locally runnable research prototype that accepts a normal, complete fluorescence microscopy volume and returns a nuclear instance segmentation, alternative interpretations of ambiguous regions, observation-consistency evidence, and sensitivity of morphological measurements to those alternatives. An initial segmentation can be supplied by the user or produced by a bundled baseline adapter.

The long-term vision is a multimodal, object-centric world model that separates biological state from how instruments observe it. The seven-day implementation is a static, single-modality predictive observation model with a bounded search over candidate biological states. It is not a temporal, causal, or general-purpose foundation model. Missing images are not a requirement. Do not claim generality, novelty, calibrated uncertainty, or improvement until demonstrated.

**Primary question:** Does predicting how candidate nuclear configurations would appear in microscopy improve instance segmentation on held-out specimens, compared with the same candidate generator and a direct discriminative scoring model?

**Secondary question:** Does retaining competing interpretations expose errors and measurement sensitivity that ordinary hard segmentation masks conceal?

**Minimum deliverable:** source repository, trained renderer/scorer weights, runnable Python API and CLI, reproducible baseline and controlled benchmark, OME-Zarr masks and Parquet evidence tables, model card and exported example. A negative result is a valid research outcome. A trained model is a target, not a guarantee.

## 2. Related work and design decisions

| Reference | Relevant contribution | Adopt for this sprint | Defer / distinguish |
|---|---|---|---|
| [Kaizen, Majoral & Domnich (2025)](https://doi.org/10.1371/journal.pone.0313549), [project data](https://figshare.com/projects/Kaizen/238289) | VQ-VAE-based object proposals tested against image representations | Evaluate competing object configurations and accept evidence-supported edits | No VQ-VAE reproduction; focus on 3D instance edits, physical observation model and morphology sensitivity |
| [Cellulus, Wolf et al. (2023)](https://arxiv.org/abs/2310.08501), [code](https://github.com/funkelab/cellulus) | Unsupervised object-centered spatial embeddings | Represent objects and their local context; use per-instance geometry | Do not reproduce embedding clustering or unsupervised training |
| [UNSEG (2024)](https://doi.org/10.1038/s42003-024-06714-4), [code](https://github.com/uttamLab/UNSEG) | Uses nuclear and membrane evidence with a probabilistic framework | Separate observations and biological priors | No membrane/whole-cell modeling until paired annotations are available |
| [deltaMic, Ichbiah et al. (2025)](https://doi.org/10.1109/ICCV51701.2025.02505), [project](https://anshunino.github.io/projects/deltaMic/), [code](https://github.com/VirtualEmbryo/deltaMic) | Physically grounded inverse microscopy rendering from 3D geometry and point spread functions | Render candidate states through an approximate optical model | No mesh optimization; use label volumes and bounded local edits |
| [BlastoSPIM paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11574361/), [models](https://blastospim.flatironinstitute.org/html/model.html), [StarDist code](https://github.com/stardist/stardist) | Annotated 3D nuclei and trained instance segmentation baselines | Reuse a strong proposal source and benchmark | No new generalist segmentation model from scratch |
| [Cellpose](https://doi.org/10.1038/s41592-020-01018-x), [code](https://github.com/MouseLand/cellpose) | General-purpose instance segmentation | Optional second proposal source and portability test | Not mandatory for week one |

These papers support the component ideas, not a claim that their combination is novel or superior. In particular, Kaizen already performs predictive object hypothesis testing and deltaMic already separates geometry and optical image formation. The proposed contribution is a practical, algorithm-agnostic refinement layer that retains traceable alternative states and quantifies their impact on single-cell morphological profiling. A broader literature review and independent validation are required before claiming novelty. Verify licenses and weight provenance before reuse; prefer independent implementations of small components rather than integrating entire research repositories.

## 3. Hardware, resource ceilings, and operating assumptions

- GPU node: two NVIDIA B300 GPUs; verify memory, CUDA driver, PyTorch compatibility and actual device allocation. Maximum 336 GPU-hours over 168 hours.
- CPU node: 192 vCPUs; theoretical maximum 32,256 vCPU-hours. Verify RAM, local scratch, shared storage visibility, CPU quotas and network bandwidth; these are unknown.
- 7 TB shared allocation: cap week one at 2 TB, preserve 5 TB for week two. Confirm whether scratch, container layers and caches count toward quota.
- Run independent single-GPU jobs, not distributed training. BF16 autocast where stable; use FP32 for reductions and metrics. Benchmark early.
- CPU node handles downloads, manifest creation, candidate geometry, morphology, evaluation and export. Begin with 16–32 workers; increase to 64–96 only if memory and I/O permit. Set OMP/MKL/OpenBLAS threads to one per worker; bound queues and avoid oversubscription. Reserve CPU capacity for data ingestion and scoring output.
- Use a shared filesystem if available; otherwise sync manifests and sharded candidate batches explicitly. Do not assume 192 vCPUs are 192 physical cores.

| GPU activity | GPU-hour ceiling |
|---|---:|
| Setup, smoke tests, baseline inference | 32 |
| Observation renderer training and checks | 64 |
| Direct scorer and predictive scorer | 88 |
| Refinement inference and ablations | 64 |
| Replication / optional second dataset | 40 |
| Contingency and final verification | 48 |
| Total | 336 |

These are caps, not measured runtimes. Prioritize complete comparisons over GPU utilization. Stop training on day 6 to protect packaging and export.

| Storage category | Ceiling |
|---|---:|
| Source volumes and labels | 500 GB |
| Normalized/chunked data | 400 GB |
| Candidate shards and baseline predictions | 400 GB |
| Checkpoints and environments | 200 GB |
| Evaluation outputs, examples and logs | 250 GB |
| Reserve | 250 GB |
| Total | 2 TB |

Avoid materializing full volumes for every candidate. Store compact local edits and generate patches on demand. Check disk usage daily; stop writes before quota exhaustion.

## 4. Dataset strategy and leakage safeguards

Primary: [BlastoSPIM 1.0](https://users.flatironinstitute.org/~awatters/blastospim/html/series.html), fluorescence microscopy with annotated 3D nuclei. The dataset site reports 573 annotated images; many are repeated time points. Secondary: BlastoSPIM 2.0 (later-stage embryos), if specimen identities and baseline training provenance allow an honest held-out evaluation. Published models are available at the [model download page](https://blastospim.flatironinstitute.org/html/model.html).

Optional independent domain test: MaCS/LSS spheroids or ASD from [the supplied preprint](https://www.biorxiv.org/content/10.64898/2026.11.27.769674v1.full). Availability is not verified. ASD is useful for real acquisition variation, but not a dependency. Do not download CHAMMI-75 for this sprint: cell crops without matched dense instance labels or paired observations are not the best fit. Revisit CHAMMI-75 for future representation learning.

Day 1: download 3–5 small annotated volumes spanning different specimens; verify native axes, voxel sizes, label coverage, checksums and terms. Expand to a target 30–100 volumes across as many independent specimens as practical, not a fixed quota. Use published specimen-level splits where sound; otherwise define grouped train/validation/test splits before fitting. Keep all frames and acquisitions of one embryo together. Target at least 3 independent test specimens if available; report actual counts and limitations. If the pretrained StarDist baseline has seen a test specimen, exclude that specimen from the primary test or train a baseline only on the locked train split. Do not call overlapping pretrained evaluation independent. Train, calibrate and tune only on train/validation; never build candidates using ground truth at test time. Exclude unlabeled regions from losses and metrics. Use raw data at inference, never reference annotations.

Fallback: if BlastoSPIM download fails by hour 6, use a small verified annotated fluorescence dataset already accessible to the team, preserving the same experiment. If only 2D labels are accessible, implement 2D with the same interfaces, explicitly report the scope reduction. No optional dataset chase beyond six hours.

## 5. Architecture: biological state, observation and inference

```mermaid
flowchart TD
    I[Observed microscopy volume] --> B[Baseline segmentation]
    B --> H[Candidate object states: keep / split / merge / boundary edit]
    H --> R[Predict observation from geometry and acquisition metadata]
    R --> S[Score predicted versus observed evidence]
    I --> S
    H --> S
    S --> D{Accept improvement?}
    D -->|yes| U[Update local state]
    D -->|no| K[Keep baseline or flag ambiguity]
    U --> O[Labels, alternatives, evidence and morphology sensitivity]
    K --> O
```

The biological state is an instance label field L plus per-object geometry, centroids, volume and adjacency. The observation state is voxel spacing, channel identity, approximate blur, intensity scale and background. Metadata that is missing must be flagged; do not fabricate microscope parameters.

### 5.1 Candidate generation (CPU)

Use existing StarDist-3D predictions, or an optional externally supplied label volume. For each local neighborhood, construct a small candidate set containing the unchanged baseline and up to 3–7 plausible edits. Generate split proposals using distance-transform peaks and watershed; merge adjacent labels using boundary distance/contact; optionally apply a one-voxel boundary adjustment if time allows. Use spacing-aware distances, deterministic tie breaking, and stable IDs. Never use shape thresholds that automatically eliminate unusual phenotypes. Include random clean regions, not just obvious errors. Keep all edits local and disjoint within an iteration. Store bounding boxes and local replacement arrays, not complete volume copies.

For training, supplement real baseline errors with synthetic splits and merges of reference masks. Include true masks and hard negatives in training only. Generate baseline predictions for training specimens without using the validation/test set. Prefer out-of-fold baseline predictions where feasible; document otherwise. Distinguish synthetic from real candidate provenance and report performance on real baseline errors separately.

### 5.2 Predictive observation model (GPU)

Start with a mask-derived renderer: instance interior, boundary and signed-distance fields plus physical spacing -> predicted normalized fluorescence. Analytic renderer uses foreground occupancy, per-channel global intensity/background and a Gaussian approximation to the point spread function (PSF). Fit parameters on training data; use a fixed metadata-based or training-derived blur at inference. Do not claim this is a calibrated physical microscope simulator.

Train a small 3D convolutional residual renderer (roughly 1–5M parameters) on clean training masks to predict image appearance, conditioned on voxel spacing and coarse acquisition metadata. Use 32x96x96 ZYX patches initially; reduce if needed. Use robust L1 loss on normalized image values plus gradient loss; assess held-out reconstruction against the analytic renderer. Limit residual amplitude and receptive field to reduce hallucinated texture. Normalize using fixed training-derived or deterministic per-image rules shared by all candidates. No raw target image, object-specific fitted intensity, or learned image encoder features may enter the renderer at scoring time: otherwise it can copy the observation or fit away incorrect geometry. Keep appearance parameters identical across hypotheses in one neighborhood. Train only on valid annotated regions; do not treat unlabeled structures as background.

A renderer that cannot beat an analytic baseline on validation may still be retained as a negative result, but use analytic rendering in the refinement fallback. Predicting appearances is independently testable; it is not merely masked pretraining.

### 5.3 Candidate scoring (GPU)

Use two small matched scoring networks with the same raw image, candidate masks, geometry, metadata and training labels. Predict local candidate quality (e.g. local panoptic quality or matched instance IoU with penalties for unmatched objects). Use regression plus pairwise ranking loss within the same neighborhood; ignore tied candidates within a small fixed tolerance. Define scores before test evaluation.

- Direct control: image + candidate mask features + metadata. Allocate zero-filled auxiliary channels so architecture and parameter count match the predictive scorer.
- Predictive scorer: same inputs plus rendered image and signed/absolute residuals from the frozen renderer.

Compare also an analytic renderer residual score without learned ranker, and a simple geometry heuristic. Normalize residual metrics across candidate sizes and penalize complexity only if validated; do not reward smoother but biologically incorrect masks. Score split/merge events with local instance matching rather than pixel overlap alone. The scorer must not receive reference labels at inference. Use an identical candidate set for every comparison.

### 5.4 Bounded refinement and abstention

Run one pass by default, two at most. Accept an edit only if its validation-tuned score improvement exceeds a threshold and it does not conflict with another accepted edit. Break ties deterministically; preserve unchanged state when evidence is weak. Recompute local labels after accepted edits. Report unsupported object count changes and distinguish model score from a probability. Calibrate a separate probability of edit benefit on held-out validation candidates only if sample counts permit; otherwise publish raw scores and ambiguity flags. Do not silently overwrite labels or replace images with predictions.

## 6. Experimental design

| ID | Method | Purpose |
|---|---|---|
| E0 | Original StarDist or supplied masks | Baseline, no refinement |
| E1 | Candidate generator + geometric / intensity heuristic | Cheap non-learning comparator |
| E2 | Candidate generator + direct learned scorer | Main matched control |
| E3 | Candidate generator + analytic rendering score | Test value of physical prediction alone |
| E4 | Candidate generator + learned renderer + predictive scorer | Omnimorphic |
| E5 | Oracle chooses best available candidate using ground truth | Offline upper bound only; never deploy |

Primary endpoint: paired difference in specimen-averaged 3D panoptic quality (IoU matching threshold 0.5) between E4 and E2 on the locked native-resolution test set. Report E4 versus E0 as practical improvement. Use the same matching implementation, valid masks, candidate search budget and downstream scorer training steps. Renderer training is extra compute; report it separately. E5 establishes whether the proposal generator can actually fix errors; a low oracle gain is a reason to improve proposals, not train a larger scorer. Optional analytic residuals fed into the matched scorer can separate learned versus analytic rendering if time permits.

Secondary: AP50/AP75 with clearly defined matching and aggregation; split/merge count, nuclear count error, matched nuclear volume and maximum physical diameter error, sphericity where surface estimates are reliable, unmatched-object rates, runtime, and peak memory. Report observed changes in morphology for accepted and rejected edits. Use physical voxel dimensions. Keep measurements of unmatched objects separate. Compare against reference labels, not the baseline as truth. Report per-specimen results and paired bootstrap intervals over specimens if sufficient independent specimens; do not bootstrap neighboring patches as independent observations. One run per method is mandatory; repeat E2/E4 with additional seeds only if time remains. Evaluate low-SNR and synthetic blur as optional strata, not the primary input requirement.

Uncertainty: for each ambiguous region retain top alternatives and the range of measured counts, volumes and diameters across them. This is candidate sensitivity, not a calibrated confidence interval or posterior. Validate whether ambiguity flags enrich for actual errors, e.g. error detection AUROC and risk-coverage curves. If alternatives exclude truth, their range can underestimate uncertainty. Do not claim biologically plausible shapes are always correct.

Suggested decision criteria (engineering targets, not promised results): E4 improves primary metric vs E2 and E0 without material deterioration of morphology; accepted edit precision >80% on validation at reported coverage if feasible. If no improvement, retain and document the negative result. Freeze thresholds before testing. A useful artifact can still be released as experimental if it fails to improve accuracy.

## 7. Seven-day critical path

| Day | CPU node (192 vCPU) | GPU 0 | GPU 1 | Exit criterion |
|---|---|---|---|---|
| 1 | Data pilot, manifests, splits, metric tests, pipeline | Baseline inference | Renderer/scorer smoke tests | Real aligned image/labels and repeatable inference |
| 2 | Baseline candidates, synthetic edits, oracle evaluation | Renderer pilot and training | Direct scorer pilot | Candidate oracle gain and usable checkpoints |
| 3 | Hard negative sampling, evaluation fixtures | Finish renderer and freeze | Train direct scorer | Renderer comparison and direct baseline |
| 4 | Build local edit reconciliation and output writers | Train predictive scorer | Validate direct scorer, analytic scores | End-to-end E0–E4 on validation |
| 5 | Validate morphology, tune abstention on validation | Predictive scorer final run | Inference and ablations | Freeze models, configs, thresholds and manifests |
| 6 | Locked test metrics, paired reports, artifact sync | Final test inference | Final test inference / replication | Complete benchmark, start off-cluster export |
| 7 | Package, fresh-environment test, checksums and report | Smoke inference only | Contingency / smoke inference | Usable release and verified off-cluster copy |

Work in parallel; cap each job and checkpoint on time. CPU preprocessing can run while GPUs train, but only consume completed immutable shards. No architecture expansion after day 4. Do not use the second week to finish this sprint.

Hard gates:
- Hour 6: data and shared path verified, CUDA smoke test, estimate download/egress and patch throughput; switch dataset or environment if blocked.
- Hour 24: baseline prediction and reference metrics on a real volume; if StarDist/TensorFlow is incompatible with B300, use a separate CPU environment or a verified PyTorch Cellpose/watershed fallback, and label baseline accordingly.
- Hour 48: real and synthetic candidates with measurable oracle headroom. If insufficient, prioritize split/merge generation over renderer complexity.
- Hour 72: renderer and direct scorer checkpoints; if neural renderer fails, retain analytic renderer and compare predictive features to direct scoring.
- Hour 96: complete validation run of E0–E4; if delayed, reduce patches/epochs and disable boundary edits, second pass, and external data.
- Day 5 end: freeze experiment. Day 6: off-cluster copy begins; day 7: verification and release. If transfer bandwidth is low, prioritize code, weights, manifests, metrics, and one example rather than raw data.

## 8. Research software interface and output contract

```python
from omnimorphic import Omnimorphic

model = Omnimorphic.from_pretrained("./omnimorphic-nuclei-v0.1")
result = model.predict(image, axes="ZYX", voxel_size_um=(1.0, 0.2, 0.2),
                       initial_labels=None)  # or supply external instance labels
result.labels               # uint32 ZYX; 0 background
result.objects              # Arrow table
result.hypotheses           # Arrow table; region-local alternatives
result.save("result/")     # OME-Zarr + Parquet + JSON
```

Example API is a proposed interface, not currently implemented. Input is a complete 3D nuclear fluorescence image; accept NumPy or Zarr arrays. Future CZYX multichannel input is reserved, not supported until validated. If voxel size is missing, permit pixel-space segmentation with explicit warning; do not report physical volumes. Keep the source image unchanged and reference its URI/checksum.

```text
result/
  image.ome.zarr/              # original image or documented external reference
    labels/baseline/           # baseline instance labels
    labels/omnimorphic/        # selected instance labels
  evidence.zarr/               # optional ROI predicted observations and residuals
  alternatives.zarr/           # local candidate masks indexed by hypothesis ID
  objects.parquet              # final objects and measurements
  hypotheses.parquet           # candidates, actions, scores, decisions and ROI
  object_lineage.parquet       # old-to-new IDs after split/merge
  run.json                     # versioned schema, provenance, axes, config
```

Use OME-NGFF labels for full-volume masks with valid axes and coordinate transforms; use ordinary Zarr for ROI alternatives and residuals, with explicit offsets and axes, not pretend they are registered full images. Use one supported OME-NGFF version with tested reader round-trip. Use PyArrow/Parquet for tables, stable string IDs for run/region/hypothesis and uint32 image labels; final object identity is (image_id, label_id). Preserve ID mappings for split/merge. Do not assume a custom OME-Arrow extension is necessary. Export compatible tables for CytoTable or CP-Anywhere later. No native graph database required.

Required fields:
- objects: image_id, label_id, centroid_z/y/x, volume_voxels, volume_um3 (nullable), max_diameter_um (nullable), review_flag, region_id (nullable). Optional morphology features include documented surface-area-based sphericity.
- hypotheses: image_id, region_id, hypothesis_id, parent_hypothesis_id, action (keep/split/merge/boundary), ROI offsets and extent, raw_score, renderer_residual, accepted, reason, mask_reference, candidate_count, candidate_volume_summary. Retain keep candidate and accepted edit; raw scores are not probabilities. Record optional calibrated score distinctly.
- object_lineage: image_id, old_label_id, new_label_id, action, region_id, overlap_voxels. Handle deleted and created objects explicitly with nullable IDs.
- run.json: input URI/checksum, model weights checksum, baseline identity/version, package commit, dataset provenance, config, seed, spacing, units, normalization, hardware, runtime, schema version, warnings. Explicitly label synthetic observations as predictions.

Candidate sensitivity is region-level when split/merge changes identity; report per-object ranges only for consistently matched objects. Do not force a volume confidence interval on an object with no correspondence. For week one, adjacency and containment graphs are not required; object lineage is enough. Add optional graph edges in later releases.

## 9. Implementation and packaging

```text
omnimorphic/
  pyproject.toml
  Makefile
  README.md
  PLAN.md
  configs/{pilot,baseline,renderer,scorer,refinement}.yaml
  src/omnimorphic/{data,baseline,candidates,render,score,refine,metrics,io,cli}.py
  tests/
  reports/
```

Use PyTorch, NumPy, SciPy, scikit-image, Zarr/ome-zarr, PyArrow and safetensors. Pin tested versions in a lockfile and capture the container digest. Keep StarDist in a separate environment if needed. Prefer a small codebase, simple configuration and CLI, no distributed framework, no custom CUDA kernels or new storage standard.

Make targets: `setup`, `smoke-test`, `data-pilot`, `data`, `baseline`, `candidates`, `train-renderer`, `train-direct`, `train-predictive`, `validate`, `evaluate`, `report`, `export`. Each target is resumable, writes immutable run IDs and logs, checks inputs before GPU allocation, and refuses to overwrite test results without explicit intent. Add CLI `omnimorphic segment --image ... --weights ... --output ...` with optional `--initial-labels`.

Checkpoints: resumable training state separately from inference-only SafeTensors weights, configuration and preprocessing parameters. No unsafe pickle requirement for inference. Package baseline adapter requirements, model card, example invocation and weight download or local path. Test a fresh CPU-only install for I/O and candidate operations, and GPU inference from exported weights without training data. Target GPU inference on CoreWeave and document tested hardware; CPU model inference is optional, not a guarantee.

Tests: synthetic touching spheres with anisotropic spacing; identity-preserving keep action; split/merge and conflicting edits; background and empty volumes; image/label alignment; renderer not reading observed pixels; specimen disjointness; exact repeatability of candidate generation; morphology units; OME-Zarr round-trip; table IDs and lineage integrity; checkpoint resume. Include a synthetic example in repository if licensing prevents redistribution of real images.

## 10. Release checklist and boundaries

- [ ] Public or internally shareable code repository with pinned environment and license decision.
- [ ] Inference weights, config, preprocessing metadata, checksum and model card.
- [ ] End-to-end example from complete image to segmentation, alternatives and evidence tables.
- [ ] Locked specimen split manifests, data licenses, provenance and baseline weight provenance.
- [ ] Benchmark E0–E4 and oracle, per-specimen metrics, morphology errors and uncertainty limitations.
- [ ] Failure cases: rejected edits, incorrect confident edits, and missing candidate hypotheses.
- [ ] Reproducible report with actual GPU-hours, CPU time, storage and runtimes.
- [ ] Verified off-cluster artifact copy and fresh-load test before access expires.

Out of scope: temporal prediction, biological perturbation simulation, general multimodal training, whole-cell and organelle segmentation, full CHAMMI-75 ingestion, mesh rendering optimization, extensive hyperparameter search, production deployment, and decision-model ensemble training. Reserve those for future work. The natural next step is paired-channel nuclear/membrane observation prediction from a shared biological state, followed by external modality testing; only claim multimodal capability once demonstrated.

## 11. Risks and interpretation

The observation inverse problem is non-identifiable: different object configurations may produce nearly identical blurred images. Rendered image agreement is evidence, not proof of biological correctness. Training on normal shapes may suppress unusual or perturbed morphology; preserve a no-edit option and report performance by shape/density strata. Synthetic candidate errors may be easier than real errors; use real baseline candidates for the primary evaluation. Pretrained baseline data overlap can bias results; audit it before test. Dataset availability, download size, CPU RAM, I/O, GPU compatibility and storage retention remain unmeasured. No full external reproduction of Kaizen, Cellulus, UNSEG or deltaMic is promised in one week. Their cited public methods inform the design; the plan does not establish a complete novelty review.

**Release claim if successful:** Omnimorphic v0.1 is a research prototype for evidence-supported nuclear segmentation refinement using explicit forward observation prediction and competing object hypotheses. It produces standard segmentation labels and traceable alternative interpretations for morphological analysis. Its broader multimodal world-model vision remains a research agenda.
