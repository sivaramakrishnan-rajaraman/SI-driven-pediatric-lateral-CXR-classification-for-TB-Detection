# Pediatric lateral chest radiograph TB classification

This repository separates the study's DPN-68 training, validation and inference code, frozen-prediction statistical analysis, and EigenCAM visualizations. It contains code and configuration placeholders. It does not include patient data, images, predictions, annotations or model weights. The evaluated diagnostic classes are **TB** and **Normal**.

The study is an internal evaluation. Its disease-subgroup evaluations share the same Normal participants. External testing was not performed. Browser-based inference, which is maintained separately, does not establish external validation or provide direct access to restricted data or weights.

## Files and execution boundaries

| File | Purpose |
| --- | --- |
| `train_val_infer.py` | DPN-68 model and data definitions, five-fold training, validation diagnostics, optional all-fold test diagnostics, and explicitly selected-checkpoint inference |
| `statistical_analysis.py` | CPU-only analysis of frozen predictions, paired reader comparisons, conservative confidence bounds, agreement and exploratory decision curves |
| `eigencam_visualizations.py` | EigenCAM generation and optional reader-box drawing on existing heatmaps |
| `requirements.txt` | Direct dependencies, with recorded statistical versions pinned and unverified training/CAM versions left unpinned |
| `.gitignore` | Excludes local data, weights, outputs, environments and credential files |

Each script has an execution guard and requires an explicit command. Importing the model definitions does not start training, run inference, seed an experiment or create study outputs. The visualization script imports `TBModel` from the training module. The statistical module is independent of PyTorch. The scripts do not upload results or publish a repository.

## Environment and installation

The saved statistical run recorded Python 3.9.22 and the following versions. The separate numerical verification used Python 3.12.14 and the same five calculation-library versions. Matplotlib's version comes from the saved run record.

| Package | Recorded version | Evidence |
| --- | --- | --- |
| NumPy | 2.0.2 | Saved run and numerical verification |
| pandas | 2.2.3 | Saved run and numerical verification |
| SciPy | 1.13.1 | Saved run and numerical verification |
| scikit-learn | 1.6.1 | Saved run and numerical verification |
| statsmodels | 0.14.5 | Saved run and numerical verification |
| Matplotlib | 3.9.4 | Saved run |

The manuscript reports PyTorch 2.7.0. A complete original training/CAM environment record is unavailable. The versions of torchvision, timm, PyTorch Lightning, torchmetrics, Albumentations, OpenCV, grad-cam and torchsummary have not been established. The requirements file leaves this group unpinned. It is a dependency inventory with partial version constraints, not a reproduced environment lock. Installing it has not been tested as a complete training/CAM environment.

Create and activate an isolated Python environment before installation. Select a Python version compatible with the recovered training/CAM stack. Install the appropriate PyTorch build for the operating system and GPU, then install the requirements:

```sh
python -m pip install -r requirements.txt
```

Use the [official PyTorch installation records](https://pytorch.org/get-started/previous-versions/) when matching torch, torchvision and a CUDA build. They list torchvision 0.22.0 with torch 2.7.0. This is a documented compatibility pairing, not evidence that this torchvision version was used in the study. No CUDA build is assumed here. The [grad-cam distribution](https://pypi.org/project/grad-cam/) provides the `pytorch_grad_cam` import. IPython is unnecessary for these command-line entry points. A detector or web application is not included, so their dependencies are outside this file.

Recover and record the missing training/CAM versions before claiming reproduction of that environment. No dependency installation, release-script execution, import test, compilation, linting or generated-code analysis was performed during packaging.

## Image inputs and configuration

The classifier consumes the prepared, anatomically cropped images used by the study. Detector training and cropping are separate upstream work. The classifier script does not regenerate the physical folds, offline auxiliary images or detector crops.

The source folder names are retained as internal encodings:

| Folder | Numeric label | Display label |
| --- | --- | --- |
| `normal` | 0 | Normal |
| `normal_not` | 1 | TB |

Both bacteriologically confirmed and clinically diagnosed TB use label 1. Preserve these folder meanings. A generic physical layout is:

```text
path/to/physical/split/root/
  fold_0/train/{normal,normal_not}/
  fold_0/val/{normal,normal_not}/
  ...
  fold_4/train/{normal,normal_not}/
  fold_4/val/{normal,normal_not}/
  test/{normal,normal_not}/
```

Replace placeholders with authorized local paths when executing the code. No private input filename or reader name is needed in a release file. Keep local configurations and outputs outside the repository.

## Training and checkpoint use

The retained configuration uses DPN-68 (`dpn68.mx_in1k`), 224-by-224 images, two classes, dropout 0.3, batch size 64, two workers, learning rate 0.00005, 64 maximum epochs and early-stopping patience 10. AdamW uses weight decay 0.0001 with cosine annealing. The DPN model retains the source's conditional final 3-by-3 convolution and classification head. Its `pretrained=True` backbone construction may retrieve public pretrained weights if they are not cached.

The training loader reads grayscale images, expands them to three channels, applies CLAHE with probability 0.5, resizes with OpenCV INTER_AREA and applies ImageNet normalization. Validation and selected-checkpoint inference omit CLAHE. The weighted sampler uses inverse class-frequency weights, replacement and one sample per training file per epoch. It is used for training only. The loss is the retained unweighted one-hot negative log-likelihood. Physical folds are supplied, not generated.

The command entry point sets seed 42 before the selected action and preserves the source TF32, cuDNN and float32-matmul settings. Training uses one GPU and `bf16-mixed` precision. Repeating this seed does not reconstruct a consumed notebook random state or establish identical results across hardware and package versions.

```sh
python train_val_infer.py train --split-root path/to/physical/split/root --test-dir path/to/test/directory
python train_val_infer.py validate --split-root path/to/physical/split/root --test-dir path/to/test/directory
```

Training retains one checkpoint per fold using the minimum monitored validation loss. The study author manually compared the five retained models and selected the lowest-validation-loss checkpoint across folds. The evaluated model was code fold 1, or one-based Fold 2. This repository does not automate that across-fold decision. Supply the already selected checkpoint explicitly:

```sh
python train_val_infer.py infer --split-root path/to/physical/split/root --test-dir path/to/test/directory --checkpoint path/to/checkpoint.ckpt --prediction-output path/to/predictions.csv
```

Inference loads that checkpoint without retraining or ensembling. It retains CUDA bfloat16 autocast, converts logits to float32, saves the class-1 Softmax probability, and obtains binary calls from logit argmax. Equal logits select index 0, Normal. The output columns are `original`, `y_true`, `model_pred` and `model_prob`. The wrapper saves probabilities with 17 significant digits and refuses to overwrite an existing prediction output.

The optional `diagnose-folds` action runs the separate source all-fold test diagnostic. Its direct loader and float16 inference path differ from selected-checkpoint inference. It is not an ensemble and does not select the reported model. Validation and all-fold diagnostics scan sorted checkpoint filenames within each fold and retain the first strict minimum of the rounded filename loss. Equal rounded losses retain the first matching filename. This filename comparison cannot reconstruct a full-precision across-fold selection record. Training's checkpoint callback monitors the unrounded logged loss.

Training and diagnostic outputs are written beneath the configured split root, as in the source. Use an authorized working layout when intentionally running them. Programmatic use of the all-fold diagnostic also requires its module-level output, model and test globals to match the supplied configuration. The command entry point sets those globals together.

## Frozen-prediction statistical analysis

The statistical entry point reads saved predictions and metadata. It does not load a model for computation, choose a checkpoint, tune a threshold or infer missing identities. The checkpoint path is used for provenance hashing when available.

```sh
python statistical_analysis.py --predictions path/to/predictions.csv --metadata path/to/metadata/file.csv --split-root path/to/physical/split/root --checkpoint path/to/checkpoint.ckpt --reference-results path/to/reference/results/directory --output-dir path/to/output/directory
```

The prediction table requires `original`, `y_true`, `model_pred` and `model_prob`. Numeric labels are 0 for Normal and 1 for TB. `model_prob` is the continuous TB score, without prior rounding. Reader calls can be supplied as cached `rad1`, `rad2` and `rad3` columns. The generic metadata mappings in `SR_READER_SOURCE` are `reader_1_prediction`, `reader_2_prediction` and `reader_3_prediction`. Supply the same authorized calls under those generic column names when metadata calls are present. The engine checks cached calls against them.

Metadata requires `original`, `PID`, `Type` and `MC_status`. `View=LAT` is used when available. Otherwise the source's LAT filename-marker rule applies. `Type` accepts TB/case and Normal/control encodings recognized by the retained normalizer. TB rows require `MC_status` values `Confirmed` or `Unconfirmed`. These source codes mean bacteriologically confirmed and clinically diagnosed TB, respectively. The generated verification table retains `Control` as an internal diagnostic-subgroup code for Normal rows. `PID` is needed for local one-child checks. No actual identifiers or records are included here.

The engine normalizes basename keys, requires a one-to-one metadata join, rejects duplicate test identifiers and stops on unmatched images, conflicting labels, incomplete reader calls or invalid probabilities. Frozen binary predictions must agree exactly with `model_prob > 0.50`. An exact 0.50 score maps to Normal in this check. Floating-point argmax and serialized-score comparisons can differ at a boundary, and the retained code stops on a mismatch instead of reclassifying a child. The configured test expectation is five Normal participants. Other counts come from the inputs.

The full cohort and the two TB subgroups reuse the same Normal rows and selected predictions. They are related evaluations. Bootstrap sampling preserves all evaluator calls for each sampled child, stratifies by reference class, uses 5,000 replicates and derives cohort-specific generators from `SeedSequence([1337, cohort_index])`. The order is full cohort, bacteriologically confirmed subgroup, then clinically diagnosed subgroup. Undefined bootstrap estimates are excluded per statistic and valid replicate counts are reported.

The main interval methods are:

- Sensitivity and specificity: two-sided 95% Clopper-Pearson intervals.
- Balanced accuracy and Youden index: transformations of two 97.5% exact component intervals, giving conservative joint-component bounds.
- Model AUC: the empirical continuous-score AUC with the derived fixed-threshold bounds `[Lse*Lsp, 1-(1-Use)*(1-Usp)]`. These are not DeLong or conventional rank-specific AUC intervals. Readers provide binary calls and have no continuous-score AUC estimate.
- Paired comparisons: unchanged model-minus-reader effects, discordant counts and exact two-sided McNemar accuracy and sensitivity tests. The primary Holm family contains 18 tests across three readers, three cohorts and two outcomes. Holm3 and separate Holm9 results are retained. Effect bounds are not Holm-adjusted simultaneous intervals or inversions of the tests.
- Agreement: pairwise Cohen kappa, Fleiss kappa and retained agreement proportions, with the implemented undefined-value and bootstrap handling. Collapsed empirical intervals do not establish population certainty.

Decision curves classify model scores with `>= p_t`, preserving the distinct binary-inference boundary. The curve grid is 0.01-0.99 in 0.01 increments. The separate table grid is 0.05, 0.10, 0.15, 0.20, 0.25 and 0.30. The retained strategies include threshold-varying model calls, fixed-0.50 model calls, the readers, treat-all and treat-none, plus paired model-reader differences. Conservative bounds are pointwise. Default prevalence is the sampled case fraction. Optional prevalence scenarios remain empty. These exploratory estimates do not establish prospective clinical utility or external generalizability.

### Required reference results and outputs

The saved-point gate remains enabled with its source tolerance of `1e-12`. This runtime legacy comparison is separate from the audit policy requiring exact integer counts and explicit full-precision difference reporting. Do not disable the gate to compensate for unavailable inputs. The reference directory must contain the original aggregate outputs, not newly generated revised results. For each internal cohort key `All`, `Confirmed` and `Unconfirmed`, the retained gate expects:

```text
metrics/metrics_summary.csv
stats/paired_stats.csv
dca/decision_curve.csv
dca/net_benefit_table.csv
agreement_exp1/agreement_metrics_long.csv
fig_agreement/reader_agreement_stats.csv
```

An existing difficulty table is checked when present. The original full-precision reference files and identifying metadata are not supplied in this repository, so the full driver cannot be reproduced from the included files alone. These relative names are engine-generated aggregate schemas, not private input filenames.

The physical split check expects five folds and the shared test directory. An optional lineage table, supplied with `--lineage path/to/metadata/file.csv`, requires `image`, `PID` and `source_original`. The engine records unresolved ancestry and stops on identified protected-partition overlap. No missing ancestry is reconstructed. Keep `validation_selection_csv=None`. That retained dormant option checks a historical Youden-J table and is not the approved manual minimum-validation-loss selection procedure.

Each statistical run creates a new timestamped output directory with main and supplemental metric tables, paired comparisons, agreement intervals, decision-curve tables, bootstrap arrays, method specifications and provenance records. CSV calculations retain full precision. Apply four-decimal decimal half-up rounding only when preparing publication displays. Do not round scores before classification or reuse displayed-value subtraction as a full-precision calculation.

Runtime outputs can contain identifiers or deidentified participant-level predictions, including within the locally generated review archive. They remain local and are excluded by `.gitignore`. Diagnostic plotting in this module is the source plotting routine. It is not the separately approved final submission DCA layout renderer and does not replace the final figures.

## EigenCAM and reader overlays

Use the same model definition and explicitly selected checkpoint. Supply train, validation and test image roots separately. The historical visualization source paired code-fold-1 weights with code-fold-0 development image folders. These are independent configuration choices. The package does not silently move images to a different fold.

```sh
python eigencam_visualizations.py generate --cache-root path/to/cache/directory --split-root path/to/physical/split/root --checkpoint path/to/checkpoint.ckpt --train-dir path/to/train/directory --validation-dir path/to/validation/directory --test-dir path/to/test/directory --output-dir path/to/output/directory
```

Cache paths are configured before model-library imports for this command. No token or credential is included. Importing the module does not create cache directories. Programmatic use must configure caches before importing model libraries if cache routing is required.

The generator selects TB-folder images only. It retains the source torchvision resize/tensor/normalization path, which differs from the classifier's Albumentations preprocessing. Do not substitute one for the other. It first tries strict checkpoint loading, then retains the source `strict=False` fallback with logging. A successful fallback is not evidence that every weight matched. Preserve and inspect the load log when evaluating outputs.

EigenCAM is class-agnostic. The target-layer selection, per-image 99.5th-percentile normalization, resizing, smoothing and continuous blending are retained. The default 0.70 threshold is used for masks, contours and boxes, not the continuous overlay. The maximum overlay alpha is 0.42, with luminance preservation enabled. Colors are relative within each image. They are not comparable activation magnitudes across children, diagnostic probabilities or validated lesion-localization scores.

Generation writes heatmaps and masks, with optional contours and bounding-box images, under a model/method/fold directory. Runtime names retain local image stems and therefore belong outside this repository. Reader overlays can be drawn separately:

```sh
python eigencam_visualizations.py overlays --heatmaps-root path/to/existing/heatmaps/directory --annotations-root path/to/annotations/directory --output-dir path/to/output/directory
```

The heatmap root contains `train/heatmaps`, `val/heatmaps` and `test/heatmaps`. Annotations use generic reader folders `reader_1/txt`, `reader_2/txt` and `reader_3/txt`. Each annotation file matches an image stem and supplies four whitespace-separated pixel coordinates `x1 y1 x2 y2`, with an optional text label. A configured reader alias may precede the coordinates. Commas and brackets are not accepted coordinate delimiters. The retained parser rounds coordinates, removes duplicate boxes, clips partially visible boxes and records malformed or rejected entries. Missing annotations are recorded and are not interpreted as negative readings. The source overlay mode can overwrite images in its configured output directory, so select a separate output directory for each review.

The overlay action does not recompute CAMs or alter their blending. Reader aliases preserve the original reader order, color assignments and dash phases. No reader names or annotations are included.

## Reproducibility and access limits

Earlier verification reproduced the approved statistical functions from the available deidentified export. Counts, observed points, tests and compared resampling summaries agreed with the revised saved results within the documented verification scope. Some deterministic confidence-bound endpoints differed at floating-point precision while their four-decimal displays agreed. That work did not run these separated release scripts or establish original participant identity, complete auxiliary-image lineage, remote checkpoint ancestry or exact historical CAM-panel ancestry.

The new files have not been executed, imported, compiled, linted or tested end to end. Source-block preservation checks and a release-content privacy inspection were completed. Recovering the remaining environment and input evidence is necessary for a full reproduction claim. Packaging does not resolve scientific limits from the five Normal participants, selected case mix, source confounding, reference-label uncertainty, asymmetric reader/model inputs or absent external testing.

Internal patient data, linked predictions and annotations cannot be released or provided on request under the stated restrictions. No institutional access-request route exists. Detector and classifier weights are restricted. The separate application can retrieve restricted weights at runtime for inference, which does not permit direct public weight downloads or patient-data access. No access route or release commitment is created here.

This local package has not been published and has no remote configured. No license or reuse terms have been assigned. Publication and release terms require separate author approval.
