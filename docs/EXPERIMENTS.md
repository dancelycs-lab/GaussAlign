# Experiment guide

[Quick start](../README.md) · [Table index](TABLES.md) · [External baselines](BASELINES.md)

This directory is standalone. It contains the registration implementation, deterministic benchmark builders, the original and additional evaluation adapters, tests and per-pair reference results. It does not include scenes, trained third-party models or third-party source. Run all commands on Linux from the root of the checkout, one level above docs/.

## Check the installation and inspect reported results

Use Python 3.10.21 with the pinned core dependencies. Use a fresh environment if the optional baselines require incompatible binary dependencies.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python -m experiments.analysis.check reference
```

The tests include a synthetic registration with unknown correspondences. The last command summarizes saved measurements without running estimators. Reference CSVs contain no images, input point samples or model weights. The metric audit below recomputes the official errors from estimated transformations and user-provided test data.

For Table VI, run `python -m experiments.analysis.summarize_timings` to check all 14 sets of 82 measurements. See [the timing protocol](BASELINES.md#table-vi-timing-protocol) for hardware, timing boundaries and commands.

For Table X, run `python -m experiments.analysis.overlap_analysis reference`. The script matches 82 pairs and their seeds across `scannet.csv`, `components.csv` and `gaussreg_sampled.csv`. Gains and losses compare the full and center-only attribute descriptors. The two methods in the shared-success count are GaussAlign and the GaussReg coarse model on matched samples. Median rotation errors include failures. The last column counts successful pairs for which both the reference and final scales lie outside the voting interval.

For Supplementary Table XI, run `python -m experiments.analysis.overlap_analysis reference --branches`. Counts refer to the selected pose after the coverage gate. Both commands use only the Python standard library and the saved results.

## Paper samples and rebuilt samples

The paper's primary results use the archived sampled arrays. Running the estimator on those arrays under Linux reproduces all 145 original GaussAlign decisions. Regenerating the same pairs from PLYs on Linux can change floating-point attributes before registration. Both evaluations use the same settings for every scene.

| Input | Reference | ScanNet | GSA | Independent | Stress |
|---|---|---|---|---|---|
| Original frozen NPZs | reference | 61/82 | 13/13 | 20/20 | 30/30 |
| Linux PLY rebuild | reference_linux | 62/82 | 12/13 | 20/20 | 30/30 |

For the extended shell workflow below, the default is reference_linux. For original samples, pass reference as the third argument to reproduce.sh. Never choose a reference by the observed success count. Each inputs.csv lists SHA-256 fingerprints over numerical inputs and seed only. The shell workflow warns on an input mismatch and reports numerical and decision differences at the end. The Python runner stops before registration if the inputs differ. Main-paper baseline comparisons use only the original samples.

## Re-run the experiments

Use **trusted** NPZ files only. Pair metadata uses NumPy object serialization. The four folders under PAIRS must contain the complete fixed sets, with the original filenames and seeds.

| Folder | Pairs | Data and interpretation |
|---|---:|---|
| independent | 20 | Two separately optimized source/target map pairs, ten pose trials per object |
| stress | 30 | Two maps, three controlled overlap levels, five seeds |
| gsa | 13 | Same-object GSA/Objaverse development data, disjoint view blocks |
| scannet | 82 | ScanNet-GSReg official test pairs, 4,500 samples per side |

```bash
# Example for original samples. For Linux PLY inputs, replace reference on the shell line with reference_linux.
PAIRS=/path/to/pairs
OUT=/path/to/new-output
WORKERS=4 bash reproduce.sh "$PAIRS" "$OUT" reference
python -m experiments.analysis.audit "$PAIRS/scannet" reference
python -m experiments.benchmarks.run_scannet_official --config configs/scannet_official_test.yaml \
    --data "$PAIRS/scannet" --out "$OUT/original"
python -m experiments.analysis.figure7 "$PAIRS/scannet" reference "$OUT/Fig7.pdf"
```

Use the audit and plotting commands only with the archived inputs matching reference. The first command reruns the default method, paired graph and vote ablations, source thinning, the candidate audit and eleven one-at-a-time changes. It compares decisions and errors to saved rows with 1e-5 absolute and relative tolerance. The official evaluator separately runs ICP, geometry-RANSAC, FPFH-RANSAC and GaussAlign. To run a single suite, use e.g. `python -m experiments.benchmarks.run_suite scannet "$PAIRS/scannet" "$OUT/new.csv" --workers 4`. Figure 7 uses three input pairs and the supplied estimates. Install Times New Roman to match the paper typography. The plotting script uses a serif fallback if the font is unavailable. See [BASELINES.md](BASELINES.md) to recompute additional estimates.

The single-branch covariance weight is 1.4. Other descriptor branches use 0 or 0.5. The high-coverage gate uses 0.75. All default method parameters are shared across sets. The sensitivity tests in src/gaussalign/settings.py and experiments/benchmarks/run_suite.py alter one choice per run. Pair workers are independent and nearest-neighbor queries use one worker. Runtime is excluded from regression checks.

### Build inputs if starting from PLYs

After extracting the companion object data, set the two external dataset roots described below.

~~~bash
export SCANNET_ROOT=/path/to/scannet_gsreg
export GSA_ROOT=/path/to/objaverse
export PAIRS="$PWD/pairs"
bash prepare.sh "$PAIRS"
~~~

Use data from the original providers under their terms. Use the companion object archive for the original PLYs and the fixed independent and stress pairs. Exact archived sensitivity medians are supplied separately in the original run records. Retraining a scene can change those results. This package does not train Gaussian models.

- [ScanNet-GSReg](https://github.com/GAP-LAB-CUHK-SZ/GaussReg) requires the official test transformations and both A and B folders for each scene. Set SCANNET_ROOT to the parent of test/ and test_transformations.npz. The builder uses test/SCENE/{A,B}/output/point_cloud/iteration_10000/point_cloud.ply. Camera and image entries in metadata are for visualization only.
- For [GSA](https://github.com/BGU-CS-VIL/GSA), set GSA_ROOT to the extracted objaverse directory containing data/OBJECT/world_frame_transforms.json and models/OBJECT_block{0,1}/. Use the 13 complete A/B objects in the reference file.
- Place each original optimized point_cloud.ply in inputs/{lego_source,lego_target,robot_source,robot_target}/. The two stress-test PLYs go in inputs/{lego,robot_scene}/. Each brace denotes alternative directory names.
- Individual builders can also run separately, e.g. `python -m experiments.data.build_scannet_official_benchmark --root "$SCANNET_ROOT" --out "$PAIRS/scannet"`. Floating-point variation in PLY decoding, random sampling and ties may change some estimates. The reference results use the archived samples.

### Optional object data and Supplementary Table IV

The optional companion archive contains six optimized object PLY files and 50 fixed object pairs. Copy inputs/, object_pairs/ and OBJECT_DATA.txt from the extracted folder to the repository root. The object archive has separate attribution in OBJECT_DATA.txt. It contains no ScanNet or GSA scenes, source photographs, or pretrained models.

From the code root, after setting PYTHONPATH and the thread limits above, verify the 56 files and evaluate the object suites independently of external datasets.

~~~bash
sha256sum -c objects.sha256
mkdir -p results
python -m experiments.benchmarks.run_suite independent object_pairs/independent results/independent.csv --workers 4
python -m experiments.benchmarks.run_suite stress object_pairs/stress results/stress.csv --workers 4
~~~

The default rows give 20/20 and 30/30 respectively. The independent run also measures source thinning. Only use trusted object archives because the NPZ metadata are serialized Python objects.

Supplementary Table IV and Fig. 2 describe a separate sweep at **fixed 50% overlap**. The six factors have 25 settings in total. Two objects and five seeds give ten runs per setting for each method, including repeated default configurations. The 500 rows contain 250 single-branch GaussAlign runs and 250 FPFH-RANSAC runs. The separate 30-pair overlap experiment is in Supplementary Table III.

The following commands read the archived measurements. They recompute the success decisions from saved errors, check the settings and trial identifiers, and report per-setting success percentages, median errors and mean milliseconds. The first file supplies the accuracy columns. The time column in Supplementary Table IV uses the separate single-core measurements in reference/robustness_timings.csv. The reference_linux folder records the separate PLY rebuild. The comparison counts changed decisions, with errors summarized from the first path given on each command line.

~~~bash
python -m experiments.analysis.summarize_robustness reference/robustness.csv --compare reference_linux/robustness.csv --timings reference/robustness_timings.csv
python -m experiments.analysis.summarize_robustness reference_linux/robustness.csv --compare reference/robustness.csv
python -m experiments.analysis.summarize_robustness reference/robustness.csv --method fpfh_ransac --compare reference_linux/robustness.csv
~~~

To rerun the six sweeps using the object archive, choose a fresh output path. Omit FPFH by adding --methods ours if only Table IV is needed. Rebuilt timings depend on hardware and concurrent load. They are excluded from accuracy checks.

~~~bash
python -m experiments.benchmarks.run_robustness_study inputs results/robustness.csv --workers 4
python -m experiments.analysis.summarize_robustness results/robustness.csv --compare reference_linux/robustness.csv
~~~

At source gain 0.6, single-branch success is 2/10 in both archives. The median rotation errors are 173.080 degrees for the original trials and 165.012 degrees for the Linux rebuild. At gain 0.4, they are 137.795 and 112.085 degrees. The brightness-correction experiment below has a different design and is saved in reference/controlled_gain.csv.

### Object timings

Tables IV and V use mean in-memory wall times over the fixed independent pairs, including failures. The independent_timings.csv and gsa_timings.csv files in reference/ record serial measurements on one Intel Core i7-14700KF core after one warm-up per method. The full estimator includes all candidates and selection. Supplementary Fig. 7 uses the four stage fields for the 20 single-branch rows. The separate SplatReg object API measurements in independent_splatreg.csv are excluded from direct speed comparisons. ScanNet timings are documented separately in BASELINES.md.

After extracting the object data and setting PYTHONPATH, run the following from the package directory. Use an available logical core on your machine. The GSA command needs the external GSA samples. The sensitivity benchmark generates controlled inputs from the PLYs and measures registration only.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results
taskset -c 4 python -m experiments.benchmarks.time_objects independent object_pairs/independent results/independent_timings.csv
taskset -c 6 python -m experiments.benchmarks.time_objects gsa "$PAIRS/gsa" results/gsa_timings.csv
taskset -c 10 python -m experiments.benchmarks.run_robustness_study inputs results/robustness_timings.csv --methods ours --workers 1
~~~

## Metrics and scope

For scannet.csv, RTE is relative translation after dividing each translation by its own scale, and RSE is fractional. Success requires all three errors below 15 degrees, 0.3 and 0.2. For independent, stress, sensitivity and gsa, translation uses the saved scene extent, scale error is in percent, and thresholds are 5 degrees, 0.05 and 5 percent. Do not combine the rates. GSA influenced gate selection. No post-submission diagnostics were used to retune the test method.

The density audit measures spatial support at identical retained centers. The radius ratio is taken pointwise, then summarized by medians within and across trials. A candidate passes the offline check if its residual under truth is below 0.035 times the sampled target extent. The scale audit uses the absolute log error of the extent ratio. Ground truth is used only for constructing inputs and scoring estimates or diagnostics.

### Diagnose changes after rebuilding inputs

If both sets of inputs are available, run the following command from the package root with the environment variables above. The first two paths must point to the archived and rebuilt pair directories respectively. The output file must be new.

```bash
python -m experiments.analysis.precision "$ARCHIVED" "$REBUILT" reference reference_linux "$OUT/precision.csv"
```

The script selects pairs whose default decisions differ between the two saved runs and substitutes one field at a time on both sides. See reference/precision.csv for the 18 tests. For all six pairs, substituting covariances alone reproduced the changed decision. Substituting only opacities or only scales retained the original decision. This diagnostic does not correct or discard any predictions.

## Virtual-view experiment

See [VIRTUAL_VIEWS.md](VIRTUAL_VIEWS.md) for the separate full-map RGB-D experiment, its GPU environment and an offline pose audit. This comparison does not use the 4,500-sample budget of the primary table. Synthetic GaussReg input preparation is documented separately from the independent estimator.

## Paired parameter changes

The main comparisons keep the original defaults. The separate one-factor analysis repeats the same eleven perturbations on 30 controlled trials and 82 ScanNet pairs. All 12 configurations use the same input files and seeds for each benchmark. The ScanNet analysis is post hoc. Do not select defaults from its success counts.

From the package root with the core environment, check the supplied rows or rerun the analysis on the archived inputs. The two summary commands report successes, losses and gains relative to the defaults and median errors. The second assumes that OUT contains the original outputs from reproduce.sh.

~~~bash
python -m experiments.analysis.paired_sweep reference
python -m experiments.benchmarks.run_suite scannet_sensitivity "$PAIRS/scannet" "$OUT/scannet_sensitivity.csv" --workers 4
python -m experiments.analysis.paired_sweep "$OUT"
~~~

The 984 ScanNet estimates are in reference/scannet_sensitivity.csv. Only the archived input set was used for the reported parameter analysis. Other input arrays can change the outcomes.

## ScanNet component tests and source RGB gain

Run from this directory with PYTHONPATH set as above. Use the archived samples for the reported comparison. The following audit reads the original ScanNet transformations and checks the 1,558 stored poses, including the matched GaussReg run. It also checks the 80 controlled decisions against stored errors. It needs no GPU.

```bash
python -m experiments.analysis.verify_components "$PAIRS/scannet" reference
```

To recompute the tables, choose a fresh OUT for each change to the samples or settings. Completed poses are cached by file name. The controlled experiment reads inputs/lego/point_cloud.ply and inputs/robot_scene/point_cloud.ply and runs five seeds per object. These rebuilt runs reproduce the reported controlled success counts. The original error medians in Supplementary Table IV can differ.

```bash
python -m experiments.benchmarks.components "$PAIRS/scannet" "$OUT/components" --workers 4
cp "$OUT/components/components.csv" "$OUT/"
python -m experiments.benchmarks.controlled_gain inputs "$OUT/controlled_gain.csv" --workers 4
```

For the matched coarse model, use the external repository, checkpoint and GPU environment specified in [VIRTUAL_VIEWS.md](VIRTUAL_VIEWS.md). The loader uses archived coordinates, opacity and DC RGB multiplied by 255. Native sampling and directional color extraction are bypassed. Use the final command in the core environment. For a CPU-only rerun with the archived pairs, copy reference/gaussreg_sampled.csv into OUT in place of the first two commands.

```bash
python -m experiments.baselines.gaussreg_sampled "$GAUSSREG" "$WEIGHTS" "$PAIRS/scannet" "$OUT/sampled"
cp "$OUT/sampled/gaussreg_sampled.csv" "$OUT/"
python -m experiments.analysis.verify_components "$PAIRS/scannet" "$OUT" --reference reference
```

The audit compares full, no_graph and no_vote against the archived per-pair results. A Linux PLY rebuild has different inputs and can fail that check. For a new input set, use its matching scannet.csv from run_suite.py as the reference and regenerate all predictions. Report differences separately.

The center_only variant keeps neighborhood geometry and the seven center attributes, dropping the 21 quartiles. Individual descriptor deletions keep attribute weights in refinement. The spatial_refit variant retains robust geometric refinement. The xyz_bank variant also drops all descriptor attributes. The ungated variant ranks the same five candidates without the high-coverage override. The corrected rows estimate one median brightness ratio from the two maps. They are diagnostic and never used in the default estimator.

## Matching diagnostics and paired errors

From the package root, use the core CPU environment and PYTHONPATH above. The first command needs only the reference CSVs. The second checks archived input hashes, recomputes matches, verifies the three sets of saved estimates against all 82 reference poses and writes one row per weight and pair. It reuses the full-bank registration outcomes in scannet_sensitivity.csv. Use run_suite.py as described above to regenerate those outcomes.

```bash
python -m experiments.analysis.matching_diagnostics reference
python -m experiments.analysis.matching_diagnostics reference --pairs "$PAIRS/scannet" --out "$OUT/matching.csv" --workers 4
```

The single branch uses k=16, covariance weight 1.4 and RGB weights 2.0, 2.5 and 3.0 in separate runs. The first pool follows mutual matching or fallback. The second follows graph filtering. Each fraction divides the number of center residuals below 0.035 times the sampled target extent under the reference pose by the size of that pool. We take the median across pairs. Ground truth enters only after both match sets have been selected. This diagnostic allows neighboring samples on the same surface to count as consistent. No shared primitive identities are required.

The final lines summarize the full method, matched-input GaussReg coarse and native GaussReg coarse. The three counts in each list refer to RRE, RTE and RSE, in that order. All comparisons use unrounded per-pair errors. The rotation error share sums RRE for pairs at or above 15 degrees and divides by the sum over all 82 pairs. This statistic describes the effect of large errors on the mean. All failures remain in the comparisons.
