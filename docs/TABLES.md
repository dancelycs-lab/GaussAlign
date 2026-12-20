# From the paper to the records

[Quick start](../README.md) · [Experiment guide](EXPERIMENTS.md) · [External baselines](BASELINES.md)

Run the following from the repository root. The seven CSVs use the order of the main-paper tables. Additional columns give counts or diagnostics. See [paper_tables.py](../experiments/analysis/paper_tables.py) for all aggregations.

~~~bash
python reproduce.py report --out results/tables
~~~

| Table | Measurement | Input files in [reference](../reference) |
|---|---|---|
| IV, V | Pooled and per-object results | independent_timings.csv, independent_splatreg.csv |
| VI | 14 configurations on the same 82 ScanNet pairs | original.csv for ICP, local geometry, FPFH and GaussAlign. The ten other methods each use their own CSV. Only mean times come from timings.csv. |
| VII | Component ablations | object_components.csv, selection_controls.csv and components.csv |
| VIII | Inlier fractions before and after filtering | matching.csv and scannet_sensitivity.csv |
| IX | Density and registration | density.csv and independent.csv |
| X | Results by overlap | scannet.csv, components.csv and gaussreg_sampled.csv |

Joint success requires all three errors to fall strictly below their thresholds. For objects, the limits are 5 degrees, 0.05 of the scene extent and 5 percent. For ScanNet they are 15 degrees, 0.3 relative translation and 0.2 fractional scale error. Medians include failures. Time is the arithmetic mean in seconds. The SplatReg API measurements use a separate protocol. Timing runs can yield different estimates, particularly for FCGF, so Table VI uses archived poses for accuracy.

## Table VII and pose selection

Run the object ablations from the repository root. Use the second command only when the original GSA pairs are available. Each result includes the candidate scores and selected branch when applicable.

~~~bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.object_ablation object_pairs results/object_ablations.csv --workers 4
python -m experiments.benchmarks.object_ablation "$PAIRS" results/gsa_ablations.csv --suites gsa --workers 4
~~~

Table VII separates the effect of adding a fifth candidate from the effect of applying the coverage gate. The four-candidate set includes ICP, the k=16 branch with zero descriptor shape weight and two k=24 branches. The fifth candidate is the single Gaussian branch.

| Configuration | Independent | Controlled | GSA | ScanNet-GSReg |
|---|---:|---:|---:|---:|
| four_ungated | 20/20 | 30/30 | 12/13 | — |
| five_ungated | 20/20 | 30/30 | 13/13 | 62/82 |
| full | 20/20 | 30/30 | 13/13 | 61/82 |

On Elephant1608, the fifth candidate has the lowest score even with the gate disabled. The [object controls](../reference/selection_controls.csv) record the selected branch and candidate scores. The [ScanNet experiment](EXPERIMENTS.md#scannet-component-tests-and-source-rgb-gain) uses five candidates in both conditions. Its ungated records map to five_ungated. A dash marks a configuration that was not tested.

## Supplementary measurements

| Target | Source and commands |
|---|---|
| Table III | stress.csv for the full estimator, object_components.csv for the single branch. The three overlap levels use ten trials each. |
| Table IV and Fig. 2 | [Sensitivity sweep](EXPERIMENTS.md#optional-object-data-and-supplementary-table-iv). Accuracy uses robustness.csv, time uses robustness_timings.csv. |
| Table V | object_components.csv for the single branch and component ablations, selection_controls.csv for pose selection |
| Table VI | Stratify density.csv and independent.csv by the LEGO and Robot pair prefixes |
| Table XI | Run the branch count command below |
| Fig. 7 | [Object timings](EXPERIMENTS.md#object-timings). Average each stage across the 20 single-branch trials. |

~~~bash
python -m experiments.analysis.overlap_analysis reference --branches
python -m experiments.analysis.summarize_robustness reference/robustness.csv --timings reference/robustness_timings.csv
~~~

The [Linux rebuild](../reference_linux) contains separate records for PLY-derived inputs. The two inputs.csv files fingerprint sampled arrays and seeds. The scene data for GSA and ScanNet must be obtained separately.
