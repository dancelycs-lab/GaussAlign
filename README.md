# GaussAlign

**Attribute-Aware Sim(3) Registration of Independently Optimized 3D Gaussian Splatting Maps**

GaussAlign estimates the scale, rotation and translation that align a source 3D Gaussian Splatting map to a target map. It runs on a CPU without training, an initial pose, source images or camera parameters.

## Register two maps

From the repository root, install the package and pass the **target first**, followed by the source. Both inputs must be binary 3DGS PLY files.

~~~bash
python -m pip install .
gaussalign target.ply source.ply --out results/aligned
~~~

The output directory contains the transformed source map in **source_aligned.ply** and the source-to-target transformation in **transform.json**. The core package requires Python 3.10 or later, NumPy and SciPy.

## Reproduce Tables IV–X

The repository includes per-pair measurements, so you can check the paper tables without a dataset download or GPU. Run these commands from the repository root in a clean environment. The reference runs used Python 3.10.21 on Linux.

~~~bash
python -m pip install -r requirements.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python reproduce.py report --out results/tables
~~~

The report computes seven tables from the [paper records](reference). It checks the errors and success thresholds and writes one CSV per table. Omit the output option to print the tables without writing files. See the [table index](docs/TABLES.md) for the source of each result.

## Run the estimator on benchmark pairs

**Independent and controlled objects.** If you have the companion object archive, copy its inputs/, object_pairs/ and OBJECT_DATA.txt into the repository root. The archive provides six optimized maps and 50 fixed pairs. Data and pretrained models are separate from this repository.

~~~bash
sha256sum -c objects.sha256
python reproduce.py objects --workers 4 --out results/objects
~~~

**ScanNet-GSReg and GSA.** Obtain the scenes from the [ScanNet-GSReg](https://github.com/GAP-LAB-CUHK-SZ/GaussReg) and [GSA](https://github.com/BGU-CS-VIL/GSA) providers. Follow the [input preparation guide](docs/EXPERIMENTS.md#build-inputs-if-starting-from-plys) to build samples from the original maps.

~~~bash
# ScanNet-GSReg only
python reproduce.py scannet --pairs pairs --samples rebuilt --workers 4 --out results/scannet

# All four suites, including the object maps
python reproduce.py all --pairs pairs --samples rebuilt --workers 4 --out results/rebuilt
~~~

Use only trusted NPZ files. Their metadata contain serialized Python objects. Choose a new output directory for each run. The runner checks input fingerprints, then compares each seed, success decision and error with the selected reference. See summary.csv and the per-pair CSVs in the output directory.

| Samples | Independent | Controlled | GSA validation | ScanNet-GSReg |
|---|---:|---:|---:|---:|
| Paper arrays (default) | 20/20 | 30/30 | 13/13 | 61/82 |
| [Linux PLY rebuild](reference_linux) | 20/20 | 30/30 | 12/13 | 62/82 |

Small differences in covariance values during PLY decoding can change the selected pose. Use **--samples paper** for the original sampled arrays and **--samples rebuilt** for inputs regenerated on Linux. The [experiment guide](docs/EXPERIMENTS.md) explains these differences and how to evaluate other inputs.

## Implementation and experiments

- [Core registration](src/gaussalign) and [tests](tests)
- [Benchmark builders](experiments/data), [evaluation](experiments/benchmarks) and [analysis](experiments/analysis)
- [External baselines and timing](docs/BASELINES.md) and [virtual views](docs/VIRTUAL_VIEWS.md)

The [MIT license](LICENSE) covers this implementation. Companion data, external datasets, models and third-party code retain their respective terms.
