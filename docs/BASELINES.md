# Additional ScanNet-GSReg comparisons

Use the **same** 82 NPZ files for every method. Each adapter exports source-to-target scale, rotation and translation, then computes errors with experiments/benchmarks/run_scannet_official.py. No video, image, camera or test pose is supplied to a solver. Failures stay in the denominator. These comparisons are configuration-specific. See the timing protocol below for the scope of the Time column in Table VI.

## Environment

Export PAIRS and OUT as absolute directories, set PYTHONPATH to the absolute src/ directory, and set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Install optional dependencies only in the environments that need them. The reference run used Linux x86-64. No third-party system, binary, checkpoint or library is bundled.

- SHOT uses PCL 1.14.0, g++ 13 and pkg-config. Use [PCL](https://github.com/PointCloudLibrary/pcl) with features and filters.
- [TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus) uses the teaserpp_python 1.1.0 bindings.
- [SplatReg](https://github.com/Archerkattri/splatreg) 1.4.0 uses PyTorch 2.11.0, Open3D 0.19.0 and NetworkX. The MAC comparison uses that package's Sim(3) adaptation, not the original SE(3) binary.
- [DualReg](https://github.com/LJY1229/DualReg) uses source revision 4760096149ee3ef7a437ada1ef7d070e2d210d5f. Set DUALREG to its checkout. The helper compiles the solver units in a temporary directory excluding two unused includes (igraph and PCL visualization). It does not change solver code or access the upstream test labels.
- For [FCGF](https://github.com/chrischoy/FCGF), use checkout 499813ea35f57d885cbc3458cd74fc57dae860c7 with the wcn/ converter and features module. Set FCGF to its root. Place official 3DMatch weights in weights/fcgf-3dmatch.pth. The adapter checks SHA-256 a23cfd3d33b5aef2bd2518a51d16acb5a78e554ea89c0d32f052f99b86178e32. The CUDA adapters used an RTX 3090, PyTorch 2.11.0, WarpConvNet 1.8.2+torch2.11cu130, CUDA 13 runtime and the [TurboReg](https://github.com/Laka-3DV/TurboReg) turboreg_gpu 1.0 binding. The learned comparison is an adaptation of a 3DMatch model to sparse Gaussian centers.

## Commands

Run each block with its corresponding dependencies. Use a fresh output directory. Only the SplatReg script resumes completed scene JSON files. Never mix checkpoints from different inputs or settings.

```bash
mkdir -p "$OUT/bin"
g++ -std=c++17 -O2 experiments/baselines/shot.cpp -o "$OUT/bin/shot" $(pkg-config --cflags --libs pcl_features)
python -m experiments.baselines.compare_shot "$PAIRS/scannet" "$OUT/bin/shot" "$OUT/shot.csv" --workers 4
python -m experiments.baselines.compare_teaser "$PAIRS/scannet" "$OUT" --workers 3
bash experiments/baselines/build_dual.sh "$DUALREG" "$OUT/bin/dual"
python -m experiments.baselines.compare_consensus "$PAIRS/scannet" "$OUT" "$OUT/bin/dual"
python -m experiments.baselines.compare_fcgf "$PAIRS/scannet" "$FCGF" "$OUT"
python -m experiments.baselines.turbo_gaussian "$PAIRS/scannet" "$OUT/turbo_gaussian.csv"
python -m experiments.baselines.compare_splatreg "$PAIRS/scannet" "$OUT/splatreg" --workers 2
cp "$OUT/splatreg/per_pair.csv" "$OUT/splatreg.csv"
cp "$OUT/original/per_pair.csv" "$OUT/original.csv"
python -m experiments.analysis.audit "$PAIRS/scannet" "$OUT"
python -m experiments.analysis.figure7 "$PAIRS/scannet" "$OUT" "$OUT/Fig7.pdf"
```

The original/per_pair.csv file comes from the official evaluation command in EXPERIMENTS.md. To verify an existing result set without recompiling any external solver, invoke audit.py with reference as its second argument. GPU kernels and randomized external solvers may vary between versions. No ground-truth filtering is used to discard ambiguous results.

## What is held fixed

- SHOT and FCGF feed the FPFH baseline backend. Nonfinite or empty descriptors do not enter matching. SHOT uses normals from 24 neighbors and a radius of three times the median 24-neighbor radius. FCGF uses median-centered coordinates with robust extent four, a 0.025 voxel grid and the original 3DMatch checkpoint.
- TEASER++ takes FPFH or Gaussian matches, with scale estimation and a target-frame noise bound of 0.035 times the extent. MAC takes the same Gaussian candidates, with median ratio scale initialization and similarity refit. Its flag records clique truncation.
- DualReg and TurboReg estimate rigid poses in separately normalized frames. The adapter takes normalized residuals below 0.10 or the 20 smallest if fewer than three pass. It fits a weighted Sim(3) to the corresponding original points. DualReg flag and TurboReg fallback record this fallback. Native rigid method results must be labeled separately.
- SplatReg takes Gaussian means, linear scales, quaternions, opacities and colors. It runs on CPU with init=features, transform=sim3, quality=low. Ambiguous cases remain in all aggregates.

## Table VI timing protocol

Run `python -m experiments.analysis.summarize_timings` to verify the 1,148 records in `reference/timings.csv` and print the mean seconds per pair in table order. The GaussAlign confidence interval uses the 2.5th and 97.5th percentiles of 10,000 bootstrap means over the 82 pairs, in sorted order with seed 42. Each pair contributes once, including failures. Time in Table III rounds the same mean to one decimal.

The Linux workstation used an Intel Core i7-14700KF. FCGF, TurboReg and GaussReg used an RTX 3090. Each method except SplatReg processes one pair at a time after one untimed call on the first pair. Independent jobs can occupy separate CPU cores. GPU methods ran in sequence. The timer starts with two sampled maps in memory and ends with the estimated pose. It includes descriptor construction, matching, fitting, refinement where applicable and the subprocess overhead of the SHOT and DualReg adapters. It excludes input file access, model loading and accuracy scoring. CUDA synchronization brackets each GPU measurement.

SplatReg (‡) uses the 82 recorded CPU API durations from `reference/splatreg.csv`. These include feature initialization and Sim(3) estimation, exclude adapter conversion and were collected while processing multiple pairs concurrently. CPU contention can affect these times. Do not use them to infer a serial speed ratio.

For new measurements, use the archived arrays and build both binaries as above. Set GAUSSREG and WEIGHTS as described in VIRTUAL_VIEWS.md. The core environment used NumPy 2.2.6 for the first command group, including DualReg. The optional group used NumPy 1.26.3. Both used Python 3.10 and SciPy 1.15.3. Set CPU to a single available logical CPU. Reuse the same output directory across environments. Run the SplatReg command above on the same host for the final aggregation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
CPU=4
# Core environment with PCL and the optional DualReg and MAC dependencies
taskset -c "$CPU" python -m experiments.benchmarks.time_scannet "$PAIRS/scannet" "$OUT/times" icp geometry_ransac ours fpfh_ransac shot dual --bin-dir "$OUT/bin"
# Optional solver and GPU dependencies
taskset -c "$CPU" python -m experiments.benchmarks.time_scannet "$PAIRS/scannet" "$OUT/times" teaser_fpfh teaser_gaussian mac
for method in gaussreg_sampled fcgf turbo turbo_gaussian; do
    taskset -c "$CPU" python -m experiments.benchmarks.time_scannet "$PAIRS/scannet" "$OUT/times" "$method" --fcgf "$FCGF" --gaussreg "$GAUSSREG" --weights "$WEIGHTS"
done
python -m experiments.analysis.summarize_timings --runs "$OUT/times" --splatreg "$OUT/splatreg.csv" --save "$OUT/timings.csv" > "$OUT/summary.csv"
```

The accuracy columns use the original estimates in the individual method CSVs. The summary compares the timing runs with those decisions. FCGF changed from failure to success on scene0720_00, giving five successes in the timing run versus four in the accuracy evaluation. GPU estimates may vary even when the joint decision is unchanged. The distributed files retain both sets of results.
