# Virtual cameras on ScanNet-GSReg

The RGB-D estimator is an independent control using RootSIFT and a 3D similarity consensus fit. It has no GaussReg network or checkpoint. Both sides use complete PLY models in the official test frames. The solver never reads cameras.json, original images, overlap labels, or a relative pose. The benchmark wrapper applies each side's prescribed frame change to the PLY before computing camera locations. It uses the ground truth only for evaluation.

## Running the comparison

Use a separate GPU environment. The reference host used Linux, RTX 3090, CUDA toolkit 12.6, Python 3.10, PyTorch 2.11.0+cu126, gsplat 1.5.3, OpenCV 4.11.0, plyfile 1.1.3, NumPy 1.26.3, PyYAML and SciPy 1.15.3. Install CUDA-enabled PyTorch and the matching compiler first. For a conda CUDA toolkit, make sure the compiler can find cuda_runtime.h and libcudart, e.g. via CPATH and LIBRARY_PATH pointing to the include and lib directories under $CONDA_PREFIX/targets/x86_64-linux. The first render may compile gsplat. The optional GPU stack does not replace requirements.txt for the main method.

From the package root, set SCANNET_ROOT to the directory containing test/ and test_transformations.npz. PAIRS/scannet is the sampled benchmark directory described in EXPERIMENTS.md. Use only trusted files with the benchmark loaders.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=/path/to/fresh-virtual-output
python -m experiments.views.check_views_gpu
python -m experiments.views.virtual_views "$SCANNET_ROOT" "$OUT"
python -m experiments.views.virtual_views "$SCANNET_ROOT" "$OUT" --bounded
python -m experiments.views.verify_virtual "$PAIRS/scannet" "$OUT"
# Check the saved poses without a GPU or image dependencies in the core environment
python -m experiments.views.verify_virtual "$PAIRS/scannet" reference
```

Both runs are resumable per scene. Start with a new output directory if the code, models or settings change. Keep all pairs. Different rasterizer builds and SIFT versions can alter the matches. The verifier recomputes official errors from all 328 poses, then compares decisions with the archived direct estimate. It reports the number of successes unique to each approach and the number of final scales below 0.1. It does not require the same estimates on other hardware.

## Settings

- The center is the coordinatewise median of all Gaussian centers in the test frame. D is the Euclidean distance between their 5th and 95th percentile vectors. Six views look along the signed coordinate axes. The 42-view set includes the first six and six directions from each of six offsets at 0.08 D along those axes.
- Render 512-square RGB and expected depth with gsplat, using the constant spherical harmonic term, focal length 230.4 pixels, clipping distances 0.01 D and 3 D. Extract SIFT with nfeatures=480 and contrastThreshold=0.02 on grayscale at opacity above 0.8. Back-project with expected depth at the nearest pixel. Normalize descriptors by L1 norm then take the square root.
- Pool by map. Rank mutual nearest neighbors by the squared nearest/second-nearest distance ratio. Keep the first match per 0.003 D voxel on both sides, up to 800. Draw 8,192 triples with replacement for each rank cutoff of 32, 100, 300 and 800, clipped to the available count. Reject degenerate triples. Score with a truncated quadratic at 0.015 times the target extent. Refit three times on inliers. The fallback for insufficient support to generate a proposal is identity.
- virtual.csv uses unrestricted positive scales. After observing small-scale solutions in the first scenes, we added bounded.csv as a diagnostic using the direct solver's [0.4, 2.5] proposal interval. Refits can leave that interval. Both variants use the same seeds and are reported separately.

## Synthetic GaussReg inputs only

```bash
python -m experiments.views.prepare_virtual_gaussreg "$SCANNET_ROOT" "$OUT/synthetic" scene0707_00
```

This optional export writes 42 RGB JPEGs, camera records and a depth array for each side. The native coordinate convention is restored because the [refine loader](https://github.com/GAP-LAB-CUHK-SZ/GaussReg/tree/refine) applies benchmark transformations itself. Use a fresh output destination. Do not replace the original dataset files. This preparation step does not run or validate GaussReg inference. Official model weights and separate coarse estimates are needed for that experiment.

## GaussReg inference with virtual views

Use a fresh, trusted copy of the [refine branch](https://github.com/GAP-LAB-CUHK-SZ/GaussReg/tree/05f4669b44b7518d24c801ce8016c5405360ae6c). The adapters import and execute the external network and test code. Build its geotransformer.ext for the running Python and PyTorch versions. The external configuration creates output directories inside its own checkout. The reference run used the GPU stack above, Open3D 0.19.0, fpsample 1.0.2, easydict 1.13, Pillow 12.3.0, PyYAML 6.0.3 and tqdm 4.70.0. The checkout, weights, RGB-D data and compiled binaries are excluded from this package.

Download both checkpoints from the authors' README. Place coarse_registration.pth.tar and fine_registration.pth.tar in WEIGHTS. SHA-256 digests in gaussreg_virtual.py identify the two files used here. Both state dictionaries must load strictly. Use absolute paths for all variables.

```bash
# In a clean external clone, with the GPU environment and CUDA toolkit active
(cd "$GAUSSREG" && git checkout 05f4669b44b7518d24c801ce8016c5405360ae6c && python setup.py build_ext --inplace)
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Optional identical-input check after the scene0707_00 export above
python -m experiments.views.check_gaussreg_gpu "$GAUSSREG" "$WEIGHTS" "$OUT/synthetic/test/scene0707_00"
python -m experiments.views.gaussreg_virtual "$GAUSSREG" "$WEIGHTS" "$SCANNET_ROOT" "$OUT/run"
python -m experiments.views.gaussreg_shared "$GAUSSREG" "$WEIGHTS" "$SCANNET_ROOT" "$OUT/run" "$OUT/shared"
python -m experiments.views.verify_gaussreg "$PAIRS/scannet" "$OUT/run/gaussreg.csv" "$OUT/shared/shared.csv"
# Saved-pose audit using only the core environment and the frozen pair files
python -m experiments.views.verify_gaussreg "$PAIRS/scannet" reference/gaussreg.csv reference/shared.csv
```

Each run caches completed predictions by scene. Use a fresh OUT when changing inputs or code. The first script accepts --scene scene0707_00 for a single pair. Rerun without that flag for the full CSV. Seeds come from the scene name. Sampling, GPU kernels and Open3D consensus can vary across installations.

1. **Coarse.** Use the upstream opacity and coordinate-percentile filters, farthest-point sampling up to 30,000 per side, SH colors, volume normalization, default neighborhood limits and the released coarse model. Invert the independent map normalizations before refinement. Ground-truth arguments in the network loaders are replaced by identity matrices. Only benchmark frame changes are applied to construct each side.
2. **Independent cameras.** Render the 42 views described above on each side separately. Save temporary JPEGs at quality 98, depth and native camera parameters. Use the authors' inline view-selection block, splitting the visibility warp into batches of 24 to limit GPU memory. Use its five selected entries per side, including any repeated indices. The fine network receives 256-square inputs. No recorded pose, photograph or real depth map is read.
3. **Shared cameras.** Use the same saved coarse estimate to bring the source into the target frame before rendering. Both maps use the target's 42 poses. The renderer converts those poses and depths back into native units for the external loader. The selection code and network remain unchanged. The candidate cameras are shared, but the selected indices need not be identical.
4. **Scoring.** The final matrix is the predicted increment times the coarse matrix. A nonfinite or nonpositive-determinant increment cannot define a proper similarity. Store the coarse pose in those cases and flag invalid_delta=1. Keep other increments regardless of error. The verifier reports aggregate results with fallback and a separate joint_no_fallback count treating invalid increments as failures. Identity returns leave the coarse pose unchanged. joint_changed counts only successes with a valid nonidentity increment. All three conditions include all 82 pairs. These are local adaptations and do not reproduce the original image-assisted protocol.

Recreate the supplementary comparison on the three fixed scenes with the core environment and Matplotlib.

```bash
python -m experiments.analysis.figure7 "$PAIRS/scannet" reference "$OUT/VirtualViews.pdf" --virtual
```

The plotted centers are the same samples as in the main figure. The networks and the renderer consume their own inputs described above. The figure applies their saved transformations to the common display samples.
