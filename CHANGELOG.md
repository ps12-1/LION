# Changelog

What changes in each release of LION. Each release has the sections below
that apply; the newest is first. Until a release, changes go under
**Unreleased** (the template, at the end of this file, is copied there after
each release).

## Unreleased: 1.0.0

LION's first stable release. From 1.0, a model or experiment saved with 1.0
loads in any 1.x, and a parameter missing from an older file means the old
behaviour.

## 0.3.0 (8 December 2026)

Since 0.2.0, most of LION has been reviewed, fixed and made consistent; it
gained what research needs to be repeated (records, evaluation and
publishing), and TIGRE became its CT backend, with tomosipo an optional
install. Nothing is backwards compatible yet: files saved with 0.2.0 don't
load, and results change (TIGRE, the fan presets' detector rows,
`power_method`, Parker weights on limited-angle fan-beam problems: see
Changed). The next release is 1.0.

### Added

- **Parker weights in FDK** for short fan-beam scans (#410): TIGRE's
  weights and scaling, on by default as in TIGRE's own `fdk` (fan beam, TIGRE
  backend, angles covering less than a full circle: `is_short_scan`);
  `parker=False` turns them off, a number sets the smoothing parameter q of
  Wesarg et al. **Changes FDK on limited-angle fan-beam problems** (LIDC-IDRI
  limited angle, 2DeteCT's limited-angle experiments; TIGRE warns there that
  the scan is shorter than pi plus the fan angle). The 2DeteCT paper script's
  FBP keeps them off, as the paper's.

- **TIGRE is LION's CT backend** (3.3.2 or later; LION installs 3.3.3 from
  TIGRE's prebuilt wheels on Linux x86-64 and ARM64, and Windows x86-64): projection,
  backprojection, autograd (TIGRE's PyTorch bindings) and FDK, on the
  tensors' GPU. tomosipo is the other backend, chosen per geometry
  (`geometry.backend = "tomosipo"`) or operator
  (`CTProjectionOp(geometry, backend="tomosipo")`); the backend is saved with
  the geometry, so records say which one made a result, and loading uses it
  again. `Operator.backend` says which library computes an operator.
  `LION.operators.ct.tigre_algorithm` runs any of TIGRE's algorithms
  (`tigre.algorithms`) on LION's sinograms and geometry.
- **SIRT, TV-min and NAG-LS in torch, on the CT operator**: ts_algorithms'
  `sirt`, `tv_min2d` and `nag_ls` (new in LION: `LION.operators.ct.nag_ls`,
  least squares by Nesterov's accelerated gradient), step for step, now for
  any backend, on the sinogram's device. TV-min divides the operator by
  `power_method`'s norm, and NAG-LS takes its step from its square (as
  FISTA): within 0.3% of ts_algorithms' estimates. NAG-LS starts from
  `x_init` when given (ts_algorithms' ignored it).
- **LION runs on Python 3.11 to 3.14** (it needed 3.10 to 3.12): TIGRE's
  wheels cover 3.11-3.14 (3.10 reached its end of life in October 2026);
  LION installs numpy 2 (`numpy>=2,<2.5`, now a core dependency: LION
  imports it); nothing needs numpy 1.x any more (tomosipo 0.7 supports it).
- **LION's CT geometry follows TIGRE's conventions**, whatever the backend:
  at angle 0 the source is on +x (it was tomosipo's -y), counter-clockwise;
  tomosipo's operator gets the angles + pi/2. The same angles now describe
  views a quarter turn earlier: full scans give the same images, simulated
  sinograms start a quarter turn later, and the limited-angle presets cover
  an arc rotated by 90 degrees. 2DeteCT's angles are converted
  (`-linspace + pi/2`, was `+ pi`), so its sinograms and reconstructions
  don't change.
- **Records** (`metadata.md`; #271–#298, #311, #312):
  - every saved model is a spec (the call that makes it again), read with
    torch's safe loader;
  - the data record (experiment, dataset, samples), the training record
    (solver, optimizer, scheduler, seed, losses, initial weights) and the
    environment record (LION's code, packages, machine);
  - `instantiate()` and `parameters_from_file()` on every base class;
  - reconstructors save their own record; a fine-tuned model records its
    original;
  - records are named `*.lion.json` (LION's, not to be edited); each holds
    its content's hash, and a model's `.pt` the hash of its `.lion.json`: an
    edited file, or a `.lion.json` and `.pt` not saved together, give a
    warning (#396).
- **Evaluation** (`LION.evaluation`; #282–#284, #370): `Evaluation` on a test
  set, `Comparison` against a baseline (with checks for data leakage by
  patient, another problem or other code), tables and figures.
- **Publishing** (`LION.package`; #292, #295): `publish` a trained model with
  its experiment, data, solver and test; `load`, `build`, `train_again`.
- **Reproducible randomness** (#277, #280, #291): simulated noise seeded per
  sample; a training seed; initial weights that can be made again;
  `deterministic` training.
- **Operators** (#327–#333): operator parameters make their operator
  (`operator_params` everywhere; for CT, the geometry); each operator gives
  its default reconstruction; `autograd()`; splitting of the measurements for
  Noise2Inverse and Sparse2Inverse with any operator; `LION.operators.ct` and
  `LION.operators.pcm`.
- **Reconstructors** (#286–#288): made with operator, model and parameters,
  then run; `ForwardReconstructor`; PnP with HQS, a starting image and a
  weight relative to the operator (#229, #252, #375).
- **Training** (#341, #342, #347): learning-rate schedulers;
  `model_regularization` for every solver, with Jacobian penalties for PnP
  denoisers; `GaussianDenoiserSolver` trained as in the literature.
- **Models**: `TorchModel`, any torch module as a LION model (#316); GSD with
  any denoiser (#315, #317, #323); a model's own initial reconstruction
  (#321); `DRUNet.pretrained()`, the authors' weights (#365); a model's
  normalisation is a parameter (#287); `cite()` on every component from a
  paper (#289).
- **CT**: a geometry from any two of shape, size and spacing, checked (#271);
  the physical noise model by default, with photon counting and cross-talk
  (#248, #256); LIDC-IDRI resampled to one pixel spacing (#264); the
  experiments run on the measured 2DeteCT data (#255); the 2DeteCT benchmark
  paper's experiments (`deteCT_benchmark`, #335); the 2DeteCT data record's
  `lava_pixels` and `has_lava`, the lava stones found in each slice, to
  select slices with `query` (`find_lava_stones.py`; threshold not
  validated).
- **Documentation** (#348–#384): a docstring for every public definition; the
  site (https://cat-imaging.github.io/LION/) with 14 tutorials (the last on
  operators other than CT and sparse recovery), the API reference, "Methods
  in LION", "Datasets" (getting and preparing the data), "Records"
  (`metadata.md`) and the developer guide; eight example scripts; the
  contributor guide; `AGENTS.md`; this changelog and `CITATION.cff`.
- **TDV** (Kobler et al., 2020), the total deep variation network, back in
  `LION.models.learned_regularizer`: Kobler's regulariser (MIT licence) with
  Zakhar Shumaylov's CT data term, as LION had it in 2024, for the
  benchmark paper.
- **Paper scripts**: the noise paper's (Kiss et al., 2025; from #103): its
  eight denoisers' training and evaluation, with its U-Net.

### Changed

- **tomosipo is optional**: tomosipo, ts_algorithms and astra-toolbox are no
  longer installed with LION (nor in `env_base.yml`); the `[tomosipo]` extra
  installs them, after astra-toolbox from conda (README, "Optional: the
  tomosipo/ASTRA backend"). LION doesn't maintain them. `CTProjectionOp` no
  longer passes unknown attributes on to tomosipo's operator (`op.T`): use
  `op.adjoint`, or `op._ts` for tomosipo's.

- **`op.autograd()` returns an operator**, with the same API (`op(x)`,
  `op.adjoint(y)`) and differentiable calls, instead of the pair of functions
  `(A, AT)`. Models that differentiate through their operator
  (`_make_operator(autograd=True)`) have `self.op = op.autograd()`, and no
  `self.A`/`self.AT`; `fdk` with such an operator is differentiable. An
  operator made only of torch operations says so with `differentiable = True`.

- **`power_method` estimates the norm gradient methods see**: the square root
  of the largest eigenvalue of `op.adjoint` after `op` (it returned
  `||op.adjoint(u)||`, which is that only with an exact adjoint), and stops
  once its estimate changes by less than `tol` (10-11 iterations on CT). With
  an exact adjoint nothing changes; with CT's backprojections, the step sizes
  and scales from it (FISTA, NAG-LS, LG, LPD, PnP, TV-min, `DebiasOp`) change:
  LIDC-IDRI's preset -6% (TIGRE) or -5% (tomosipo), `Geometry.default_parameters`
  -2%, 2DeteCT +3%. Its square now matches ts_algorithms' eigenvalue
  estimates to 0.3%.
- **CT operators are TIGRE's unless a geometry says otherwise** (they were
  tomosipo's). On LION's geometries, TIGRE's projections are within 0.1% of
  tomosipo's, its backprojections within 1.5-1.7% (2DeteCT: 0.3%) and its
  FDK within 1e-4, and it is about 3 times faster (LPD's training step: 249
  to 137 ms on an RTX 4070). Models that use the adjoint (LPD, LG) train
  slightly differently. The 2DeteCT loader's own reconstructions
  (`do_recon`) are LION's NAG-LS and FDK with the dataset's operator (they
  were ts_algorithms', with tomosipo), on the dataset's device, NAG-LS's step
  computed once per dataset rather than per slice.
- **The simulated fan-beam geometries' detector rows are as high as the
  image's slice magnified to the detector** (`Geometry.default_parameters`
  and its sparse presets: 1.07 mm, was 1 mm; `LIDC_IDRI.default_geometry`:
  1.78 mm, was 1 mm). Projections, simulated data and FDK don't change; the
  backprojection (the operator's adjoint) is divided by the row height: 0.935
  times what it was for `Geometry.default_parameters`, 0.56 times for
  LIDC-IDRI's experiments, and closer to the projection's adjoint. Models and
  methods that use it (LPD, LG, PnP, AR's `estimate_alpha`, ...) give
  different results; on the demos with LIDC-IDRI, PnP-ADMM and AR gained
  0.5-1.3 dB.
- One interface for each kind of piece: models take the operator's
  parameters first (#340); solvers take one argument order (#341); metrics
  take `(x, target, reduce, batched, data_range)` (#220, #261); `verbose` 0,
  1 or 2 (#339); Python's exceptions (#344).
- `default_parameters()` lists every parameter; records say the value used,
  not "the default" (#330).
- One default device, following torch's (#223, #224); loaders return samples
  on it (#324).
- LION imports without tomosipo, mrpro or spyrit (#212, #262); no
  torchvision or kornia; dependencies trimmed; compiled packages from conda
  (#238, #257, #267).
- Tests in `pytests/`, one test per feature, run by CI on every pull request
  (#218, #239, #354).
- `MSDNet` rewritten after `msd_pytorch` (Hendriksen), the reference
  implementation, in plain torch: its architecture (biases, no batch
  normalisation, a linear output), initialisation and padding, and memory
  linear in depth instead of quadratic; on GPUs, Triton kernels as
  msd_pytorch's CUDA ones (~8x faster than plain torch at depth 100).
- Models fixed against their papers: LPD, cLPD, LG, ItNet, UNet,
  cFBPConvNet, the learned FBPs, E2I (#226–#228, #251, #253, #254, #263).
- The cLPD paper's scripts rewritten for LION's current API: a training per
  model and problem, and the evaluation of each problem.
- The 2DeteCT benchmark paper's scripts (from Max Kiss's, #104, Ferdia
  Sherry's and Zakhar Shumaylov's), for its 15 methods: training and
  evaluation on its nine problems, the PnP methods' denoisers, AR, ACR and
  TDV.
- LG has no TV gradient by default, as its paper; `tv` (`LG.lgtv_parameters()`)
  adds it (LGTV).

### Fixed

- `env_base.yml` creates on Windows: it no longer asks for patchelf, a
  Linux-only build tool nothing in LION uses (conda refused the file there).

Many bugs, found by four reviews (#212–#270) and since; the PRs list them.
Among them: saving parameters (#219), PSNR/SSIM with batch size 1 (#220),
conjugate gradient stopping (#222), the 2DeteCT splits (#245), LIDC-IDRI
patients left out (#249), validation keeping the best model for scores
(#247), `DebiasOp` (#275).
- The 2DeteCT preprocessing skipped a slice's mode folder if the folder
  existed, so a run stopped halfway through a folder left it without some
  files (e.g. `segmentation.npy`) for good. It now checks the files, and
  running it again completes the folder.

### Removed

- FBPMSDNet (#325), GSDRUNet (#315), `CTNoiseExperiment` (#337; the noise
  paper's data are a paper script), the LUNA16 code (#301), the hackathon
  scripts (#310), `setup.py` (#306), `Geometry.default_geo` (#351), the
  empty `LION.models.fully_learned`.
- `fdk`'s `differentiable` parameter: `fdk` is differentiable when its
  operator is (`op.autograd()`).
- `LION/utils/tigre_import.py`, `tomosipo_import.py`, `mrpro_import.py` and
  `spyrit_import.py`: one `import_optional(module, feature, missing)`
  (`LION/utils/optional_import.py`), with each library's install message next
  to the code that uses it.
- `LION/operators/ct/_batching.py`: each reconstruction loops over its
  samples itself.

## 0.2.0 (30 March 2026)

The last release before the 1.0 work; see the GitHub release.

<!--
Template for the next release: copy it under the heading of the release,
keep the sections that apply, one line per change with its PR.

## Unreleased: X.Y.Z

What the release is about, in a sentence or two, and what it changes for
existing results or saved files.

### Added
### Changed
### Fixed
### Removed
-->
