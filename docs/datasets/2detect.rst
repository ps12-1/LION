2DeteCT
=======

A dataset of **measured** CT data for machine learning: fan-beam sinograms of
5,000 slices of 109 objects (fruit, nuts and other materials), each measured
in three modes, with reference reconstructions and segmentations (Kiss et al.,
"2DeteCT - A large 2D expandable, trainable, experimental Computed Tomography
dataset for machine learning", Scientific Data, 2023). It is distributed on
Zenodo.

============  ==========  ==========  ===============
              mode1       mode2       mode3
============  ==========  ==========  ===============
Tube voltage  90 kV       90 kV       60 kV
Tube power    3 W         90 W        60 W
Filter        Thoraeus    Thoraeus    none
Meaning       low dose    high dose   beam hardening
============  ==========  ==========  ===============

Download and prepare
--------------------

Downloading takes a few hours:

.. code-block:: bash

   python LION/data_loaders/2deteCT/download.py
   python LION/data_loaders/2deteCT/pre_process_2deteCT.py

The first writes ``LION_DATA_PATH/raw/2detect``, the second
``LION_DATA_PATH/processed/2detect``; the raw folder can then be deleted.

In LION
-------

The loader is ``LION.data_loaders.deteCT.deteCT``. Its parameters
(``deteCT.default_parameters()``) choose:

- **the modes**: ``input_mode`` (the measurements) and ``target_mode`` (the
  reference reconstruction), mode2 for both by default;
- **the task**: "sino2recon" (sinogram, reconstruction) and others, e.g. for
  segmentation;
- **the split**: samples in order, 80%, 10%, 10%;
- **corrections**: flat- and dark-field correction and the log transform, on
  by default;
- **added noise** (``add_noise``, ``noise_params``): Poisson noise and
  cross-talk on top of the measured sinograms, as Kiss et al. (2024) did.

``deteCT.get_default_geometry()`` is the scan's geometry: fan beam, 3600
angles over 360 degrees, a 956-pixel detector (2× subsampled), 1024×1024
images.

.. note::

   The data were acquired with **two detectors**: samples 1–63 with one,
   64–109 with the other, which gets about a third of the photons at the same
   settings. Split in order, the validation and test sets are all from the
   second detector and the training set mostly from the first. The data
   record lists each sample's detector, and ``noise_params.I0`` can be one
   value per detector (``deteCT.noise_parameters()``).

.. note::

   **Lava stones** are in all three sample mixes. They are much denser than
   the fruit and nuts, and the reference segmentation has no class for them
   (label 4 is every sample-mix object). Two columns of the data record say
   where they are, found in each slice's mode2 reconstruction by
   ``LION/data_loaders/2deteCT/find_lava_stones.py`` (object pixels above a
   brightness threshold, Otsu's 0.003884, in blobs of at least 30 pixels):

   - ``lava_pixels``: how many pixels of the slice are lava (0: none found);
   - ``has_lava``: ``lava_pixels > 0``.

   **The threshold is not validated**: it hasn't been checked by eye. With it,
   226 of the 5,000 slices have no lava. Select slices with ``query``, alone
   or with the other columns:

   .. code-block:: python

      parameters.query = "not has_lava"
      parameters.query = "lava_pixels < 200"  # small detections allowed
      parameters.query = "detector == 1 and not has_lava"

   The query is applied before the split, so the split is made over the
   samples that have such slices.

   The only **metal** in 2DeteCT is titanium prosthesis screws, in the
   out-of-distribution slices (5971–6070 by the paper's table, which leaves
   5921–5970 and 6071–6120 unassigned). LION downloads those slices but
   doesn't preprocess or load them. Slices 1–5,000 have none.

.. code-block:: python

   from LION.experiments import ct_experiments, deteCT_benchmark

   # LION's experiments, on the measured data (only the angles the scan has)
   experiment = ct_experiments.clinicalCTRecon(dataset="2DeteCT")

   # the 2DeteCT benchmark paper's experiments
   experiment = deteCT_benchmark.LimitedAngle90CTRecon()

   training = experiment.get_dataset("train")

Two sets of experiments use it: LION's (``ct_experiments``, with
``dataset="2DeteCT"``: clinical dose is the measured mode2, extremely low dose
mode1; the low-dose experiments have no measured equivalent) and
those of the 2DeteCT benchmark paper (``deteCT_benchmark``: Kiss et al.,
"Benchmarking learned algorithms for computed tomography image reconstruction
tasks", 2025), which reproduce it and are not changed.
