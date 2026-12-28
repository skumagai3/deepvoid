# DeepVoid

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24236525.svg)](https://doi.org/10.5281/zenodo.24236525)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24233069.svg)](https://doi.org/10.5281/zenodo.24233069)
[![Model DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24261832.svg)](https://doi.org/10.5281/zenodo.24261832)
[![Tests](https://github.com/skumagai3/deepvoid/actions/workflows/tests.yml/badge.svg)](https://github.com/skumagai3/deepvoid/actions/workflows/tests.yml)

DeepVoid labels every cell of a simulated universe as void, wall, filament or
halo with a 3D U-Net. The labels it learns are the tidal-tensor (T-web)
classification of the full matter field. The point is to recover them from
much sparser tracers, such as halos or galaxies, where the matter field is
not available.

![Dark matter, the T-web labels, sparse subhalos and the model's prediction from them](docs/figures/deepvoid_summary.png)

This repository is a rewrite of the research code behind the DeepVoid paper
([Kumagai et al. 2026, ApJ 998, 85](https://doi.org/10.3847/1538-4357/ae2c80)) and dissertation,
made to be used on other simulations. For a short introduction with no
equations, read [What DeepVoid does](docs/overview_short.md). For the physics,
methods and results in detail, read [How DeepVoid works](docs/overview.md).

## Status

- Ready: training on your own simulation, scoring, figures, and a trained
  model you can use without training
  ([doi:10.5281/zenodo.24261832](https://doi.org/10.5281/zenodo.24261832);
  `notebooks/03_use_trained_model.ipynb`).
- Tested on: IllustrisTNG TNG300-3-Dark at redshift 0, with subhalos as
  tracers. The same model also works on halos from the Bolshoi and SMDPL
  (Small MultiDark Planck) simulations without retraining.
- Experimental: redshift space, survey masks (Sloan Digital Sky Survey, SDSS,
  data release 7), galaxies picked by luminosity, a first run on the real SDSS
  galaxies, velocity-shear (V-web) labels, and void catalogs. The code and configs are here
  (`configs/research/`, `notebooks/research/`), but there are no trained
  weights for these yet.
- Not tested on: tracers sparser than $10\,h^{-1}\,\mathrm{Mpc}$. The published
  model was trained in real space and does much worse on redshift-space
  positions, so it isn't the one to use on a real survey. Check it on your own data
  before you trust it.

## Results so far

One model, trained on TNG300-3 subhalos at four mean separations at once, on
a $512^3$ grid. Scores are on a slab of the box that was never used for
training, for choosing the model or for tuning anything.

| Mean tracer separation ($h^{-1}\,\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Void against everything else, MCC | 0.918 | 0.880 | 0.825 | 0.736 |
| All four classes, MCC | 0.885 | 0.842 | 0.781 | 0.683 |

MCC is the Matthews correlation coefficient: 1 is perfect, 0 is no better
than chance, and $-1$ is complete disagreement with the truth. Runs with
different random seeds are very consistent: two retrainings match these scores
to within 0.002. The
config is `configs/research/subhalo/C_mixed_smooth2ch_depth5.yaml`. At a
separation of 10, about 27% of wall cells are still labelled void; that is
the main remaining error.

On a simulation it never saw: The same model, with no retraining, on the
whole Bolshoi box: Bolshoi halos selected the same way as the TNG subhalos,
scored against T-web labels computed from Bolshoi's own dark matter. Bolshoi
differs from TNG300-3 in cosmology, box size, mass resolution and halo
finder.

| Mean tracer separation ($h^{-1}\,\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Void against everything else, MCC | 0.913 | 0.869 | 0.813 | 0.729 |
| All four classes, MCC | 0.881 | 0.832 | 0.769 | 0.679 |

Each score in this table is within 0.012 of the TNG test slab, and the model makes the
same kinds of mistakes in about the same proportions.

<p align="center">
  <img src="docs/figures/bolshoi_slices_L3_L10.png" width="900"
       alt="A slice through the Bolshoi box at tracer separations 3 and 10: smoothed halo input, T-web truth, prediction and misclassified cells">
</p>

A slice through Bolshoi at separations 3 and 10: input, truth, prediction,
and the misclassified cells colored by their true class. All four
separations with confusion matrices are in
[docs/figures/bolshoi_slices.png](docs/figures/bolshoi_slices.png), and the
scores against separation in
[docs/figures/bolshoi_scores_vs_spacing.png](docs/figures/bolshoi_scores_vs_spacing.png).
The code is `notebooks/research/12_cross_simulation.ipynb`.

In redshift space: A survey sees galaxies at their redshift-space
positions, shifted along the line of sight by their peculiar velocities. The
same model, trained on subhalo positions moved along z by their velocities
(`SubhaloVel`, $s = x + v_z / 100\ \mathrm{km\,s^{-1}}$ in
$h^{-1}\,\mathrm{Mpc}$ at $z = 0$), with z kept as the line of sight in every
augmentation and the real-space T-web labels as the target:

| Mean tracer separation ($h^{-1}\,\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Void against everything else, MCC | 0.796 | 0.777 | 0.753 | 0.690 |
| All four classes, MCC | 0.698 | 0.677 | 0.653 | 0.595 |

Voids hold up best: void F1 is 0.90 at $\lambda = 10$ (0.92 in real space).
Halos are the hardest class (F1 about 0.41), because fingers of God stretch
them along the line of sight.

<p align="center">
  <img src="docs/figures/rsd_slices_L3_L10.png" width="900"
       alt="A slice through the TNG test slab with the line of sight vertical, at tracer separations 3 and 10: redshift-space input, real-space T-web truth, prediction and misclassified cells">
</p>

The configuration is
`configs/research/rsd/C_mixed_smooth2ch_depth5_rsd.yaml`, and
`notebooks/research/13_redshift_space.ipynb` builds the redshift-space grids
and checks them.

With an observer: In a real survey the line of sight is different for every
galaxy. To imitate that, we put an observer at the corner of the TNG box and
moved each subhalo along its own line of sight. It helps to tell the network
which direction the observer is in (four-class MCC):

| Mean tracer separation ($h^{-1}\,\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Not told the direction | 0.645 | 0.629 | 0.606 | 0.557 |
| Told the direction | 0.686 | 0.668 | 0.640 | 0.582 |

These scores use a different test region from the tables above, so the two
can't be compared directly. We also made a mock survey from SMDPL
(`notebooks/research/24_survey.ipynb`). The model does worst near the
survey's outer edge, where it mistakes the empty space outside for a void.

Void catalogs: `deepvoid.voids` turns the void cells into separate voids. In
the TNG box, for voids larger than $3\,h^{-1}\,\mathrm{Mpc}$, it recovers 68% of
the true voids at a tracer separation of 5, but only 16% at 10. At that
separation the model misses many of the thin walls between voids, so
neighboring voids get merged. `notebooks/research/18_void_definitions.ipynb`
compares these catalogs with VoidFinder and with VIDE (the Void IDentification
and Examination toolkit), using the Python version of VIDE,
[pyVIDE](https://github.com/nicosmo/pyVIDE).

We also looked for voids in the SMDPL mock survey, since a real survey is harder
than a simulation box: it has an edge, and its galaxies are in redshift space.
The figure below is one slice through the mock. It shows the true voids, the
voids DeepVoid finds, and the voids from two widely used void finders,
VoidFinder and Voronoi Voids (V²).

<p align="center">
  <img src="docs/figures/smdpl_mock_voids.png" width="900"
       alt="A slice through the SMDPL mock survey with the true voids and the voids from DeepVoid, VoidFinder and V2, one color per void">
</p>

The mock puts an observer at one corner of the box, looking out over an eighth
of the sky to $333\,h^{-1}\,\mathrm{Mpc}$ ($z = 0.114$). For galaxies we use
SMDPL's most massive halos and subhalos, keeping as many per unit volume as SDSS
has galaxies brighter than $M_r = -20$, so the voids are traced about as
sparsely as they would be in SDSS (a mean separation of
$5.5\,h^{-1}\,\mathrm{Mpc}$). Each halo is then moved along the observer's line
of sight by its own velocity, as redshift-space distortions do. It's still only
an imitation of a volume-limited sample: the halos have no luminosities, and we
left out the SDSS footprint, holes in the coverage and fiber collisions.

The voids look different from panel to panel partly because each method defines
a void differently. The true voids are regions the T-web calls void in the dark
matter, in real space, and DeepVoid is trained to find those. VoidFinder builds
voids out of large, nearly empty spheres. V² divides space into cells around the
galaxies and joins the cells around each low-density spot, so its voids reach up
to the ridges between them and include walls. DeepVoid is shown twice, once with
only the halos inside the survey and once with the whole box. It misses almost
none of the larger true voids (effective radius above
$10\,h^{-1}\,\mathrm{Mpc}$) completely, but it joins more than half of them to a
neighbor.

VoidFinder (El-Ad & Piran 1997; Hoyle & Vogeley 2002) and V² are run with the
Void Analysis Software Toolkit ([VAST](https://github.com/DESI-UR/VAST); Douglass
et al. 2022). VoidFinder uses VAST's default settings. V² uses VAST's SDSS DR7
settings, with voids joined and dropped by the rules of VIDE (Sutter et al.
2015).

The code that finds these voids and draws the figure is in this repository, in
the Jupyter notebook
[`34_survey_voids.ipynb`](notebooks/research/34_survey_voids.ipynb).

The real SDSS galaxies: We ran the model trained through the SDSS mask on the
real thing, 113,495 galaxies from data release 7 out to $z = 0.106$, with no
retraining. Splitting its void cells into separate voids gives 875 with an
effective radius above $10\,h^{-1}\,\mathrm{Mpc}$.

Nobody knows the true voids here, so we compared with two things. One is the
void catalogs already published for this part of the sky (Douglass, Veyrat &
BenZvi 2023): DeepVoid calls 82% of the volume inside VoidFinder's voids void,
and 43% of the volume outside them. The other is a map of the dark matter that
Jasche, Leclercq & Wandelt (2015) reconstructed from SDSS. DeepVoid's voids are
empty in it, about a third of the average density at their centers, and its
four classes come out in the right order:

| Mean dark matter density over the cosmic mean | Void | Wall | Filament | Halo |
|---|---|---|---|---|
| SDSS, in DeepVoid's classes | 0.57 | 1.54 | 3.61 | 6.18 |
| TNG300, in the true classes | 0.38 | 1.20 | 4.39 | 12.6 |

<p align="center">
  <img src="docs/figures/dr7_void_matter_slices.png" width="900"
       alt="Two slices through the reconstructed dark matter around us, with the outlines of the voids from DeepVoid and VoidFinder">
</p>

The reconstructed dark matter in two slices, blue where it's emptier than
average and red where it's denser, with the outlines of DeepVoid's voids (left)
and VoidFinder's (right). The map was made from the same SDSS catalog, so this
is two methods agreeing and not a test on independent data. The details are in
[Section 18 of the overview](docs/overview.md#18-the-real-sdss-galaxies), and
the code is in notebooks 37 to 39 in `notebooks/research`.

## Install

```bash
pip install "deepvoid[tf,figures] @ git+https://github.com/skumagai3/deepvoid.git"
```

Python 3.10 or later and TensorFlow 2.16 or later. Building grids and labels
needs only NumPy and SciPy; training is meant for a GPU.

## Train on your own simulation

You need the matter density on a grid (for the labels) and the tracers the
model should work from.

```python
from deepvoid import Project
from deepvoid.train import run

project = Project("my_simulation")                      # a folder: data/, catalog.yaml, runs/

project.add_density("dm", matter_density, box_size=205.0, tracer="dm")
project.add_labels("labels", density="dm")              # T-web classes from the matter density
project.add_tracers("halos/L5", positions, box_size=205.0, n=512,
                    masses=masses, spacing=5.0)         # most massive halos, 5 h^-1 Mpc apart on average
print(project.summary())

cfg = project.config("first_run", inputs=["halos/L5"], labels="labels")
out = run(cfg)                                          # trains, then scores the held-out slab
```

Then look at the result:

```python
from deepvoid.runs import Run

r = Run(out)
r.scores()                    # test-slab scores
scores = r.predict()          # class scores for every cell, shape (n, n, n, 4)
```

Two notebooks walk through this on Google Colab:

- [`notebooks/01_quickstart.ipynb`](notebooks/01_quickstart.ipynb) runs every
  step on a small sample that ships with the repository.
- [`notebooks/02_your_simulation.ipynb`](notebooks/02_your_simulation.ipynb)
  is a template for your own data.

Grids are arrays of shape (n, n, n) with axis order (x, y, z), covering a
periodic box, with lengths in $h^{-1}\,\mathrm{Mpc}$. The default labels need cells smaller
than $1\,h^{-1}\,\mathrm{Mpc}$.

## The data behind the results

The TNG300-3-Dark and Bolshoi grids used here (dark matter, T-web labels,
and subhalos or halos at mean separations of 3, 5, 7 and $10\,h^{-1}\,\mathrm{Mpc}$) are on
Zenodo: [doi:10.5281/zenodo.24233069](https://doi.org/10.5281/zenodo.24233069).
They are derived from IllustrisTNG and Bolshoi data, so please credit those
simulations as the record describes.

```python
from deepvoid import data

catalog = data.fetch(["tng300-3/mask", "tng300-3/subhalos/L10"], "deepvoid_data")
labels = catalog.load("tng300-3/mask")
```

`fetch` checks every file against the record's checksums and writes a
`catalog.yaml` in the folder. To run a config from `configs/research/` on
these files, set `catalog: deepvoid_data/catalog.yaml` in it.

## The choices, and where they are explained

Every setting of a run is in one config.
[`configs/template.yaml`](configs/template.yaml) lists all of them with a
comment on each. The ones that matter most:

| Choice | Default | What it means |
|---|---|---|
| Labels | T-web, smoothing $1\,h^{-1}\,\mathrm{Mpc}$, eigenvalue threshold 0.65 | What counts as a void. Set in `Project.add_labels`; [docs/conventions.md](docs/conventions.md) |
| Split | 70 / 15 / 15% slabs with buffers | Which part of the box trains the model, which picks the best epoch, and which is scored once at the end |
| Input scaling | $\log_{10}(\rho/\bar\rho + 10^{-3})$, standardized on the training slab | How density becomes the network input |
| Smoothed channel | off | A second input channel with the tracer field smoothed, for sparse tracers |
| Network depth | 4 levels | How far apart two tracers can be and still be related |
| Several spacings in one model | one input | List several inputs and each training crop is drawn from one of them |
| Weight averaging (EMA) | on | Validation, testing and the saved model use a running average of the weights |
| Model choice | best validation void MCC | Which epoch is saved |

[docs/training.md](docs/training.md) covers logs, resuming, seeds, fine-tuning
from another model and the less common options.

## Layout

```
configs/template.yaml   every setting, explained
configs/research/       the experiments behind the results
notebooks/              quickstart and your-simulation notebooks; research/ has the rest
sample/                 a small TNG300-3 sample for the quickstart
docs/                   overviews (short and detailed), conventions, training
src/deepvoid/
  project.py            Project: your grids, their catalog and your runs
  volume.py, io.py      a periodic grid with its metadata; reading and writing
  catalog.py            datasets by name
  data.py               downloading the published grids
  pretrained.py         trained models: download, check, predict on a new box
  grid.py               cloud-in-cell gridding of point tracers
  labels/               T-web and V-web classification
  observe/              tracer selection, redshift space, mock surveys, sky masks, galaxy magnitudes
  sources/              simulation readers, SDSS DR7 galaxies
  split.py              train / validation / test slabs
  preprocess.py, inputs.py   input scaling and channels
  pipeline.py           random training crops
  survey_sampler.py, survey_inputs.py, survey_run.py   training and scoring through a survey mask
  models/, losses.py    the 3D U-Net and its losses
  config.py, train.py   settings and the training loop
  runs.py               Run: a finished run's config, log, scores, model and predictions
  predict.py, evaluate.py, calibrate.py   full-box prediction and scoring
  voids.py, instances.py   void catalogs; network outputs for separating voids (experimental)
  figures.py, interpret.py   figures; looking inside a model
tests/                  tests of everything that does not need TensorFlow
```

## How this differs from the first DeepVoid paper

The code released with the first paper is in
[deepvoid_misc](https://github.com/skumagai3/deepvoid_misc). This package is
a rewrite with the same scientific target (T-web classes, eigenvalue
threshold 0.65, effective smoothing $1\,h^{-1}\,\mathrm{Mpc}$) but a different data
pipeline and evaluation, so scores from the two are not directly
comparable.

| | First paper (`deepvoid_misc`) | This package |
|---|---|---|
| Training data | $128^3$ subcubes cut from the box in advance, stored with rotated copies | No pre-cut subcubes: random $96^3$ crops drawn from the training region on every step |
| Train / validation / test | Subcubes divided into training and validation sets | The box is divided first into training, validation and test slabs (70/15/15%) separated by buffer slabs; crops never leave their slab |
| Final scores | Validation subcubes | A separate test slab that is never used for choosing models, early stopping or thresholds |
| Augmentation | Rotated copies stored with the data | The 48 rotations and reflections of a cube, applied on the fly to each training batch |
| Normalization | Min–max, refit on each volume | $\log_{10}(\rho/\bar\rho + 10^{-3})$, standardized with statistics from the training slab and saved with the model |
| Sparse tracers | Curriculum from dense to sparse inputs, freezing encoder blocks | One model trained on several tracer spacings at once, optionally with a smoothed copy of the input as a second channel; curricula and spacing conditioning (FiLM, feature-wise linear modulation) remain options |
| Full-box prediction | Overlapping patches, keeping their central regions | The same, with the kept region and overlap set in the config |
| Scores | Per-class F1, MCC | The same, plus void-vs-rest scores, a void-score threshold chosen on the validation slab, and calibration of the class scores |

## Citing

If you use DeepVoid in your research, please cite the paper
([ApJ version](https://doi.org/10.3847/1538-4357/ae2c80),
[arXiv version](https://arxiv.org/abs/2504.21134)):

```bibtex
@ARTICLE{2026ApJ...998...85K,
       author = {{Kumagai}, Sam and {Vogeley}, Michael S. and {Aragon-Calvo}, Miguel A. and {Douglass}, Kelly A. and {BenZvi}, Segev and {Neyrinck}, Mark},
        title = "{DeepVoid: A Deep Learning Void Detector}",
      journal = {\apj},
     keywords = {Voids, Cosmic web, Large-scale structure of the universe, Cosmology, Convolutional neural networks, Instrumentation and Methods for Astrophysics},
         year = 2026,
        month = feb,
       volume = {998},
       number = {1},
          eid = {85},
        pages = {85},
          doi = {10.3847/1538-4357/ae2c80},
archivePrefix = {arXiv},
       eprint = {2504.21134},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2026ApJ...998...85K},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

and the simulation your data come from.

## Acknowledgments

I developed DeepVoid during my PhD at Drexel University, advised by Michael
Vogeley and co-advised by Miguel Aragon-Calvo, along with the DeepVoid
collaboration: Kelly Douglass, Segev BenZvi and Mark Neyrinck. I want to thank
them for their guidance and contributions throughout the project. DeepVoid
builds on earlier work on deep networks for the cosmic web (Aragon-Calvo 2019).

This work was supported by the John Templeton Foundation through grant 62177.
The opinions expressed here are mine and do not necessarily reflect the views
of the Foundation. The first DeepVoid paper also acknowledges CONAHCyT Ciencia
de Frontera grant CF-2023-1-1971 and UNAM PAPIIT grant IN115224.

The code does not depend on any particular computing platform. The models in
the first DeepVoid paper were developed, trained and tested on Picotte, the
cluster of the Drexel University Research Computing Facility, and on the
Nautilus cluster of the National Research Platform. Nautilus is supported by
NSF awards CNS-1730158, ACI-1540112, ACI-1541349, OAC-1826967, OAC-2112167,
CNS-2100237 and CNS-2120019, the University of California Office of the
President, and the University of California San Diego's Qualcomm Institute.
I thank CENIC for the 100 Gbps networks.

## Data and credits

The IllustrisTNG simulations are provided by the IllustrisTNG collaboration
(https://www.tng-project.org). Please cite:

- Springel et al. 2018, MNRAS 475, 676
- Pillepich et al. 2018, MNRAS 475, 648
- Nelson et al. 2018, MNRAS 475, 624
- Naiman et al. 2018, MNRAS 477, 1206
- Marinacci et al. 2018, MNRAS 480, 5113
- Nelson et al. 2019, Computational Astrophysics and Cosmology 6, 2 (data release), doi:10.1186/s40668-019-0028-x

The Bolshoi and SMDPL (Small MultiDark-Planck) simulations are distributed
through CosmoSim (https://www.cosmosim.org). Please cite:

- Bolshoi: Klypin, Trujillo-Gomez & Primack 2011, ApJ 740, 102; CosmoSim
  Bolshoi dataset, doi:10.17876/cosmosim/bolshoi
- SMDPL: Klypin et al. 2016, MNRAS 457, 4340 (the MultiDark-Planck simulations)
- The MultiDark database: Riebe et al. 2013, Astronomische Nachrichten 334, 691
- The halo finders for the halos used here: BDM for Bolshoi (Klypin,
  Gottlöber, Kravtsov & Khokhlov 1999, ApJ 516, 530) and Rockstar for SMDPL
  (Behroozi, Wechsler & Wu 2013, ApJ 762, 109)

and include CosmoSim's requested acknowledgment:

> The CosmoSim database used in this paper is a service by the
> Leibniz-Institute for Astrophysics Potsdam (AIP). The MultiDark database was
> developed in cooperation with the Spanish MultiDark Consolider Project
> CSD2009-00064. The authors gratefully acknowledge the Gauss Centre for
> Supercomputing e.V. (www.gauss-centre.eu) and the Partnership for Advanced
> Supercomputing in Europe (PRACE, www.prace-ri.eu) for funding the MultiDark
> simulation project by providing computing time on the GCS Supercomputer
> SuperMUC at Leibniz Supercomputing Centre (LRZ, www.lrz.de). The Bolshoi
> simulations have been performed within the Bolshoi project of the University
> of California High-Performance AstroComputing Center (UC-HiPACC) and were
> run at the NASA Ames Research Center.

The void finders DeepVoid is compared with:

- VAST, which has both VoidFinder and V²: Douglass et al. 2022, Journal of
  Open Source Software 7, 4033, doi:10.21105/joss.04033
- VoidFinder: El-Ad & Piran 1997, ApJ 491, 421; Hoyle & Vogeley 2002, ApJ 566, 641
- VIDE: Sutter et al. 2015, Astronomy and Computing 9, 1; pyVIDE, a Python
  re-implementation by Nico Schuster, doi:10.5281/zenodo.22737440
- ZOBOV, the method behind VIDE and V²: Neyrinck 2008, MNRAS 386, 2101

The SDSS data and what was made from them:

- The Sloan Digital Sky Survey (York et al. 2000, AJ 120, 1579), data release 7
  (Abazajian et al. 2009, ApJS 182, 543). SDSS asks publications to include
  [its acknowledgment](https://classic.sdss.org/collaboration/credits.php).
- The galaxies and the mask: the New York University Value-Added Galaxy Catalog,
  Blanton et al. 2005, AJ 129, 2562
- The published void catalogs: Douglass, Veyrat & BenZvi 2023, ApJS 265, 7,
  doi:10.5281/zenodo.11043278
- The reconstructed dark matter: Jasche & Wandelt 2013, MNRAS 432, 894; Jasche,
  Leclercq & Wandelt 2015, JCAP 01, 036; doi:10.5281/zenodo.1455729

## License

MIT. See [LICENSE](LICENSE).
