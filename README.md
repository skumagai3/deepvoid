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

***Figure 1:*** *One slice through TNG300-3, from the held-out part of the box. Top:
the dark matter and the T-web classes computed from it. Bottom: the subhalos
DeepVoid gets,* $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ *apart on average, and the classes it
predicts from them.*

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
  data release 7), galaxies picked by luminosity, tracers up to
  $15\thinspace h^{-1}\thinspace\mathrm{Mpc}$ apart on average, a first run on the real SDSS
  galaxies, velocity-shear (V-web) labels, and void catalogs. The code and
  configs are here (`configs/research/`, `notebooks/research/`), but there are
  no trained weights for these yet.
- Limits of the published model: it was trained in real space, on tracers 3 to
  $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ apart, and we haven't tested it on sparser ones. It
  does much worse on redshift-space positions, so it isn't the one to use on a
  real survey. Check it on your own data before you trust it.

## Results so far

### On held-out data

One model, trained on TNG300-3 subhalos at four mean separations at once, on
a $512^3$ grid. The scores are from a slab of the box that was never used for
training, choosing the model or tuning anything.

| Mean tracer separation ($h^{-1}\thinspace\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Void against everything else, MCC | 0.918 | 0.880 | 0.825 | 0.736 |
| All four classes, MCC | 0.885 | 0.842 | 0.781 | 0.683 |

MCC is the Matthews correlation coefficient: 1 is perfect and 0 is no better
than chance. The main mistake left is missing thin walls when tracers are
sparse. At a separation of $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$, about 27% of wall cells
are labeled void.

### On a simulation it never trained on

The model has never seen Bolshoi, a different simulation with its own
cosmology, box size, resolution and halo finder. With no retraining, we gave it
Bolshoi's halos and scored the whole box against labels made from Bolshoi's own
dark matter. The scores are within 0.012 of the ones above.

| Mean tracer separation ($h^{-1}\thinspace\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Void against everything else, MCC | 0.914 | 0.871 | 0.813 | 0.728 |
| All four classes, MCC | 0.881 | 0.834 | 0.769 | 0.678 |

<p align="center">
  <img src="docs/figures/bolshoi_slices_readme.png" width="900"
       alt="A slice through Bolshoi, a simulation DeepVoid never trained on, at halo separations 3 and 10: the halos, the true classes, the prediction and the misclassified cells">
</p>

***Figure 2:*** *A slice through Bolshoi in real space, with halos*
$3\thinspace h^{-1}\thinspace\mathrm{Mpc}$ *apart on average (top) and* $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$
*apart (bottom). The model gets the halos and a smoothed copy of them.*

### Making a void catalog

DeepVoid's output is a class for every cell. It doesn't say where one void ends
and the next begins, and nearly all the void cells touch, so a catalog takes one
more step: choosing how to split them up. There are many reasonable ways to do
that, and the best one depends on what you want to study. For the integrated
Sachs-Wolfe effect you might keep only the largest and emptiest regions. For the
Alcock-Paczynski test you want many voids with well-defined centers, and for
galaxies in voids you might keep only the cells far from any wall.
[How DeepVoid works](docs/overview.md#choosing-a-split-for-your-question) goes
through these with references.

`deepvoid.voids` has a few ways to do it, or you can use your own on the void
cells or the class scores. This is the one behind the figures below:

```python
from deepvoid.voids import distance_voids, void_catalog

void = scores.argmax(axis=-1) == 0        # void cells, from the class scores of a periodic box
labels = distance_voids(void, persistence=1.0, min_radius=1.0, cell=cell)   # lengths in h^-1 Mpc
voids = void_catalog(labels, cell=cell)   # centers, volumes, effective radii
```

It puts void centers at the points farthest from any wall, filament or halo, and
joins two voids when the opening between them is nearly as wide as the smaller
one. A larger `persistence` joins more of them. We picked $1\thinspace h^{-1}\thinspace\mathrm{Mpc}$;
nothing in the data singles out a value. The figures show what a catalog can look
like once you've made those choices. Other choices give different numbers and
sizes of voids from the same prediction.

### Voids in a mock survey

We split the void cells this way on a mock survey, which has an edge and has its
galaxies in redshift space, like a real one. We made it from the SMDPL simulation, with an observer in one corner and
tracers $5.5\thinspace h^{-1}\thinspace\mathrm{Mpc}$ apart on average, about as sparse as SDSS
galaxies brighter than $M_r = -20$. The DeepVoid model here is an experimental one,
trained in redshift space.

<p align="center">
  <img src="docs/figures/smdpl_mock_voids.png" width="900"
       alt="A slice through the SMDPL mock survey with the true voids and the voids from DeepVoid, VoidFinder and V2, one color per void">
</p>

***Figure 3:** Voids in one slice of the SMDPL mock survey, one color per void.
Top: the true voids in real space, then DeepVoid's from the tracers inside the
survey and from the whole box. Bottom: VoidFinder's and V²'s. All but the true
voids are found from tracers in redshift space.*

The panels look different partly because each method defines a void differently.
DeepVoid is trained to find the regions the T-web calls void. VoidFinder builds
voids out of large, nearly empty spheres. V² (Voronoi Voids) joins cells around
each low-density spot, so its voids reach up to the ridges between them. DeepVoid
misses almost none of the larger true voids (effective radius above
$10\thinspace h^{-1}\thinspace\mathrm{Mpc}$), but it joins more than half of them to a neighbor.

### Voids in the real SDSS galaxies

We also ran an experimental model, trained through the SDSS sky coverage, on
113,495 real galaxies from data release 7 (out to $z = 0.106$). Nobody knows the
true voids here, so the figure puts its voids next to the VoidFinder voids
published by Douglass, Veyrat & BenZvi (2023).

<p align="center">
  <img src="docs/figures/dr7_voids_readme.png" width="900"
       alt="A slice through the real SDSS galaxies with the voids from DeepVoid and from the published VoidFinder catalog, one color per void">
</p>

***Figure 4:*** *Voids in one slice of the real SDSS galaxies, one color per void:
DeepVoid's (left) and VoidFinder's (right). Black dots are galaxies near the
slice, in redshift space. We're at the bottom center, and the dense band of
galaxies about* $230\thinspace h^{-1}\thinspace\mathrm{Mpc}$ *away is the Sloan Great Wall.*

Split this way, DeepVoid's void cells give 875 voids with an effective radius
above $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$. It calls 82% of the volume inside VoidFinder's
voids void, and 43% of the volume outside them.
Its voids are also empty in a map of the dark matter that Jasche, Leclercq &
Wandelt (2015) reconstructed from SDSS.

[How DeepVoid works](docs/overview.md) has the details of all of this, along with
[redshift space](docs/overview.md#13-redshift-space),
[the SDSS mask](docs/overview.md#15-the-sdss-dr7-mask),
[void catalogs](docs/overview.md#17-from-voxels-to-a-void-catalog) and
[the SDSS run](docs/overview.md#18-the-real-sdss-galaxies).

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
periodic box, with lengths in $h^{-1}\thinspace\mathrm{Mpc}$. The default labels need cells smaller
than $1\thinspace h^{-1}\thinspace\mathrm{Mpc}$.

## The data behind the results

The TNG300-3-Dark and Bolshoi grids used here (dark matter, T-web labels,
and subhalos or halos at mean separations of 3, 5, 7 and $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$) are on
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

## More documentation

| Document | What's in it |
|---|---|
| [What DeepVoid does](docs/overview_short.md) | A short introduction with no equations |
| [How DeepVoid works](docs/overview.md) | The physics, methods and results, and [where everything is](docs/overview.md#20-where-everything-is) in the code |
| [Training](docs/training.md) | Every setting, logs, resuming, seeds and fine-tuning. [`configs/template.yaml`](configs/template.yaml) lists the settings with a comment on each |
| [Conventions](docs/conventions.md) | Units, axes, labels and file formats |
| [Differences from the first paper](docs/first_paper.md) | What changed from the code released with the paper |
| [Research notebooks](notebooks/research/README.md) | The experiments behind the results |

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

Please also cite the simulation your data come from. [Data and credits](#data-and-credits)
lists the references for everything used here.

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
