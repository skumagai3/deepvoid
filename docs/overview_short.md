# What DeepVoid does

Galaxies aren't spread evenly through space. They sit in a web of clumps,
threads and sheets, and most of the volume between them is nearly empty.
Those empty regions are called voids. Astronomers use them to study dark
energy and gravity, but a survey only sees scattered galaxies, so the voids
have to be worked out from an incomplete set of points.

DeepVoid is a 3D neural network that does this. You give it a sparse set of
points in a box, and it labels every small cube of the box (a voxel) as void,
wall, filament or halo. It's trained on a simulated universe, where the
matter that surveys can't see is known everywhere and the right labels can be
computed.

![Four panels: the simulated dark matter, the true classes, the sparse points given to DeepVoid, and its prediction from them.](figures/deepvoid_summary.png)

*Part of the simulation the model never trained on. Top: the dark matter and
the true labels computed from it. Bottom: the points DeepVoid gets, and the
labels it predicts from them. Blue is void.*

## Why it's hard

In the sparsest case, 8,615 points have to label 134 million voxels, so
99.95% of the input grid is empty. The walls between voids are thin and often
have no point anywhere near them. The classes are also very uneven: voids
fill about 65% of the volume and halos about 0.5%.

## How it works

The points go onto a $512^3$ grid. A 3D U-Net, a type of network often used
to outline organs in medical scans, takes in blocks of that grid and labels
every voxel. It gets the points twice, once as they are and once
blurred. The blurred copy helped more than anything else we tried when points
are scarce. One model covers all four point densities we test.

Training, validation and test data come from separate parts of the box, and
the test part is only used for final scores.

## How well it works

The scores are Matthews correlation coefficients: 1 is perfect and 0 is no better
than guessing. We use them because a model that called everything void would
be right 65% of the time here and still score 0.

| Average distance between points (million light years) | 14 | 24 | 34 | 48 |
|---|---|---|---|---|
| Void or not | 0.918 | 0.880 | 0.825 | 0.736 |
| All four classes | 0.885 | 0.842 | 0.781 | 0.683 |

Run on a different simulation (Bolshoi) with no retraining, it scores within
0.012 of these numbers.

The main mistake is missing thin walls when points are sparse. In the last
column it labels about 27% of wall voxels as void, which joins voids that
should be separate.

## Toward real surveys

A survey distorts distances, has edges and holes, and picks out bright
galaxies. We've trained experimental models with each of those effects,
including the actual sky coverage of the Sloan Digital Sky Survey (SDSS). They
score lower than the numbers above, as expected, and their weights aren't
published.

We've also run one of them on real SDSS galaxies, about 113,000 of them. The
voids it finds mostly fall in the same places as in published catalogs, and
they're also empty in a map of the dark matter that another group reconstructed
from SDSS.

DeepVoid itself only says which voxels are void. Splitting them into separate
voids is a separate choice, and there are many ways to make it. The catalogs
shown here are one example, and you can make your own to suit your question.
Studying galaxies inside voids, for instance, calls for a different catalog than
measuring how voids affect the light left over from the early universe.

## What's in the repository

- A Python package (Keras and TensorFlow) that goes from raw points to grids,
  labels, training, scores and void catalogs. Each run is set by one config
  file and can pick up where it stopped.
- A [trained model](https://doi.org/10.5281/zenodo.24261832) and the
  [data](https://doi.org/10.5281/zenodo.24233069) behind the results, both
  on Zenodo.
- Automated tests that run on every push.
- The notebooks and configs behind the results, including experiments that
  didn't work out.

## Try it

- [Quickstart](../notebooks/01_quickstart.ipynb): every step on a small
  sample that comes with the repository.
- [Use the trained model](../notebooks/03_use_trained_model.ipynb): predict a
  whole box without training.
- [Your own simulation](../notebooks/02_your_simulation.ipynb): a template
  for training on your data.

Install instructions are in the [README](../README.md). The physics, methods
and full results are in [How DeepVoid works](overview.md), and the original
method is in the paper
([Kumagai et al. 2026](https://doi.org/10.3847/1538-4357/ae2c80)).
