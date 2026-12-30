# How DeepVoid works

The physics, the method and the results in detail, for someone who knows
calculus, linear algebra and some machine learning but not cosmology. For a
page without equations, see [What DeepVoid does](overview_short.md).

## Summary

Galaxies are not scattered evenly through space. They trace a web of dense
knots, threads and sheets, with huge nearly empty regions called voids in
between. Voids are useful for studying dark energy and gravity, but a galaxy
survey only gives us a sparse set of points, and finding the voids from those
points is hard.

DeepVoid is a neural network that takes a sparse set of points and labels
every location in the volume as void, wall, filament or halo. It learns from
a computer simulation of the universe, where the right answer is known.

![Four panels: the simulated dark matter, the true classes computed from it, the sparse tracers DeepVoid is given, and DeepVoid's prediction from those tracers.](figures/deepvoid_summary.png)

*A part of the simulation the model never trained on. Top: the dark matter in one slice of the simulation and the true classes
computed from it (blue is void). A survey cannot see either of these. Bottom
left: what a survey does see, a sparse set of galaxy-like objects (subhalos,
mean spacing* $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$; *the panel shows those within a slab* $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$
*thick). Bottom right: the classes DeepVoid predicts from those points alone.
The large voids are recovered; thin walls that cross them are often missed.*

Sections 1 to 12 cover the main model, which works on real-space positions in
a periodic box. Sections 13 to 16 add what a real survey does to the data:
redshift space, an edge, the Sloan Digital Sky Survey (SDSS) mask, and
galaxies as the tracers. Section 17 splits the void voxels into separate
voids, and Section 18 runs it all on the real SDSS galaxies. Section 19 lists
the other things we tried, and Section 20 says where everything is in the
repository.

Contents

1. [The cosmic web and why voids matter](#1-the-cosmic-web-and-why-voids-matter)
2. [Simulations, tracers and tracer spacing](#2-simulations-tracers-and-tracer-spacing)
3. [From points to a density field](#3-from-points-to-a-density-field)
4. [The labels: the tidal tensor (T-web)](#4-the-labels-the-tidal-tensor-t-web)
5. [The segmentation problem](#5-the-segmentation-problem)
6. [The network: a 3D U-Net](#6-the-network-a-3d-u-net)
7. [Data splits](#7-data-splits)
8. [Inputs: normalization and the smoothed channel](#8-inputs-normalization-and-the-smoothed-channel)
9. [Training](#9-training)
10. [Predicting a whole box](#10-predicting-a-whole-box)
11. [Evaluation](#11-evaluation)
12. [Results so far](#12-results-so-far)
13. [Redshift space](#13-redshift-space)
14. [A mock survey](#14-a-mock-survey)
15. [The SDSS DR7 mask](#15-the-sdss-dr7-mask)
16. [Galaxies instead of subhalos](#16-galaxies-instead-of-subhalos)
17. [From voxels to a void catalog](#17-from-voxels-to-a-void-catalog)
18. [The real SDSS galaxies](#18-the-real-sdss-galaxies)
19. [Other things we tried](#19-other-things-we-tried)
20. [Where everything is](#20-where-everything-is)
21. [Glossary](#21-glossary)

---

## 1. The cosmic web and why voids matter

On scales of tens of megaparsecs (1 Mpc ≈ 3.26 million light years), matter
in the universe is not spread evenly. Galaxies sit in a network called the
cosmic web:

- halos: dense, roughly spherical clumps where galaxies and clusters live;
- filaments: long threads connecting halos;
- walls (or sheets): thin, flat structures between filaments;
- voids: large underdense regions, typically $10\text{–}50\thinspace h^{-1}\thinspace\mathrm{Mpc}$ across, that
  fill most of the volume.

![Map of galaxies observed by the Sloan Digital Sky Survey, in two wedges out to redshift 0.14.](figures/sdss_galaxy_map.jpg)

*A slice of the galaxy map from the Sloan Digital Sky Survey.
We are at the center; each dot is a galaxy, and distance from the center is
redshift z, the stretching of a galaxy's light by cosmic expansion, which
grows with distance (z = 0.14 is about 2 billion light years). The galaxies trace
filaments and walls around large empty voids. The blank wedges are parts of
the sky the survey did not cover. Image credit: M. Blanton and the Sloan
Digital Sky Survey (SDSS; York et al. 2000), under a Creative Commons
Attribution (CC BY) license.*

![Simulated cosmic web from the IllustrisTNG simulation: bright knots connected by thin filaments, with dark voids in between.](figures/cosmic_web_tng.jpg)

*The same kind of structure in a simulation, where the matter between the
galaxies can be seen too. Bright knots are halos, the threads between them
are filaments, and the dark regions are voids. Image credit: TNG
Collaboration (the IllustrisTNG simulations; TNG stands for "The Next
Generation"; https://www.tng-project.org/media/).*

### Why voids are interesting

They fill most of the volume. Depending on the definition, voids take up
roughly 60–80% of the volume of the universe (Pan et al. 2012; Cautun et al.
2014; Cai & Neyrinck 2025).

They keep the imprint of the early universe. Voids grow from troughs in
the primordial field of density fluctuations (Sheth & van de Weygaert 2004).
In groups and clusters, gravitational collapse folds the matter flow back on
itself (shell-crossing) and the memory of the initial conditions is
scrambled. Void interiors have not gone through this (Falck, Neyrinck &
Szalay 2012), so the initial density profile, and even the pattern of
primordial fluctuations, is partly preserved inside them (Aragon-Calvo &
Szalay 2013; Cai & Neyrinck 2025).

Voids keep getting emptier. Write the density contrast as

$$
\delta(\mathbf{x}) = \frac{\rho(\mathbf{x}) - \bar\rho}{\bar\rho}.
$$

Since $\rho \ge 0$, $\delta \ge -1$, and $\delta = -1$ is perfect emptiness. In linear theory a
perturbation grows in place as $\delta \propto D(t)$, where $D(t)$ is the linear growth
factor, so an initial underdensity ($\delta < 0$) simply becomes more negative.
The Zel'dovich approximation (Zel'dovich 1970) extends this past the linear
regime. It maps the initial (Lagrangian) position $\mathbf{q}$ to the later
(Eulerian) position

$$
\mathbf{x}(\mathbf{q}, t) = \mathbf{q} + D(t)\thinspace\nabla_q \Phi_0(\mathbf{q}),
$$

and conservation of mass gives

$$
\frac{\rho}{\bar\rho} = \frac{1}{\det J}
= \frac{1}{(1 - D\lambda_1)(1 - D\lambda_2)(1 - D\lambda_3)},
$$

where $\lambda_1 \ge \lambda_2 \ge \lambda_3$ are the eigenvalues of the deformation tensor
$d_{ij} = \partial_i \partial_j \Phi_0$ (these $\lambda$'s are unrelated to the
tracer spacing $\lambda$ of Section 2). A caustic (shell-crossing) forms when
$\det J = 0$, that is, when $D = 1/\lambda_i$ for some eigenvalue $\lambda_i > 0$. In a void all
three eigenvalues are negative, so with $|\lambda_i| = -\lambda_i$,

$$
\frac{\rho}{\bar\rho} = \prod_{i=1}^{3} \frac{1}{1 + D\thinspace|\lambda_i|}.
$$

Every factor is below 1 and decreases as D grows. The density falls
monotonically, tends to $\delta = -1$ only asymptotically, and no caustic forms in
the interior. Overdense regions are the opposite: some $\lambda_i > 0$, the
denominator reaches zero at a finite time, and the region collapses. The
spherical model gives the same picture with numbers: matter in a void's
interior streams outward, the interior flattens toward a uniform low
density, and the outflowing matter piles up into a ridge at the edge (Palmer
& Voglis 1983; Sheth & van de Weygaert 2004). Interior shells eventually
overtake outer ones. In a matter-dominated universe this shell-crossing
happens when the void has expanded by a factor of about 1.7 in radius and
its mean density has fallen to about 20% of the cosmic mean (Sheth & van de
Weygaert 2004; van de Weygaert & Platen 2011). The Zel'dovich approximation
fails once flows cross, but it describes the basic structure of the cosmic
web well (Bond, Kofman & Pogosyan 1996).

Their dynamics are simple. Voids are regions of single-stream flow,
unlike the multistream flow in dense regions (Aragon-Calvo & Szalay 2013;
Falck & Neyrinck 2015). The mean outflow around a void follows linear theory
closely (Hamaus et al. 2014). As a void expands it becomes more spherical
(Icke 1984), although individual voids stay irregular because of the tides
from surrounding structure (van de Weygaert & Platen 2011). Averaged over
many voids, the shape is spherical, which is what the tests below rely on.

A void interior behaves like a patch of a lower-density universe that
expands faster than its surroundings
(Goldberg & Vogeley 2004). Dark energy has the same density everywhere, so
where there is little matter it dominates earlier and more strongly: voids
are the most dark-energy-dominated places in the universe (Verza et al.
2019; Cai & Neyrinck 2025). The equation for a spherical shell of radius r
shows what a void responds to,

$$
\frac{\ddot r}{r} = -\frac{4\pi G}{3}\left[\rho_m + (1 + 3w)\thinspace\rho_\Lambda\right],
$$

where $\rho_m$ is the mean matter density inside $r$, $\rho_\Lambda$ the dark energy density
and w its equation of state (Cai & Neyrinck 2025). Both the strength of
gravity and the properties of dark energy enter.

Overdense structures broke away from the expansion and collapsed long before
dark energy mattered, and a bound cluster does not expand at all. What
expands is the space between them, and that space is the voids. So to
leading order the accelerated expansion of voids is the primary signature of
dark energy: dense structures accelerate away from each other because the
voids between them are growing (Sheth & van de Weygaert 2004; Bromley &
Geller 2025).

### What people measure with voids

All of these tests need a catalog of voids.

- Void size function (number of voids against size). It depends on the
  growth of structure and on the dark energy equation of state (Sheth & van
  de Weygaert 2004; Pisani et al. 2015; Verza et al. 2019; Contarini et al.
  2022), usually written $w(z) = w_0 + w_a\thinspace z/(1+z)$ (Chevallier & Polarski
  2001; Linder 2003). It also responds to neutrino mass (Massara et al.
  2015; Kreisch et al. 2019) and to modifications of gravity (Cai, Padilla &
  Li 2015).
- Alcock–Paczynski (AP) test (Alcock & Paczynski 1979; Ryden 1995).
  Stacked voids are spherically symmetric in real space. A survey measures
  redshifts, and turning them into distances needs a cosmological model. If
  the assumed model is wrong, the stack looks stretched or squashed along
  the line of sight, and the size of the stretch gives the product of the
  Hubble rate and the angular diameter distance. Lavaux & Wandelt (2012)
  forecast that for a Euclid-like survey the stacked-void AP test could give
  a dark energy figure of merit several times to roughly twenty times that
  of baryon acoustic oscillations (BAO), depending on the smallest void the
  survey can resolve. That is a forecast from dark-matter-only simulations.
  On real data, Nadathur et al. (2019) measured D_A H / c (D_A is the angular
  diameter distance, H the Hubble rate, c the speed of light) at redshift
  z = 0.57 from voids in the Baryon Oscillation Spectroscopic Survey (BOSS;
  Eisenstein et al. 2011; Dawson et al. 2013) to 1%, about 3.5 times tighter than BAO in the same sample,
  using the void–galaxy correlation function (see also Hamaus et al. 2020).
- Integrated Sachs–Wolfe (ISW) effect (Sachs & Wolfe 1967). Dark energy
  makes the gravitational potential of a void decay while a photon of the cosmic microwave background (CMB, the light
  left over from the early universe) is
  crossing it, so the photon does not regain the energy it lost on the way
  in. The result is a cold spot on the CMB. Granett, Neyrinck & Szapudi
  (2008) detected this by stacking the CMB on large voids and superclusters,
  with an amplitude several times the prediction of $\Lambda\mathrm{CDM}$, the standard
  cosmological model (a cosmological constant $\Lambda$ as the dark energy, plus
  cold dark matter). Later work is mixed:
  some analyses confirm an excess (Kovács 2018), others agree with
  $\Lambda\mathrm{CDM}$ (Nadathur & Crittenden 2016). All agree on the sign.
- Gravitational lensing: Voids deflect light slightly outward. The
  lensing shear of background galaxies (Melchior et al. 2014; Clampitt &
  Jain 2015) and the lensing of the CMB (Cai et al. 2017) measure the total
  matter profile of voids, which tests gravity and neutrino mass (Baker et
  al. 2018).
- Galaxy formation: The low-density, undisturbed environment of a void
  is a clean setting for studying how environment shapes galaxies (Kreckel
  et al. 2011; van de Weygaert & Platen 2011).

### Void definitions

There is no agreed definition. Colberg et al. (2008) ran thirteen void
finders on the same simulated volume: all of them found the large central
void, but the number of voids ranged from 3 to 167 and the fraction of the
volume called void from 13% to 100%. Each test above calls for the
definition that suits it.

The most widely used finders are watershed methods built on a Voronoi
tessellation of the galaxies: ZOBOV (ZOnes Bordering On Voidness; Neyrinck
2008) and VIDE (the Void IDentification and Examination toolkit; Sutter et
al. 2015). They find density depressions without free parameters or an
assumed void shape (Neyrinck 2008), and their density estimate adapts to the
galaxies, with fine resolution wherever galaxies are dense. The same
adaptivity means coarse resolution where galaxies are few. The Voronoi cells
there are large, and near void edges and survey boundaries, which is where
this happens most often, they can be long, thin polyhedra, so the edge of a
void is located less precisely (Kumagai 2025). Turning the watershed basins
into a catalog takes a significance or density cut (Neyrinck 2008), and the
void centers do not always sit at maxima of the gravitational potential
(Nadathur, Hotchkiss & Crittenden 2017). Sparse tracers are a difficulty for
any finder: voids not much larger than the tracer spacing are dominated by
shot noise and are usually discarded (Contarini, Verza & Pisani 2026).
Veyrat, Douglass & BenZvi (2023) compared two finders against a dynamical
definition (regions with no shell-crossing) and found clear differences in
how well they recover it.

DeepVoid takes a different route (Kumagai et al. 2026). It defines voids by
the physics that creates them and trains a network to recognize that
signature in the kind of data a survey provides, building on the use of
deep networks to classify the cosmic web in Aragon-Calvo (2019). The
definition is the tidal tensor (Hahn et al. 2007; Forero-Romero et al. 2009;
Section 4 below), which is the same eigenvalue criterion as above: a void
voxel has none of the three tidal tensor eigenvalues above the threshold, so
nothing is collapsing along any axis. Because the definition is only a
training target, it can be changed and the model retrained.

### Real surveys

Redshift surveys do not give 3D maps directly. Distances come from redshifts
only after assuming a cosmology, and the observed redshift also contains a
Doppler shift from peculiar velocities (Kaiser 1987). The outflow from a
void stretches it along the line of sight, and the random velocities of
galaxies in groups on the void boundary smear walls and filaments into
"fingers of god" (Jackson 1972). Void finding on such data is affected too,
because the void centers themselves move (Nadathur et al. 2019). Current and
upcoming surveys will map voids to much greater depth:

- the Dark Energy Spectroscopic Instrument (DESI; DESI Collaboration 2016);
- the Prime Focus Spectrograph on the Subaru telescope (PFS; Tamura et al.
  2018);
- the 4-metre Multi-Object Spectroscopic Telescope (4MOST; de Jong et al.
  2016);
- the Vera C. Rubin Observatory Legacy Survey of Space and Time (LSST; LSST
  Science Collaboration 2009; Ivezić et al. 2019);
- SPHEREx, the Spectro-Photometer for the History of the Universe, Epoch of
  Reionization and Ices Explorer (Doré et al. 2018);
- Euclid (Laureijs et al. 2011; Euclid Collaboration: Mellier et al. 2025);
- the Nancy Grace Roman Space Telescope (Spergel et al. 2015; Wang et al.
  2022).

The published model was trained on
real-space positions. Redshift space, a mock survey, the SDSS mask and the real
SDSS galaxies are experiments so far (Sections 13 to 15 and 18).

Units: Distances are in $h^{-1}\thinspace\mathrm{Mpc}$. Here $h$ is the Hubble constant in units
of 100 $\mathrm{km\thinspace s^{-1}\thinspace Mpc^{-1}}$. Its value depends on the cosmological model you adopt,
so writing distances in $h^{-1}\thinspace\mathrm{Mpc}$ keeps results independent of that choice.
IllustrisTNG uses h = 0.6774, from a cosmology consistent with the Planck
2015 results (Planck Collaboration 2016): $\Omega_m = 0.3089$, $\Omega_\Lambda = 0.6911$,
$\Omega_b = 0.0486$, $\sigma_8 = 0.8159$, $n_s = 0.9667$. With that $h$, the TNG300 box of
$205\thinspace h^{-1}\thinspace\mathrm{Mpc}$ is about 303 Mpc on a side.

## 2. Simulations, tracers and tracer spacing

We cannot see dark matter, which is about 85% of the matter, so we use
cosmological simulations. An N-body simulation follows billions of
particles under gravity in a periodic cube (a box whose opposite faces are
identified, so there are no edges) from nearly uniform initial conditions to
today.

DeepVoid uses IllustrisTNG (Marinacci et al. 2018; Naiman et al. 2018;
Nelson et al. 2018; Pillepich et al. 2018; Springel et al. 2018; data
release: Nelson et al. 2019), specifically its largest box, TNG300: a periodic box of side
$L = 205\thinspace h^{-1}\thinspace\mathrm{Mpc}$.

- Dark matter (DM) particles sample the matter field densely. Their mean
  spacing is about $0.33\thinspace h^{-1}\thinspace\mathrm{Mpc}$.
- Subhalos are gravitationally bound clumps found in the simulation.
  Each one is roughly where a galaxy would be. In a real survey we only see
  galaxies, so subhalos stand in for them.

A survey sees far fewer galaxies than a simulation has particles. We
describe how sparse a sample is by its mean tracer spacing

$$
\lambda = n^{-1/3},
$$

where n is the number of tracers per unit volume. To build a sample with a
given $\lambda$, we keep the $N$ most massive subhalos, with

$$
N = \left(\frac{L}{\lambda}\right)^3 .
$$

| $\lambda$ ($h^{-1}\thinspace\mathrm{Mpc}$) | $N$ subhalos in TNG300 |
|---|---|
| 3 | 319,079 |
| 5 | 68,921 |
| 7 | 25,117 |
| 10 | 8,615 |

The subhalos come from TNG300-1, the run with gas and stars, and the
dark matter and the true classes from TNG300-3-Dark, a run of the same
initial conditions with dark matter only. Ranking by subhalo mass is a
stand-in for how a survey selects galaxies, which is by brightness. Section 16
uses galaxies ranked by brightness.

For comparison, DESI's luminous red galaxies (Zhou et al. 2023) and
emission-line galaxies (Raichoor et al. 2023) have $\lambda \approx 11\text{–}13\thinspace h^{-1}\thinspace\mathrm{Mpc}$. So $\lambda = 10$ is the closest of our four to those surveys, and it's
the hardest one.

## 3. From points to a density field

The network works on a regular 3D grid, so the points are turned into a
density field. The grid has N_g = 512 cells per side, so the cell size is

$$
\Delta = \frac{L}{N_g} = 0.40\ h^{-1}\thinspace\mathrm{Mpc}.
$$

Cloud-in-cell (CIC) assignment: Each point of mass m at position x
spreads its mass over the 8 nearest grid points, with weight

$$
W(\mathbf{x} - \mathbf{x}_g) = \prod_{i=1}^{3} \max\negthinspace\left(0,\ 1 - \frac{|x_i - x_{g,i}|}{\Delta}\right),
$$

so a point sitting exactly on a grid point gives it all its mass, and
total mass is conserved. The density at grid point g is

$$
\rho_g = \frac{1}{\Delta^3}\sum_{p} m_p\thinspace W(\mathbf{x}_p - \mathbf{x}_g),
$$

with periodic wrapping at the box faces.

Overdensity: We usually work with the density relative to the mean
$\bar\rho$:

$$
\delta(\mathbf{x}) = \frac{\rho(\mathbf{x})}{\bar\rho} - 1 .
$$

$\delta = 0$ is average density, $\delta = -1$ is empty space, and halos reach $\delta$ of
hundreds or more.

At $\lambda = 10$, 8,615 points on $512^3 \approx 1.3 \times 10^8$ cells means 99.95% of cells are
empty.

## 4. The labels: the tidal tensor (T-web)

The labels come from the tidal tensor of the full dark-matter field,
following Hahn et al. (2007) and Forero-Romero et al. (2009). The idea is to
ask, at each point, in how many directions gravity is squeezing matter
together.

Gravitational potential: In comoving coordinates (coordinates that
expand with the universe), the peculiar gravitational potential $\phi$ obeys
Poisson's equation

$$
\nabla^2 \phi = 4\pi G \bar\rho\thinspace a^2\thinspace \delta ,
$$

where a is the cosmic scale factor. We drop the constant and use the
normalized form

$$
\nabla^2 \phi = \delta .
$$

Smoothing: The field is first smoothed with a Gaussian of width $\sigma$, so the
classification follows structure on a chosen scale and ignores grid noise.
The grid itself acts as a smoothing of about one cell, $\sigma_G = \Delta$, so we fix
the effective smoothing

$$
\sigma_\mathrm{eff}^2 = \sigma^2 + \sigma_G^2 = (1\ h^{-1}\thinspace\mathrm{Mpc})^2 .
$$

For TNG300 at $512^3$ this gives $\sigma = 2.4$ cells.

Tidal tensor: The tidal tensor is the Hessian of the potential:

$$
T_{ij}(\mathbf{x}) = \frac{\partial^2 \phi}{\partial x_i\thinspace \partial x_j} .
$$

On a periodic grid this is computed with Fourier transforms. With
$\hat\delta(\mathbf{k})$ the transform of $\delta$ and the Gaussian filter
$\hat W(k) = e^{-k^2\sigma^2/2}$,

$$
\hat\phi(\mathbf{k}) = -\frac{\hat W(k)\thinspace\hat\delta(\mathbf{k})}{k^2},
\qquad
\hat T_{ij}(\mathbf{k}) = -k_i k_j\thinspace \hat\phi(\mathbf{k}) = \frac{k_i k_j}{k^2}\thinspace\hat W(k)\thinspace\hat\delta(\mathbf{k}),
$$

and the k = 0 mode is set to zero. Because $\nabla^2\phi = \delta$, the trace
of T is the smoothed overdensity:

$$
\mathrm{tr}\thinspace T = \lambda_1 + \lambda_2 + \lambda_3 = \delta_\sigma .
$$

![Three panels of the same slice: matter density, gravitational potential, and the four-class labels.](figures/density_potential_labels.png)

*From matter to labels, for one slice through the TNG300 box. Left: the dark
matter density contrast,* $\log_{10}(\delta + 1)$. *Middle: the gravitational potential* $\Phi$
*it produces. The potential is shifted and rescaled before the logarithm is
taken* ($\log_{10}(\Phi/10^5 + 5.75)$, *in the simulation's units), so its color scale
is for display only; bright regions are highs of the potential, where voids
form. Right: the T-web labels ("tidal mask") computed from the potential's
second derivatives. Figure from Kumagai et al. (2026).*

Eigenvalues and classes: T is a real symmetric 3 × 3 matrix at every
point, with eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$ (these $\lambda$'s are unrelated to the tracer
spacing $\lambda$; the notation clash is standard, unfortunately). A positive
eigenvalue means matter is being compressed along that eigenvector; a
negative one means it is being stretched. Counting compressed directions
gives the structure type:

| Eigenvalues above $\lambda_\mathrm{th}$ | Class | Picture |
|---|---|---|
| 0 | void | expanding in all three directions |
| 1 | wall | collapsing along one direction: a sheet |
| 2 | filament | collapsing along two directions: a thread |
| 3 | halo | collapsing along all three: a knot |

The threshold $\lambda_\mathrm{th} = 0.65$ is a choice. With $\lambda_\mathrm{th} = 0$ almost everything is
wall and voids are tiny; a modest positive threshold gives a web that looks
like the observed one. The labels use $\lambda_\mathrm{th} = 0.65$ and
$\sigma_\mathrm{eff} = 1\thinspace h^{-1}\thinspace\mathrm{Mpc}$, except where Sections 17 and 19 say otherwise.

![Nine panels showing the labels for eigenvalue thresholds from -0.2 to 2.6.](figures/threshold_comparison.png)

*The same slice labeled with nine different thresholds* $\lambda_\mathrm{th}$, *from* $-0.2$ (*top
left) to 2.6 (bottom right). Dark purple is void, blue is wall, green is
filament, yellow is halo. Axes are in grid cells. At 0 the voids are small
isolated pockets; at 0.65 (middle right) they connect into the large empty
regions seen by eye. This plot is from an earlier exploration and uses a
different color scheme from the other figures.*

In TNG300 this gives roughly 65% void, 26% wall, 9% filament and 0.5% halo
by volume. The classes are strongly imbalanced.

The labels always come from the full dark-matter field, even
when the input is a sparse set of subhalos.

## 5. The segmentation problem

Formally: given an input field $x \in \mathbb{R}^{512^3 \times C}$ (C input
channels), predict a label $y_v \in \lbrace 0, 1, 2, 3\rbrace$ (void, wall, filament,
halo) for every voxel v. In computer vision this is semantic
segmentation: every pixel (here, voxel) gets a class, but separate
objects of the same class are not told apart. Turning void voxels into
separate voids is a later step (Section 17).

Why it is hard:

- Sparse input: At $\lambda = 10$ a typical void voxel is $5\text{–}10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ from the
  nearest subhalo. Walls are thin (about $1\text{–}2\thinspace h^{-1}\thinspace\mathrm{Mpc}$) and often contain no
  subhalo at all. The input doesn't have enough information to
  locate every wall, so some error is unavoidable.
- Non-local labels: $\phi$ depends on $\delta$ everywhere through Poisson's equation,
  so the label at a point depends on matter well away from it. The network
  needs to see a large neighborhood.
- Imbalance: Halo voxels are 0.5% of the volume.

## 6. The network: a 3D U-Net

![Diagram of a U-Net: a density cube goes in, is compressed through several levels, expanded again, and a label cube comes out.](figures/unet.png)

*The U-Net. A small cube of the density field (a) goes into the network (b).
The left half (orange) repeatedly halves the resolution to see larger
structures; the right half (green) builds the resolution back up; the grey
arrows carry fine detail straight across. The output (c) is a label for every
voxel. Figure by M. A. Aragon-Calvo for Kumagai et al. (2026), adapted from
Aragon-Calvo (2019). It shows 3 levels and* $128^3$ *inputs; the default
here is 4 levels, and the main model has 5.*

A convolutional neural network (CNN) applies the same small filter at
every position. One 3D convolution layer with $C_\mathrm{in}$ input and
$C_\mathrm{out}$ output channels computes

$$
z_{c'}(\mathbf{v}) = b_{c'} + \sum_{c=1}^{C_\mathrm{in}} \sum_{\mathbf{u} \in \lbrace-1,0,1\rbrace^3} w_{c',c}(\mathbf{u})\thickspace x_c(\mathbf{v} + \mathbf{u}),
$$

for a 3 × 3 × 3 filter. The weights w and biases b are learned. Because the
same weights apply everywhere, a CNN responds the same way to a structure
wherever it appears (translation equivariance). It is not automatically
rotation equivariant: a rotated input generally gives a different response.

Each convolution is followed by batch normalization and a ReLU (rectified linear
unit):

$$
\hat z = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad
\tilde z = \gamma \hat z + \beta, \qquad
\mathrm{ReLU}(\tilde z) = \max(0, \tilde z),
$$

where $\mu_B$ and $\sigma_B^2$ are the mean and variance over the current batch and $\gamma$,
$\beta$ are learned. At prediction time, running averages of $\mu$ and $\sigma^2$ collected
during training are used instead (momentum 0.99).

U-Net structure (Ronneberger et al. 2015, 3D version by Çiçek et al.
2016):

- The encoder applies two convolutions, then halves the resolution with
  2 × 2 × 2 max pooling (keep the largest of 8 values). It repeats this,
  doubling the number of filters at each level: 16, 32, 64, 128 (depth 4)
  or up to 256 (depth 5).
- The decoder doubles the resolution again with transposed convolutions
  and, at each level, concatenates the encoder features from the same
  resolution (skip connections). These carry back the fine detail that
  pooling discarded.
- A final 1 × 1 × 1 convolution gives four numbers per voxel, the logits
  $z_c$, and a softmax turns them into class scores:

$$
s_c = \frac{e^{z_c}}{\sum_{c'} e^{z_{c'}}}, \qquad s_c \ge 0, \quad \sum_c s_c = 1 .
$$

We call these class scores, not probabilities. Nothing in training
guarantees that a score of 0.7 means "void 70% of the time"; whether it does
is something we measure (calibration, Section 11). The predicted class is
the one with the highest score, $\hat y = \arg\max_c s_c$.

Receptive field: The output at one voxel depends only on inputs within
some distance, its receptive field. Each $3^3$ convolution adds one cell on each
side, and each pooling doubles the size of everything after it. Each extra
level of depth therefore roughly doubles how far the network can see. In
practice the network relies mostly on a smaller region, the *effective*
receptive field; we measured about $12\text{–}15\thinspace h^{-1}\thinspace\mathrm{Mpc}$. That is comparable to
void sizes, which is why more depth helped.

## 7. Data splits

We have one simulation box, so all training and evaluation data come from
it. A model has to be scored on data it was not trained on and that played no
part in choosing it, or the score says little about how it does on new data.

The box is cut along x into three slabs, before anything else happens:

| Part | x cells | Thickness | Used for |
|---|---|---|---|
| Training | [0, 324) | $129.7\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | fitting the weights; normalization; class weights |
| Buffer | [324, 340) | $6.4\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | nothing |
| Validation | [340, 410) | $28.0\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | choosing the best epoch; early stopping |
| Buffer | [410, 426) | $6.4\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | nothing |
| Test | [426, 496) | $28.0\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | final scores only |
| Buffer | [496, 512) | $6.4\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | nothing (it borders the training slab through the periodic wrap) |

Training crops are drawn only from inside the training slab, and
validation crops only from inside the validation slab. No test voxel is ever
used for training or for any decision about the model.

Limitations: the slabs come from one box, and a large void can span two
slabs, so the test set is unseen but not statistically independent of the
training set. Two other simulations give an independent test (Section 12).

How the first DeepVoid paper split the data: The paper cut the box into
$128^3$ subcubes, stored each with three rotated copies (90°, 180°, 270° about
one axis), and split all copies 80/20 at random into training and
validation. Rotated copies of the same region therefore usually ended up on
both sides. The paper treated a rotated subcube as a new example, because a
convolutional network is not rotation-invariant, and reported its scores on
that validation set, saying so.

We tested whether the rotated copies in training help the model on the
validation regions. We trained a model on subhalos at $\lambda = 10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ with
the paper's split (64 non-overlapping subcubes, four rotations each, 80/20
over copies), after first setting aside 16 subcubes that the model never
saw in any orientation. Every validation subcube had a rotated copy of its
region in training. If those copies helped, validation would score higher
than the 16 unseen subcubes. It does not:

| Mean over regions | Validation (29 regions) | Unseen test (16 regions) | Difference |
|---|---|---|---|
| Four-class MCC | $0.543 \pm 0.005$ | $0.548 \pm 0.006$ | $-0.005 \pm 0.008$ |
| Void MCC | $0.597 \pm 0.005$ | $0.603 \pm 0.007$ | $-0.007 \pm 0.009$ |

Errors are standard errors over regions; the error on the difference adds
them in quadrature. The difference is consistent with zero, and an advantage
larger than about 0.01 in MCC is excluded at $2\sigma$. For this model, a rotated
copy of a training region is as good as a new region. The test covers one
model (depth 3, 32 filters, trained directly at $\lambda = 10$ with the new
optimizer settings); we did not repeat it for the dense dark-matter model or
the curriculum models.

Wedges for redshift space: With an observer at a corner of the box (Section
13), slabs at different x are also at different distances from the observer,
so the training and test regions would look different for that reason alone.
Those models are split by angle instead, in azimuth around the z axis through
the observer. Validation is 33.4° to 45°, test is 45° to 56.6°, and the model
trains on both sides of them, on 66% of the box. There are no gaps between
the wedges. Scores against distance from the training region (notebook 26)
show no consistent rise close to it.

A second test of rotated copies: The table above is one model in real space.
We repeated the question for the galaxy model of Section 16, with 64 subcubes
on a $256^3$ grid and three runs that each hold out a different eight. Having
trained on a subcube in other orientations raises its four-class MCC by 0.005
to 0.008 over the whole subcube, and by 0.012 to 0.021 in its center
(notebook 36). So here there's a small gain, and our scores come from regions
the model never saw in any orientation.

## 8. Inputs: normalization and the smoothed channel

Normalization: Densities span many orders of magnitude, and most cells
at large $\lambda$ are empty. We use

$$
x = \frac{\log_{10}(\rho/\bar\rho + 10^{-3}) - \mu}{s},
$$

where the $10^{-3}$ keeps empty cells finite, and $\mu$ and $s$ are the mean and
standard deviation of $\log_{10}(\rho/\bar\rho + 10^{-3})$ over the training
slab only. The same $\mu$ and $s$ are saved with the model and used at prediction
time.

Smoothed second channel: A sparse field is mostly zeros, so a $3^3$ filter
almost never sees a tracer. We add a second channel: the same tracer field
smoothed with a Gaussian of width proportional to the spacing,

$$
\rho_s(\mathbf{x}) = \int \rho(\mathbf{x}')\thinspace \frac{e^{-|\mathbf{x}-\mathbf{x}'|^2/2\sigma^2}}{(2\pi\sigma^2)^{3/2}}\thinspace d^3x', \qquad \sigma = \lambda/2 ,
$$

computed on the grid with periodic boundaries. It is normalized the same way
with its own $\mu$ and $s$. The raw channel is kept, so no information is lost;
the smoothed channel gives every voxel an estimate of the local tracer
density at a scale matched to the sampling. This was the largest single
improvement at $\lambda = 10$.

## 9. Training

Crops and batches: Each step draws $B = 8$ crops of $96^3$ cells
($38\thinspace h^{-1}\thinspace\mathrm{Mpc}$) at random positions in the training slab. For each crop, the
tracer spacing is drawn at random from {3, 5, 7, 10}, so one model learns
all spacings. Mixing spacings within a batch matters: batch normalization
statistics computed on a batch of a single spacing would not match the
running averages used at prediction time.

Augmentation: A cube has 48 symmetries: 6 permutations of the axes
times 8 combinations of axis reflections (the octahedral group). One is
applied at random to each batch. The physics has no preferred direction, so
this effectively multiplies the training data, and it pushes the network to
treat a structure the same way in any orientation.

Loss: For one voxel with true class y and scores s, the cross-entropy is
$-\log s_y$: zero for a perfect, confident prediction, large for a confident
wrong one. Because the classes are imbalanced, each class gets a weight

$$
w_c \propto f_c^{-1/2}, \qquad \sum_c f_c\thinspace w_c = 1,
$$

where $f_c$ is the fraction of training voxels in class $c$. Rare classes count
more, but less extremely than with full inverse-frequency weights, and the
average voxel weight is 1. The loss over a batch of voxels V is

$$
\mathcal{L} = -\frac{1}{|V|} \sum_{v \in V} w_{y_v} \log s_{v, y_v} .
$$

Two optional terms (Sections 16 and 19 have others):

- Void-vs-rest term: Adds $w_v$ times the binary cross-entropy of the
  void score: $-[\thinspace\mathbb{1}(y = \mathrm{void}) \log s_\mathrm{void} + (1 - \mathbb{1}(y = \mathrm{void})) \log(1 - s_\mathrm{void})\thinspace]$.
  In practice it moved the void boundary without making it more accurate.
- Deep supervision: Extra outputs at 1/2, 1/4, … resolution, trained
  against the labels averaged over $2^\ell \times 2^\ell \times 2^\ell$ blocks (so a block that
  straddles a boundary has fractional targets), with weights proportional
  to $2^{-\ell}$. This gives the deep layers a direct training signal.

Optimizer: Weights $\theta$ are updated by AdamW (the Adam optimizer with
decoupled weight decay; Loshchilov & Hutter 2019). With gradient $g_t$ at step $t$:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t, &
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, &
\hat v_t &= \frac{v_t}{1-\beta_2^t}, \\
\theta_t &= \theta_{t-1} - \eta_t \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + w_d\thinspace \theta_{t-1} \right), & &
\end{aligned}
$$

with $\beta_1 = 0.9$, $\beta_2 = 0.999$, weight decay $w_d = 10^{-3}$ (the package default is $10^{-4}$), and gradients clipped to
norm at most 1. The learning rate $\eta_t$ rises linearly for 3 epochs, then
follows a cosine decay to 1% of its peak ($10^{-3}$):

$$
\eta(t) = \eta_\mathrm{min} + \tfrac12 (\eta_\mathrm{max} - \eta_\mathrm{min}) \left[ 1 + \cos\left( \pi\thinspace \frac{t - t_w}{T - t_w} \right) \right] .
$$

Weight averaging (EMA): Alongside the trained weights we keep an
exponential moving average,

$$
\bar\theta \leftarrow \beta\thinspace \bar\theta + (1 - \beta)\thinspace \theta, \qquad \beta = \min\negthinspace\left(0.999,\ \frac{1 + k}{10 + k}\right) \text{ at step } k ,
$$

which smooths out step-to-step noise. The averaged weights are the ones
validated, saved and used for prediction.

Model selection and early stopping: An epoch is 200 steps. After each
epoch the averaged weights are scored on fixed $64^3$ crops from the validation
slab. The best epoch is saved. Training stops when the score has not
improved by at least 0.002 for 15 epochs.

## 10. Predicting a whole box

The network is fully convolutional, so it can predict on crops of any size
divisible by $2^{\mathrm{depth}-1}$. Near the edge of a crop it sees less context, so
those predictions are worse. To predict the whole $512^3$ box we:

1. cover it with $128^3$ crops whose centers are 64 cells apart, wrapping
   around the periodic faces;
2. keep only the central $64^3$ of each crop, discarding a 32-cell margin;
3. assemble the kept pieces, which tile the box exactly once.

The 32-cell margin ($12.8\thinspace h^{-1}\thinspace\mathrm{Mpc}$) matches the effective receptive field;
with 16 cells, seams between tiles were visible.

## 11. Evaluation

Final scores are computed on the test region only. Comparisons between
settings, and the more detailed checks, use the validation region, and we say
so where we quote them.

Confusion matrix: $C_{kl}$ counts voxels of true class k predicted as l.
Normalizing each row by its sum gives, for example, the fraction of true
wall voxels predicted as void.

Per-class scores: For one class treated against the rest, with true
positives TP, false positives FP, false negatives FN and true negatives TN:

$$
\mathrm{precision} = \frac{TP}{TP + FP}, \qquad
\mathrm{recall} = \frac{TP}{TP + FN}, \qquad
F_1 = \frac{2\thinspace TP}{2\thinspace TP + FP + FN}, \qquad
\mathrm{IoU} = \frac{TP}{TP + FP + FN} .
$$

Precision is purity (of the voxels called void, how many are void); recall
is completeness (of the true void voxels, how many were found). IoU is the intersection over union: the overlap between predicted and true
void voxels divided by their union. F1 is the harmonic mean of precision and
recall. The two are related by $\mathrm{IoU} = F_1/(2 - F_1)$.

Matthews correlation coefficient (MCC): For a two-class problem,

$$
\mathrm{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}} .
$$

It is the Pearson correlation between the true and predicted binary labels:
1 for perfect, 0 for no better than chance, $-1$ for perfectly wrong. Unlike
accuracy, it is not fooled by imbalance. A model that calls everything void
gets 65% accuracy here but MCC 0. Void MCC treats void against
everything else and is our headline score.

For K classes we use Gorodkin's (2004) generalization:

$$
\mathrm{MCC} = \frac{c\thinspace s - \sum_k p_k t_k}{\sqrt{\left(s^2 - \sum_k p_k^2\right)\left(s^2 - \sum_k t_k^2\right)}},
$$

with $c = \sum_k C_{kk}$ (correct), $s = \sum_{kl} C_{kl}$ (total),
$t_k = \sum_l C_{kl}$ (true count of k) and $p_k = \sum_l C_{lk}$ (predicted
count of k). It is still 1 for perfect and 0 for chance, but with more than
two classes it cannot reach $-1$: its lowest possible value lies between $-1$
and 0 and depends on how the true classes are distributed.

Balanced accuracy is the mean of the per-class recalls.

Precision–recall curves: Instead of argmax, call a voxel void when
$s_\mathrm{void} \ge t$, and sweep t from 0 to 1. Each t gives a (recall,
precision) pair. The average precision summarizes the curve:

$$
\mathrm{AP} = \sum_k (R_k - R_{k+1})\thinspace P_k .
$$

A threshold can be tuned on the validation slab and reported alongside the
argmax scores. It trades purity for completeness, which matters when
building a catalog.

Calibration: Group test voxels into 10 bins of void score. In bin b,
compare the mean void score $\bar s_b$ with the fraction of voxels that
really are void, $\bar f_b$. The expected calibration error is

$$
\mathrm{ECE} = \sum_b \frac{n_b}{N}\thinspace \left| \bar f_b - \bar s_b \right| ,
$$

where $n_b$ is the number of voxels in bin $b$. Small ECE means the void score
can be read as a void frequency, for this data.

## 12. Results so far

Test slab, argmax predictions, one model for all four spacings (depth 5,
smoothed channel):

| $\lambda$ ($h^{-1}\thinspace\mathrm{Mpc}$) | Void MCC | Four-class MCC |
|---|---|---|
| 3 | 0.918 | 0.885 |
| 5 | 0.880 | 0.842 |
| 7 | 0.825 | 0.781 |
| 10 | 0.736 | 0.683 |

![Five panels for tracer spacing 10: the smoothed input, the true classes, the predicted classes, the void score, and the misclassified voxels.](figures/prediction_L10.png)

*The hardest case, tracer spacing* $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$, *on one slice of the test slab
(depth 5 with deep supervision). From left: the smoothed tracer field the
network is given, the true classes, the predicted classes, the void score,
and the voxels the model got wrong, colored by their true class. Most errors
are true wall (green) predicted as void: thin walls with no tracer nearby.*

![Line chart of void MCC against tracer spacing for the depth-4 and depth-5 models.](figures/void_mcc_vs_spacing.png)

*Void MCC on the test slab against tracer spacing. Depth 4 is the mean of
three seeds, which differ by at most 0.002; depth 5 is a single run.*

At $\lambda = 10$, about 27% of true wall voxels are predicted void, and the model's
void scores depend mostly on distance to the nearest tracer. Thin walls
with no tracer nearby barely show up in the input. Retraining with
different random seeds changes the scores by at most 0.002.

How much is lost to distance: At $\lambda = 10$, 32% of test voxels are more than
$8\thinspace h^{-1}\thinspace\mathrm{Mpc}$ from any tracer, but those aren't the main problem,
because most of them are void and the model calls them void. If every voxel
beyond $8\thinspace h^{-1}\thinspace\mathrm{Mpc}$ were right, the four-class MCC would only go from 0.683 to
0.720. If every voxel beyond 4 were right, it would be 0.902. Most of the
loss is 4 to $8\thinspace h^{-1}\thinspace\mathrm{Mpc}$ from a tracer, at the walls between
voids (notebook 14).

On other simulations: The same model, without retraining, scores 0.881, 0.834,
0.769 and 0.678 in four-class MCC over the whole Bolshoi box at $\lambda = 3$,
5, 7 and 10, within 0.012 of TNG300. The Small MultiDark Planck simulation
(SMDPL) comes on a coarser grid, so there the comparison is with TNG300 at the
same voxel size: 0.82, 0.78 and 0.64 on SMDPL at $\lambda = 3$, 5 and 10, against 0.81,
0.77 and 0.62. The three simulations use different codes, box sizes, halo
finders and cosmologies (notebooks 12 and 16).

## 13. Redshift space

A survey measures redshifts, so each galaxy appears shifted along the line of
sight by its own velocity. At $z = 0$, with distances in
$h^{-1}\thinspace\mathrm{Mpc}$ and velocities in $\mathrm{km\thinspace s^{-1}}$,

$$
\mathbf{s} = \mathbf{x} + \frac{\mathbf{v}\cdot\hat{\mathbf{r}}}{100}\thinspace\hat{\mathbf{r}},
$$

where $\hat{\mathbf{r}}$ points from the observer to the galaxy. We move the
tracers this way and leave the labels in real space, so the network has to
learn to undo the distortion as well as label the web.

One direction for the whole box: The simplest version takes the z axis as the
line of sight everywhere, as if the observer were infinitely far away. The
box stays periodic. Training keeps z fixed, so only the 16 cube symmetries
that do so are used. On the test slab the four-class MCC is 0.698, 0.677,
0.653 and 0.595 at $\lambda = 3$, 5, 7 and 10. Voids hold up best and halos
worst, because the random velocities inside a halo smear it out along the
line of sight (notebook 13).

![Slices through the test slab in redshift space at tracer spacings 3 and 10: the input, the true classes, the prediction and the misclassified voxels.](figures/rsd_slices_L3_L10.png)

*A slice of the test slab with the line of sight vertical, at* $\lambda = 3$ *and
10. The input is in redshift space, smoothed with* $\sigma = \lambda/2$. *The true classes are in real space.*

An observer in the corner: In a real survey the line of sight changes from
galaxy to galaxy. We put an observer at one corner of the TNG300 box and move
every tracer along its own line of sight. The box then has real edges, so
nothing wraps around, and one octant of the sky is seen. A copy of the box
shifted by half a side in y and z gives a second view of the same structures.

The network is told the direction of the line of sight. Giving it
$\hat{\mathbf{r}}$ as extra input channels did nothing: the model
ignored them. What works is using $\hat{\mathbf{r}}$ to scale and shift the
features inside every block of the U-Net (`model.los_conditioning`), an
extension of FiLM (feature-wise linear modulation; Perez et al. 2018) with a
different value at each voxel. On the test wedge (four-class MCC):

| $\lambda$ ($h^{-1}\thinspace\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Not told the direction | 0.645 | 0.629 | 0.606 | 0.557 |
| Told the direction | 0.686 | 0.668 | 0.640 | 0.582 |

Feeding this model a wrong direction lowers its scores a lot (notebook 26), so it
does use it. The corner is the easiest place to put an
observer, and it's very close to everything in a box this small. Scoring the
same model with the observer moved 150 and $450\thinspace h^{-1}\thinspace\mathrm{Mpc}$ outside
the box costs roughly 0.01 and 0.02.

## 14. A mock survey

A survey also has an edge. To see what that does, we made a mock from SMDPL,
a different simulation with a larger box ($400\thinspace h^{-1}\thinspace\mathrm{Mpc}$). An observer at one corner
sees one octant out to $333\thinspace h^{-1}\thinspace\mathrm{Mpc}$ ($z = 0.114$). The
tracers are the most massive halos and subhalos, as many per unit volume as SDSS has
galaxies brighter than $M_r = -20$, which gives
$\lambda \approx 5.5\thinspace h^{-1}\thinspace\mathrm{Mpc}$.

It only imitates a volume-limited sample. The halos have no luminosities, so
halo mass stands in for them, and there's no SDSS footprint, no holes and no
fiber collisions.

Inside the survey the model does nearly as well as with the whole box. The
exception is the outer edge, where it takes the empty space beyond the survey
for a void (notebook 24).

## 15. The SDSS DR7 mask

A real survey also has an irregular footprint, holes, and places where only
some of the galaxies have redshifts. We put those into the training using the
mask of the seventh SDSS data release (DR7), from the New York University
Value-Added Galaxy Catalog (NYU-VAGC; Blanton et al. 2005):

| Piece | What it is |
|---|---|
| Window | 7,967 deg² of sky, on 1 arcmin cells |
| Completeness | the fraction of target galaxies with good redshifts in each sector, median 0.90 |
| Bright stars | about 200,000 circular holes, median radius 0.84 arcmin, 1.9% of the window |

Each training crop is made from the tracer catalog on the fly:

1. Turn the footprint to a random orientation around the corner observer and
   draw a survey depth between 100 and $355\thinspace h^{-1}\thinspace\mathrm{Mpc}$.
2. Keep each tracer with a probability equal to the completeness in its
   direction, and drop those behind a bright star.
3. Weight the tracers that are left by one over the completeness.
4. Divide the smoothed density by the smoothed observed volume, so an edge
   doesn't look like an underdensity.
5. Add a channel that says which voxels were observed. Voxels that weren't
   don't count in the loss or the scores.

The simulation box is a much cleaner sample than any survey, and the mask puts
back some of what a survey does to the data, so the scores go down. To see how
much, we trained the luminosity-only galaxy model of Section 16 with and
without the mask. The masked one is scored through four orientations of the
footprint, on observed voxels only (four-class MCC, validation wedge, corner
view):

| $\lambda$ ($h^{-1}\thinspace\mathrm{Mpc}$) | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Whole wedge, no mask | 0.645 | 0.623 | 0.585 | 0.538 |
| Through the DR7 mask | 0.619 | 0.597 | 0.564 | 0.513 |
| Through the mask, within $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ of the edge | 0.573 | 0.541 | 0.510 | 0.456 |
| Through the mask, with the wider smoothing and thin-wall loss | 0.625 | 0.603 | 0.569 | 0.516 |

The mask costs the luminosity-only model 0.02 to 0.03. The edge here is the
survey's far edge, the edge of the footprint or a face of the box, whichever is
nearest.
Voids lose little: their F1 is 0.92 to 0.89 without the mask and 0.91 to 0.88
through it. Halos are lost. The model without the mask finds very few (F1 of
0.05 or less) and the one trained through it predicts none.

The last row adds two of the three changes of Section 16 to the masked model
(galaxy color doesn't work with the mask yet). The MCC goes up by 0.003 to
0.006 here and by 0.008 to 0.016 in the shifted view. The clearer change is in
the walls: 21% of true wall voxels are called void at $\lambda = 3$ instead of
26%, and 36% instead of 42% at $\lambda = 10$. In exchange, about 10% of void
voxels are called wall instead of 7%. This model also trained for longer (99
epochs against 53), so not all of the gain has to come from the two changes.
All of these are single runs (notebook 26).

Missing so far: fiber collisions (which happen most in dense regions, while
our thinning is random within a sector) and the changes in the magnitude limit
across the sky. Code: `observe/sky_mask.py`, `survey_inputs.py`,
`survey_sampler.py` and `survey_run.py`. Notebooks: 29 to 31 for the mask and the
crops, 26 for the scores.

## 16. Galaxies instead of subhalos

A survey can't rank subhalos by mass. So we also train on TNG300-1 galaxies
ranked by their r-band luminosity, with dust, and weighted by luminosity
(`observe/photometry.py`, notebook 25). The number density at each $\lambda$ is the same as before.

Luminosity says less about the dark matter than mass does. With luminosity
alone, the four-class MCC on the validation wedge is 0.037 to 0.053 lower than
with subhalos. Three additions win some of that back:

- the galaxies' $g - r$ color, as another channel;
- the luminosity density smoothed more widely, at $\sigma = \lambda$;
- a loss in which voxels in thin walls (up to $2.4\thinspace h^{-1}\thinspace\mathrm{Mpc}$ thick) count three times as much.

| $\lambda$ ($h^{-1}\thinspace\mathrm{Mpc}$), validation wedge | 3 | 5 | 7 | 10 |
|---|---|---|---|---|
| Subhalos, weighted by mass | 0.682 | 0.666 | 0.638 | 0.585 |
| Galaxies, luminosity only | 0.645 | 0.623 | 0.585 | 0.538 |
| Galaxies, with the three additions | 0.672 | 0.645 | 0.604 | 0.548 |

These are single runs. The galaxy models were trained without class weights and
the subhalo model with them, so the gap isn't only about the tracers. The galaxies are matched to a number density, not a
magnitude limit. At the same number density, TNG300-1 galaxies come out about
0.7 mag fainter than SDSS galaxies, so a magnitude cut can't be carried over
directly from one to the other.

## 17. From voxels to a void catalog

Measurements in cosmology need individual voids, with positions, sizes and
shapes. The simplest way to get them from void voxels:

1. Take the predicted void voxels (or those with $s_\mathrm{void} \ge t$).
2. Group touching voxels into connected components: two void voxels
   belong to the same void if they share a face (6-connectivity) or also an
   edge or corner (18- or 26-connectivity).
3. For each void, compute its volume V, effective radius
   $R_\mathrm{eff} = (3V/4\pi)^{1/3}$, and center (for example the volume
   centroid, with care at the periodic faces).
4. Do the same with the true T-web labels and compare: number of voids, the
   distribution of $R_\mathrm{eff}$, center offsets, and overlap of matched
   voids.

This isn't enough on its own. At $\lambda_\mathrm{th} = 0.65$ the void voxels
are nearly all connected: one region holds more than 99% of the void volume.
So `deepvoid.voids` splits it up. For each void voxel it finds the distance to
the nearest wall, filament or halo. The peaks of that distance are the void
centers. Two neighboring voids are merged if the opening between them is
nearly as wide as the smaller void. How close counts as "nearly" is a setting,
$\Delta$ (not the cell size of Section 3), and the data don't pick a value for it, so the code keeps the full
merger tree and you can cut it at whatever $\Delta$ you like.

This is one way to split the void voxels, and we use it to show what a catalog
can look like. The void counts and sizes in the rest of this document depend on
it, with $\Delta = 1\thinspace h^{-1}\thinspace\mathrm{Mpc}$ unless stated otherwise. The voxel
classes don't. In TNG300, the same true void voxels split into 1124, 585 or 238
voids at $\Delta = 0.5$, 1 or $2\thinspace h^{-1}\thinspace\mathrm{Mpc}$ (notebook 17). If your
question needs another definition of a void, start from the classes or the class
scores and split them your own way.

### Choosing a split for your question

Some examples of what [the uses in Section 1](#what-people-measure-with-voids) ask of a catalog.
These are starting points from the literature. We haven't tested them with
DeepVoid.

- ISW effect: The signal follows the gravitational potential, so it's strongest
  in regions that are both large and empty. Granett, Neyrinck & Szapudi (2008)
  stacked the CMB on the 50 supervoids with the highest density contrast.
  Nadathur, Hotchkiss & Crittenden (2017) found that a void's size and average
  density contrast together trace the potential better than its size or its
  minimum density alone. That favors joining neighboring voids into large ones (a
  large $\Delta$) and ranking them by size and emptiness. The emptiness has to come
  from the tracers, since DeepVoid predicts classes and not a density.
- AP test: The stack needs many voids, and each needs a center. Nadathur et al.
  (2019) put the center in the largest empty sphere and kept the larger half of
  their voids. In the forecast of Lavaux & Wandelt (2012), the result depends
  strongly on how small a void the survey can resolve. How you split the voids
  changes both the centers and the number of small voids.
- Void size function: The counts depend directly on the split, so it has to match
  the theory they're compared with. A common step is to rescale each void until
  it encloses a fixed density contrast, and to remove overlaps (Contarini, Verza
  & Pisani 2026).
- Galaxies in voids: Here the edges matter more than the split, because galaxies in
  walls can end up counted as void galaxies (Zaidouni et al. 2024). You can keep
  only void voxels with a high void score, or those some distance from any wall,
  and skip splitting altogether.

Whatever you choose, voids close to the tracer spacing in size are unreliable. A
common cut is 2 to 2.5 times the mean separation (Contarini, Verza & Pisani 2026).

### What limits the catalogs

The biggest problem left is merging. If the model misses the thin wall
between two voids, changing $\Delta$ won't bring it back. At $\lambda = 5$ it
recovers 68% of the true voids. At $\lambda = 10$ it recovers only 16%, and 69%
end up inside a bigger void.

### Compared with VoidFinder and VIDE

We ran two standard void finders on the same subhalos. VoidFinder (El-Ad &
Piran 1997; Hoyle & Vogeley 2002) builds voids from large, nearly empty
spheres, and we use the version in the Void Analysis Software Toolkit (VAST;
Douglass et al. 2022). VIDE (Sutter et al. 2015) joins Voronoi cells around
density minima, and we use [pyVIDE](https://github.com/nicosmo/pyVIDE). Both
keep their default settings at every $\lambda$. This is the share of each
catalog's void volume that the T-web calls void. The T-web's voids fill 65%
of the box, so a random volume would give 0.65:

| $\lambda$ ($h^{-1}\thinspace\mathrm{Mpc}$) | 3 | 5 | 10 |
|---|---|---|---|
| DeepVoid | 0.97 | 0.96 | 0.90 |
| VoidFinder | 0.95 | 0.84 | 0.68 |
| VIDE | 0.63 | 0.63 | 0.65 |

DeepVoid is trained on the T-web's voids and the other two define a void
differently, so the table shows how far apart the definitions are. VIDE's
voids reach up to the density ridges around them and include walls (notebook
18).

### Voids in the mock survey

The same comparison on the mock survey of Section 14 uses Voronoi Voids (V²)
from VAST in place of pyVIDE, which needs a periodic box. V² is run with
VAST's settings for SDSS DR7 and VIDE's rules for joining and dropping voids, and
VoidFinder with VAST's default settings.

![A slice through the SMDPL mock survey with the true voids and the voids from DeepVoid, VoidFinder and V2, one color per void.](figures/smdpl_mock_voids.png)

*Voids in one slice of the SMDPL mock, one color per void. The true voids are
in real space. The others are found from redshift-space tracers.*

For true voids with $R_\mathrm{eff} > 10\thinspace h^{-1}\thinspace\mathrm{Mpc}$, DeepVoid matches 33% one to one with tracers from the
whole box, and 30% with only those inside the survey. Counting a DeepVoid
void that covers several true ones as a match for each, those become 80% and
76%. Most of the difference from the truth is merging, with or without the
survey's edge (notebook 34).

### Other void definitions

At a T-web threshold of zero, a void is where all three eigenvalues are
negative. Those voids are separate on their own, so there's no $\Delta$ to
choose. With labels smoothed at $2\thinspace h^{-1}\thinspace\mathrm{Mpc}$ there are about 340 of
them on the $256^3$ grid with $R_\mathrm{eff} \ge 3\thinspace h^{-1}\thinspace\mathrm{Mpc}$ in TNG300, and they fill 14% of the box.

The V-web (Hoffman et al. 2012) uses the velocity shear instead of the tidal
tensor. In linear theory the two agree. In TNG300 most V-web voids sit inside
T-web voids and are slightly smaller, because near the edges the flow already
compresses along one axis where the tidal field doesn't yet. `labels/vweb.py`
makes these labels (notebooks 20 and 33).

## 18. The real SDSS galaxies

This is the first run on a real survey. There's no true answer to score
against here, so we look at three things: whether the prediction looks like it
does in TNG300, how its voids compare with published catalogs of the same part
of the sky, and whether they're empty in someone else's estimate of the dark
matter.

### The galaxies

They come from the same catalog as the mask, NYU-VAGC: galaxies brighter than
$M_r = -20$ with $0.02 < z < 0.106$ in the northern part of the survey. That's
113,495 galaxies over 7,069 deg², in a volume of 21 million
$(h^{-1}\thinspace\mathrm{Mpc})^3$, with $\lambda = 5.5\thinspace h^{-1}\thinspace\mathrm{Mpc}$. The brightness and
redshift limits go together, so that a galaxy at the brightness limit can be
seen all the way to the far edge.

When two galaxies are very close on the sky, SDSS often couldn't measure both
(a fiber collision), and the catalog can fill in the missing redshift with the
neighbor's. We leave those galaxies out, as missing galaxies were in
training. It thins out clusters and filaments more than voids.

The model is the last row of the table in Section 15, trained on TNG300-1
galaxies through this mask, with no retraining. It needs positions,
luminosities and the mask. It predicts void in 68% of the volume. On the
TNG300 validation wedge, seen through the same mask, it predicts 66%. The
Sloan Great Wall comes out as a long wall with filaments along it.

### Next to the published catalogs

We split the void voxels into voids as in Section 17, and set them next to the
DR7 catalogs of Douglass, Veyrat & BenZvi (2023), who ran VoidFinder and V² on
a slightly different set of SDSS galaxies. Everything is compared in the volume
both cover.

![Slices through the real SDSS galaxies with the voids from DeepVoid and from the published VoidFinder catalog, one color per void.](figures/dr7_void_slices.png)

*Voids in two slices of SDSS DR7, one color per void, with the observer at the
bottom center. Left: DeepVoid, which predicts the real-space classes. Right:
VoidFinder, from redshift-space galaxies. Black dots are the galaxies near each
slice, in redshift space. The dashed line is* $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ *inside
the survey's edge, measured in three dimensions, so it also reacts to an edge
just below the slice.*

| Voids with $R_\mathrm{eff} > 10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ | Number | Median $R_\mathrm{eff}$ ($h^{-1}\thinspace\mathrm{Mpc}$) | Largest $R_\mathrm{eff}$ ($h^{-1}\thinspace\mathrm{Mpc}$) |
|---|---|---|---|
| DeepVoid | 875 | 13.9 | 29.1 |
| VoidFinder | 935 | 15.6 | 30.6 |
| V², VIDE rules | 445 | 16.9 | 53.1 |
| V², REVOLVER rules | 444 | 19.7 | 40.9 |

DeepVoid and VoidFinder mostly agree on where the voids are: DeepVoid calls
82% of the volume inside VoidFinder's voids void, and 43% of the volume outside
them. They split it up differently. VoidFinder's voids are built from spheres,
while DeepVoid's follow the T-web and have irregular shapes, so a void in one
catalog rarely has an exact partner in the other.

### Next to the reconstructed dark matter

Jasche, Leclercq & Wandelt (2015) worked out which dark matter density could
have produced the SDSS galaxies. They start from the early universe, let
gravity act, and keep the versions that match what SDSS saw. Their public map
is the average of many such versions, on voxels of $2.93\thinspace h^{-1}\thinspace\mathrm{Mpc}$.

![Mean dark matter density around void centers for the four void catalogs, in three versions that treat voids at the survey's edge differently.](figures/dr7_void_matter_profiles.png)

*The reconstructed dark matter density around void centers, averaged over each
catalog's voids. Distances are in units of each void's radius. The three panels
treat voids at the survey's edge differently, and it hardly matters.*

All four catalogs' voids are empty in this map. At the center the density is
0.34 of the cosmic mean for DeepVoid and VoidFinder, and 0.39 to 0.40 for V².
It rises to a ridge just outside the void: 1.10 times the mean for DeepVoid,
1.06 for VoidFinder and 1.18 to 1.22 for V².

DeepVoid's four classes also come out in the right order. This is the mean
density in each class over the cosmic mean, next to TNG300, where the dark
matter is known (averaged to about the same voxel size):

| | Void | Wall | Filament | Halo |
|---|---|---|---|---|
| SDSS DR7, predicted classes | 0.57 | 1.54 | 3.61 | 6.18 |
| TNG300, predicted classes | 0.41 | 1.29 | 5.13 | 17.3 |
| TNG300, true classes | 0.38 | 1.20 | 4.39 | 12.6 |

![Distribution of the dark matter density in each class, for SDSS DR7 and for TNG300.](figures/dr7_density_in_classes.png)

*How the density is spread within each class.*

The SDSS numbers are closer to 1. Averaging many versions of the density
smooths out its extremes, which pushes them that way, but we haven't measured
how much of the difference that explains. The model predicts very few halo
voxels, 0.006% of the volume, so that column is rough.

### What to keep in mind

- The reconstruction uses the same SDSS catalog, mostly fainter galaxies than
  ours. Two very different methods agree, but it isn't a test on independent
  data. It's also built from redshift-space positions, so its structures can be
  shifted a little along the line of sight from DeepVoid's real-space voids.
- How many galaxies count as void galaxies depends a lot on where a void's edge
  is drawn. In TNG300, 9.7% of galaxies are inside true voids in redshift
  space, and 2.5% are inside predicted ones. The true-void galaxies that the
  model leaves out are mostly right at the edge: 72% are within
  $1\thinspace h^{-1}\thinspace\mathrm{Mpc}$ of it and 92% are within
  $2\thinspace h^{-1}\thinspace\mathrm{Mpc}$.
- Narrow gaps in the mask, up to $4\thinspace h^{-1}\thinspace\mathrm{Mpc}$ wide, are filled
  with the class of the nearest observed voxel. Without that, nearly every
  large void touches a gap.
- This is one model and one galaxy sample.

Code: `sources/sdss.py`, `sources/vast.py`, `sources/borg.py`,
`survey_predict.py` and `survey_voids.py`. Notebooks: 37 for the galaxies, 38
for the prediction, 39 for everything else.

## 19. Other things we tried

Each of these is still in the code, off by default. Changes are in four-class
MCC. The $256^3$ runs are quick tests on a coarser grid, three seeds each.

| What | Result |
|---|---|
| Starting from the dark-matter model's weights | 0.009 to 0.015 lower than starting from scratch. A control run suggests most of that is its lower learning rate |
| Learning from the dark-matter model's class scores as well as the labels (distillation) | Same MCC. The void scores are better calibrated: the calibration error at $\lambda = 10$ falls from 0.044 to 0.033 |
| A vision transformer encoder (UNETR; Hatamizadeh et al. 2022) in place of the U-Net's | 0.073 lower at $\lambda = 3$, 0.027 lower at 10, one run |
| Pooling along the line of sight (strip pooling) | No change |
| Half the training volume | 0.001 to 0.008 lower in real space, 0.017 to 0.034 lower with the corner observer |
| Four views of the box (the corner view and three shifted ones) instead of two | 0.006 to 0.010 lower |
| A second output: the distance to the void boundary ($256^3$) | No gain in the classes or the void catalogs |
| A loss term that rewards unbroken walls (clDice, $256^3$) | No gain. At a high weight the model misses fewer walls but loses 0.04 to 0.06 |
| Labels smoothed at $2\thinspace h^{-1}\thinspace\mathrm{Mpc}$ ($256^3$) | The model still calls 29% of the smoother walls void at $\lambda = 10$, the same as a model trained on the usual labels |
| Outputs that say which void a voxel belongs to ($256^3$) | Works on the true voids, but adds almost nothing on top of the predicted void regions |

There are also options with their own sections in [training.md](training.md):
conditioning on the tracer spacing, a dense-to-sparse curriculum, deep
supervision and training on a coarser grid.

## 20. Where everything is

Code is in `src/deepvoid`, configs in `configs/research` and notebooks in
`notebooks/research`. Each research notebook is described in
[notebooks/research/README.md](../notebooks/research/README.md).

| Topic | Code | Configs | Notebooks |
|---|---|---|---|
| Simulations and downloads | `sources/`, `data.py`, `catalog.py`, `io.py`, `volume.py` | | 00, 23, 27, 28 |
| Tracers and grids (2, 3) | `observe/tracers.py`, `grid.py`, `resample.py` | | 07 |
| T-web and V-web labels (4, 17) | `labels/` | | 00, 20, 21, 33 |
| Network and losses (6, 9) | `models/`, `losses.py`, `thin.py` | `subhalo/`, `vit/` | 05 |
| Splits (7) | `split.py`, `subcubes.py`, `rotated_subcubes.py` | `papersplit/`, `datalimit/` | 36 |
| Inputs and training (8, 9) | `inputs.py`, `preprocess.py`, `pipeline.py`, `curriculum.py`, `callbacks.py`, `stopping.py`, `config.py`, `train.py` | `tng_dm_baseline.yaml`, `subhalo/`, `pretrain/`, `distill/`, `light/` | 01, 02, 04, 05 |
| Prediction and scores (10, 11) | `predict.py`, `evaluate.py`, `calibrate.py`, `runs.py` | | 06, 14 |
| Published model, other simulations (12) | `pretrained.py` | | 03, 11, 12, 16 |
| Redshift space (13) | `observe/rsd.py`, `geometry.py`, `models/film.py` | `rsd/` | 13, 25, 26 |
| Mock survey (14) | `observe/survey.py` | | 24, 34 |
| SDSS mask (15) | `observe/sky_mask.py`, `survey_inputs.py`, `survey_sampler.py`, `survey_run.py` | `survey/` | 26, 29, 30, 31 |
| Real DR7 galaxies (18) | `sources/sdss.py`, `sources/vast.py`, `sources/borg.py`, `survey_predict.py`, `survey_voids.py` | | 37, 38, 39 |
| Galaxies (16) | `observe/photometry.py` | `rsd/`, `coarse/` | 25, 26, 32, 33 |
| Void catalogs (17) | `voids.py`, `instances.py` | | 17, 18, 22, 34 |
| Figures and looking inside a model | `figures.py`, `report.py`, `interpret.py`, `pointcloud.py` | | 08, 09, 10, 35 |
| Using it on your own simulation | `project.py` | `template.yaml` (in `configs/`) | `01` to `03` in `notebooks/` |

The other documents: [conventions.md](conventions.md) has units, axes and file
formats, [training.md](training.md) has every setting,
[data_release.md](data_release.md) and [model_release.md](model_release.md)
describe the published files.

## 21. Glossary

| Term | Meaning |
|---|---|
| $h$ | the Hubble constant divided by 100 $\mathrm{km\thinspace s^{-1}\thinspace Mpc^{-1}}$; its value depends on the assumed cosmology (0.6774 in IllustrisTNG) |
| $h^{-1}\thinspace\mathrm{Mpc}$ | distance unit that leaves $h$ unspecified; 1 Mpc ≈ 3.26 million light years, so $1\thinspace h^{-1}\thinspace\mathrm{Mpc} \approx 1.48\thinspace\mathrm{Mpc}$ for $h = 0.6774$ |
| TNG300 cosmology | Planck 2015: $\Omega_m = 0.3089$, $\Omega_\Lambda = 0.6911$, $\Omega_b = 0.0486$, $\sigma_8 = 0.8159$, $n_s = 0.9667$, $h = 0.6774$ |
| Comoving coordinates | coordinates that expand with the universe |
| N-body simulation | a simulation following many particles under gravity |
| Dark matter (DM) | matter that interacts only by gravity; most of the mass |
| Subhalo | a bound clump in a simulation; stands in for a galaxy |
| Tracer | any point sample of the matter field (particles, subhalos, galaxies) |
| $\lambda$ (spacing) | mean distance between tracers, $n^{-1/3}$ |
| $\delta$ | overdensity, $\rho/\bar\rho - 1$ |
| CIC | cloud-in-cell, a way of spreading points onto a grid |
| Tidal tensor | Hessian of the gravitational potential; its eigenvalues give the T-web class |
| $\lambda_\mathrm{th}$ | eigenvalue threshold for the T-web (0.65) |
| $\sigma_\mathrm{eff}$ | effective smoothing scale of the labels ($1\thinspace h^{-1}\thinspace\mathrm{Mpc}$) |
| Voxel | a 3D grid cell |
| Semantic segmentation | assigning a class to every voxel |
| Class score | the softmax output for a class; not a probability unless shown calibrated |
| Receptive field | the region of input that can affect one output voxel |
| Slab split | splitting the box into separate slabs for training, validation and test |
| EMA | exponential moving average of the weights |
| MCC | Matthews correlation coefficient |
| ECE | expected calibration error |
| Wedge split | splitting the box by azimuth around the observer |
| V-web | classes from the velocity shear instead of the tidal tensor |
| $R_\mathrm{eff}$ | effective radius: the radius of a sphere with the void's volume |
| $\Delta$ | how much narrower than the smaller void an opening must be to keep two voids apart |
| Completeness (of a survey) | the fraction of target galaxies in a patch of sky with a good redshift |
| Redshift space | positions inferred from redshift, distorted by galaxy velocities |

### References

- Alcock & Paczynski 1979, Nature 281, 358
- Aragon-Calvo & Szalay 2013, MNRAS 428, 3409, [arXiv:1203.0248](https://arxiv.org/abs/1203.0248)
- Aragon-Calvo 2019, MNRAS 484, 5771, [arXiv:1804.00816](https://arxiv.org/abs/1804.00816)
- Baker et al. 2018, Phys. Rev. D 98, 023511, [arXiv:1803.07533](https://arxiv.org/abs/1803.07533)
- Blanton et al. 2005, AJ 129, 2562 (NYU-VAGC), [arXiv:astro-ph/0410166](https://arxiv.org/abs/astro-ph/0410166)
- Bond, Kofman & Pogosyan 1996, Nature 380, 603, [arXiv:astro-ph/9512141](https://arxiv.org/abs/astro-ph/9512141)
- Bos et al. 2012, MNRAS 426, 440, [arXiv:1205.4238](https://arxiv.org/abs/1205.4238)
- Bromley & Geller 2025, JCAP 01, 011, [arXiv:2407.03882](https://arxiv.org/abs/2407.03882)
- Cai & Neyrinck 2025, Cosmology with Cosmic Voids, [arXiv:2503.22532](https://arxiv.org/abs/2503.22532)
- Cai et al. 2017, MNRAS 466, 3364, [arXiv:1609.00301](https://arxiv.org/abs/1609.00301)
- Cai, Padilla & Li 2015, MNRAS 451, 1036, [arXiv:1410.1510](https://arxiv.org/abs/1410.1510)
- Cautun et al. 2014, MNRAS 441, 2923, [arXiv:1401.7866](https://arxiv.org/abs/1401.7866)
- Chevallier & Polarski 2001, Int. J. Mod. Phys. D 10, 213, [arXiv:gr-qc/0009008](https://arxiv.org/abs/gr-qc/0009008)
- Çiçek et al. 2016, MICCAI, LNCS 9901, 424 (3D U-Net), [arXiv:1606.06650](https://arxiv.org/abs/1606.06650)
- Clampitt & Jain 2015, MNRAS 454, 3357, [arXiv:1404.1834](https://arxiv.org/abs/1404.1834)
- Colberg et al. 2008, MNRAS 387, 933, [arXiv:0803.0918](https://arxiv.org/abs/0803.0918)
- Contarini et al. 2022, A&A 667, A162, [arXiv:2205.11525](https://arxiv.org/abs/2205.11525)
- Contarini, Verza & Pisani 2026, The era of precision cosmology with voids, [arXiv:2601.14362](https://arxiv.org/abs/2601.14362)
- Dawson et al. 2013, AJ 145, 10 (BOSS), [arXiv:1208.0022](https://arxiv.org/abs/1208.0022)
- de Jong et al. 2016, Proc. SPIE 9908, 473 (4MOST)
- DESI Collaboration 2016, The DESI Experiment Part I: Science, Targeting, and Survey Design, [arXiv:1611.00036](https://arxiv.org/abs/1611.00036)
- Doré et al. 2018, Science Impacts of the SPHEREx All-Sky Optical to Near-Infrared Spectral Survey II, [arXiv:1805.05489](https://arxiv.org/abs/1805.05489)
- Douglass et al. 2022, Journal of Open Source Software 7(77), 4033 (VAST)
- Douglass, Veyrat & BenZvi 2023, ApJS 265, 7 (SDSS DR7 void catalogs), [arXiv:2202.01226](https://arxiv.org/abs/2202.01226)
- Eisenstein et al. 2011, AJ 142, 72 (SDSS-III)
- El-Ad & Piran 1997, ApJ 491, 421 (VoidFinder)
- Euclid Collaboration: Mellier et al. 2025, A&A 697, A1 (Euclid. I. Overview of the Euclid mission), [arXiv:2405.13491](https://arxiv.org/abs/2405.13491)
- Falck & Neyrinck 2015, MNRAS 450, 3239, [arXiv:1410.4751](https://arxiv.org/abs/1410.4751)
- Falck, Neyrinck & Szalay 2012, ApJ 754, 126, [arXiv:1201.2353](https://arxiv.org/abs/1201.2353)
- Forero-Romero et al. 2009, MNRAS 396, 1815 (eigenvalue threshold), [arXiv:0809.4135](https://arxiv.org/abs/0809.4135)
- Goldberg & Vogeley 2004, ApJ 605, 1, [arXiv:astro-ph/0307191](https://arxiv.org/abs/astro-ph/0307191)
- Gorodkin 2004, Comput. Biol. Chem. 28, 367 (multiclass MCC)
- Granett, Neyrinck & Szapudi 2008, ApJ 683, L99, [arXiv:0805.3695](https://arxiv.org/abs/0805.3695)
- Hahn, Porciani, Carollo & Dekel 2007, MNRAS 375, 489 (tidal-tensor classification), [arXiv:astro-ph/0610280](https://arxiv.org/abs/astro-ph/0610280)
- Hamaus et al. 2020, JCAP 12, 023, [arXiv:2007.07895](https://arxiv.org/abs/2007.07895)
- Hamaus, Sutter & Wandelt 2014, Phys. Rev. Lett. 112, 251302, [arXiv:1403.5499](https://arxiv.org/abs/1403.5499)
- Hatamizadeh et al. 2022, WACV (UNETR), [arXiv:2103.10504](https://arxiv.org/abs/2103.10504)
- Hoffman et al. 2012, MNRAS 425, 2049 (V-web), [arXiv:1201.3367](https://arxiv.org/abs/1201.3367)
- Hoyle & Vogeley 2002, ApJ 566, 641 (VoidFinder)
- Icke 1984, MNRAS 206, 1P
- Ivezić et al. 2019, ApJ 873, 111 (LSST), [arXiv:0805.2366](https://arxiv.org/abs/0805.2366)
- Jackson 1972, MNRAS 156, 1P, [arXiv:0810.3908](https://arxiv.org/abs/0810.3908)
- Jasche, Leclercq & Wandelt 2015, JCAP 01, 036 (reconstructed SDSS density), [arXiv:1409.6308](https://arxiv.org/abs/1409.6308)
- Kaiser 1987, MNRAS 227, 1
- Kovács 2018, MNRAS 475, 1777, [arXiv:1701.08583](https://arxiv.org/abs/1701.08583)
- Kreckel et al. 2011, AJ 141, 4, [arXiv:1008.4616](https://arxiv.org/abs/1008.4616)
- Kreisch et al. 2019, MNRAS 488, 4413, [arXiv:1808.07464](https://arxiv.org/abs/1808.07464)
- Kumagai 2025, PhD dissertation, Drexel University
- Kumagai et al. 2026, ApJ 998, 85, DeepVoid: A Deep Learning Void Detector, [doi:10.3847/1538-4357/ae2c80](https://doi.org/10.3847/1538-4357/ae2c80), [arXiv:2504.21134](https://arxiv.org/abs/2504.21134)
- Laureijs et al. 2011, Euclid Definition Study Report, [arXiv:1110.3193](https://arxiv.org/abs/1110.3193)
- Lavaux & Wandelt 2012, ApJ 754, 109, [arXiv:1110.0345](https://arxiv.org/abs/1110.0345)
- Linder 2003, Phys. Rev. Lett. 90, 091301, [arXiv:astro-ph/0208512](https://arxiv.org/abs/astro-ph/0208512)
- Loshchilov & Hutter 2019, ICLR (AdamW), [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- LSST Science Collaboration 2009, LSST Science Book, Version 2.0, [arXiv:0912.0201](https://arxiv.org/abs/0912.0201)
- Marinacci et al. 2018, MNRAS 480, 5113 (IllustrisTNG)
- Massara et al. 2015, JCAP 11, 018, [arXiv:1506.03088](https://arxiv.org/abs/1506.03088)
- Melchior et al. 2014, MNRAS 440, 2922, [arXiv:1309.2045](https://arxiv.org/abs/1309.2045)
- Nadathur & Crittenden 2016, ApJ 830, L19, [arXiv:1608.08638](https://arxiv.org/abs/1608.08638)
- Nadathur et al. 2019, Phys. Rev. D 100, 023504, [arXiv:1904.01030](https://arxiv.org/abs/1904.01030)
- Nadathur, Hotchkiss & Crittenden 2017, MNRAS 467, 4067, [arXiv:1610.08382](https://arxiv.org/abs/1610.08382)
- Naiman et al. 2018, MNRAS 477, 1206 (IllustrisTNG)
- Nelson et al. 2018, MNRAS 475, 624 (IllustrisTNG), [arXiv:1707.03395](https://arxiv.org/abs/1707.03395)
- Nelson et al. 2019, ComAC 6, 2 (IllustrisTNG data release), [arXiv:1812.05609](https://arxiv.org/abs/1812.05609)
- Neyrinck 2008, MNRAS 386, 2101, [arXiv:0712.3049](https://arxiv.org/abs/0712.3049)
- Palmer & Voglis 1983, MNRAS 205, 543
- Pan et al. 2012, MNRAS 421, 926, [arXiv:1103.4156](https://arxiv.org/abs/1103.4156)
- Perez et al. 2018, AAAI (FiLM), [arXiv:1709.07871](https://arxiv.org/abs/1709.07871)
- Pillepich et al. 2018, MNRAS 475, 648 (IllustrisTNG), [arXiv:1707.03406](https://arxiv.org/abs/1707.03406)
- Pisani et al. 2015, Phys. Rev. D 92, 083531, [arXiv:1503.07690](https://arxiv.org/abs/1503.07690)
- Planck Collaboration 2016, A&A 594, A13 (Planck 2015 results. XIII. Cosmological parameters), [arXiv:1502.01589](https://arxiv.org/abs/1502.01589)
- Raichoor et al. 2023, AJ 165, 126 (DESI emission-line galaxies), [arXiv:2208.08513](https://arxiv.org/abs/2208.08513)
- Ronneberger, Fischer & Brox 2015, MICCAI (U-Net), [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- Ryden 1995, ApJ 452, 25, [arXiv:astro-ph/9506028](https://arxiv.org/abs/astro-ph/9506028)
- Sachs & Wolfe 1967, ApJ 147, 73
- Sheth & van de Weygaert 2004, MNRAS 350, 517, [arXiv:astro-ph/0311260](https://arxiv.org/abs/astro-ph/0311260)
- Spergel et al. 2015, WFIRST-AFTA 2015 Report (Roman), [arXiv:1503.03757](https://arxiv.org/abs/1503.03757)
- Springel et al. 2018, MNRAS 475, 676 (IllustrisTNG), [arXiv:1707.03397](https://arxiv.org/abs/1707.03397)
- Sutter et al. 2015, Astron. Comput. 9, 1, [arXiv:1406.1191](https://arxiv.org/abs/1406.1191)
- Tamura et al. 2018, Proc. SPIE 10702, 107021C (PFS)
- Verza et al. 2019, JCAP 12, 040, [arXiv:1906.00409](https://arxiv.org/abs/1906.00409)
- Veyrat, Douglass & BenZvi 2023, ApJ 958, 59, [arXiv:2302.05469](https://arxiv.org/abs/2302.05469)
- Wang et al. 2022, ApJ 928, 1 (Roman High Latitude Spectroscopic Survey), [arXiv:2110.01829](https://arxiv.org/abs/2110.01829)
- van de Weygaert & Platen 2011, Int. J. Mod. Phys. Conf. Ser. 1, 41, [arXiv:0912.2997](https://arxiv.org/abs/0912.2997)
- York et al. 2000, AJ 120, 1579 (SDSS), [arXiv:astro-ph/0006396](https://arxiv.org/abs/astro-ph/0006396)
- Zaidouni et al. 2024, ApJ 978, 3 (void finders and galaxy classification), [arXiv:2403.20008](https://arxiv.org/abs/2403.20008)
- Zel'dovich 1970, A&A 5, 84
- Zhou et al. 2023, AJ 165, 58 (DESI luminous red galaxies), [arXiv:2208.08515](https://arxiv.org/abs/2208.08515)
