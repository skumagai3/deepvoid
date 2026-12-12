# Research notebooks

The notebooks behind the results. They read TNG300-3 and Bolshoi grids from
the author's Google Drive (the names in `src/deepvoid/catalog.yaml`) and write
runs there, so they will not run elsewhere as they are. The same grids are on Zenodo:
`deepvoid.data.fetch()` downloads them and writes a catalog, and setting a
config's `catalog` to that file runs it on the downloaded copies. Configs are
in `configs/research/`.

| Notebook | Purpose |
|---|---|
| `00_data_check.ipynb` | Load the IllustrisTNG (TNG) and Bolshoi simulations, check alignment and class fractions, recompute the masks |
| `01_smoke_test.ipynb` | Tiny train, resume and score run to check the training code |
| `02_tng_baseline.ipynb` | Dark-matter baseline on TNG300-3 |
| `03_bolshoi_transfer.ipynb` | The TNG baseline applied to Bolshoi without retraining |
| `04_subhalo_smoke_test.ipynb` | Tiny run checking FiLM (feature-wise linear modulation, the spacing conditioning), curriculum and `init_from` before the subhalo runs |
| `05_subhalo_train.ipynb` | Trains one config from `configs/research/subhalo/` (or `rsd/`, `papersplit/`) per session |
| `06_subhalo_compare.ipynb` | Re-scores finished runs; four-class and void scores by run and spacing, void precision–recall curves, and the FiLM spacing sweep |
| `07_coarse_grid.ipynb` | $256^3$ inputs and mask for coarse-grid runs, and the score ceiling of a $256^3$ grid |
| `08_interpretability.ipynb` | Activation maps, centered kernel alignment (CKA) across spacings, a probe for $\lambda$, effective receptive field, error and score-entropy maps, accuracy vs distance to the nearest tracer, reliability of the class scores; receptive field along and across the line of sight for the real- and redshift-space models |
| `09_figures.ipynb` | Figures from data, finished runs and trained models, including the README summary figure |
| `10_pointclouds.ipynb` | 3D views for Potree: the subhalo samples colored by T-web (tidal-tensor) class, and a $\lambda = 10$ slab with void/wall errors, void surfaces and dark matter |
| `11_package_model.ipynb` | Packages the run behind the README results as a model release, checking it predicts exactly as the run does |
| `12_cross_simulation.ipynb` | The packaged TNG subhalo model on Bolshoi halos, scored against Bolshoi's own T-web labels |
| `13_redshift_space.ipynb` | Redshift-space subhalo grids (z as line of sight) from the TNG300-1 catalog, checks against the older grids, and the real-space model scored on redshift-space inputs |
| `14_information_limit.ipynb` | How much of the depth-5 models' error is in voxels far from any tracer: class shares by distance, the model against a distance-only classifier, MCC if far voxels were right, and training vs test slab scores (real and redshift space) |
| `16_smdpl_scoring.ipynb` | The real- and redshift-space models on SMDPL (whole box; redshift space along x, y and z), scored on SMDPL's 0.78 h⁻¹ Mpc grid, with the TNG test slab scored on a 0.80 h⁻¹ Mpc grid as the reference; measures where SMDPL's grid points sit |
| `17_void_catalogs.ipynb` | Void catalogs from void voxels on the whole TNG or Bolshoi box: thresholded cores, distance basins with a persistence cut, the same on a score-averaged distance, and maximal empty spheres, each run on the truth and on the predictions with the same settings; persistence diagrams, size functions, matching |
| `18_void_definitions.ipynb` | T-web basins, DeepVoid, VIDE (pyVIDE) and VAST VoidFinder on the same box (TNG, SMDPL or Bolshoi) at λ = 3, 5, 10: size functions, slices, true T-web composition of each catalog's voids, stability across spacing, radial profiles around void centers, merge trees |
| `20_vweb.ipynb` | V-web (velocity-shear) labels on TNG300-3-Dark: dark-matter particles from the TNG API, smoothed velocity field, V-web against f × T-web eigenvalues, slices at several thresholds, class fractions and void percolation against the threshold, confusion matrix against the T-web labels |
| `21_grid_noise.ipynb` | Grid noise in the T-web basin merge tree: labels, basins and merge trees with the grid points moved by half a cell (TNG 512³ and 256³, SMDPL 512³); change in each merge's join height (Δ and peak/pass ratio) and in the void counts |
| `22_void_boundaries.ipynb` | Where distance-basin voids meet each other: share of void surfaces that are cuts between voids, how far those cuts sit from structure (open-void cuts vs real walls), per Δ, for the truth and DeepVoid at λ = 3 and 10 |
| `23_data_release.ipynb` | Files for version 1.1 of the Zenodo data release: the Bolshoi grids at their true 624³ (padding checked and removed), the recomputed T-web classes, and the manifest with the unchanged TNG checksums |
| `24_survey.ipynb` | A volume-limited mock survey cut from SMDPL (observer at a box corner, one octant, z < 0.114, SDSS M_r < −20 density, λ = 5.46, no holes), in real space or with radial redshift-space distortions (`RSD`): figures of the mock (fingers of God in redshift space), and the real-space model scored inside the survey by distance from its edge, against the same tracers over the whole box; in redshift space also the redshift-space model within 20° of the z axis |
| `25_radial_inputs.ipynb` | Builds the TNG training inputs with a radial line of sight (observer at the box corner, `observe.radial_view`; plus the box shifted half a side in y and z as a second view) at λ = 3, 5, 7, 10, and checks them: mass kept, real-space match with the training grids (and the label shift), radial shifts, real against redshift space with fingers of God, the line-of-sight channels. Section 6: galaxy samples for the selection comparison (with `SubhaloFlag`: ranked by mass; ranked by ⁰·¹r luminosity from TNG's dust photometry, weighted by mass, by count or by luminosity, and the luminosity × color numerator of the color channel), saved as tracer catalogs of the two views, with the luminosity function and h check, colors, T-web class shares, and subhalo mass against luminosity for the same galaxies (centrals and satellites apart if a group file is present). CPU |
| `26_radial_checks.ipynb` | Whether the radial line-of-sight model uses its line-of-sight channels: real-space, redshift-space and radial models on TNG radial inputs, scored on the validation slab or, for runs on the wedge split, the validation wedge, plus the radial model with its directions turned by 60–90° and with its distance channel at its training mean |
| `26_radial_checks_batch.ipynb` | Runs notebook 26 for a list of radial runs in one runtime (one Run all) |
| `27_data.ipynb` | All simulation data in one place, skipping what is on Drive: TNG grids (Zenodo fallback), the TNG300-1 subhalo catalog, TNG300-3-Dark particles and TNG300-1 galaxy properties (`SubhaloFlag`, stellar masses, photometry without and with dust) from the TNG API, SMDPL density and halos from CosmoSim with T-web labels, Bolshoi grids and BDM halos with the 624³ density, labels and the halo check read by notebook 18 (needs `TNG_API_KEY` / `COSMOSIM_TOKEN` Colab secrets only for downloads) |
| `28_data_diagnostics.ipynb` | Data diagnostics kept for reruns: the Bolshoi padding and halo-alignment checks of 2026-11-25 and the diagnostics used while the alignment failed (scale, flips, axis order, translation, CosmoSim's own density, Bolshoi-Planck), each switched on by hand |
| `29_survey_masks.ipynb` | SDSS DR7 survey masks compared: the VAST mask (1° RA/Dec grid) and the NYU-VAGC dr72 large-scale-structure polygons (window, bright star mask, combined); footprint areas and 1° coverage maps, hole radii and their size in h⁻¹ Mpc against the training voxel, two patches at fine resolution |
| `30_survey_training_masks.ipynb` | Masks for training with survey geometry: the SDSS DR7 completeness map at 1 arcmin (NYU-VAGC dr72 window, checked against the polygons), bright-star holes, sector sizes and completeness, and synthetic masks drawn from those statistics (training and validation sets) |
| `31_survey_training_inputs.ipynb` | Figures of what a survey training crop sees, from the training sampler's own draws: masks over the observer's octant, one crop step by step (empty and random fill), completeness weights, smoothing at survey edges, the survey depth r_max, and the angular sizes of star holes, gaps, map cells and voxels |
| `32_coarse_calibration.ipynb` | Whether 256³ runs can screen options: the radial views gridded at 256³ from the tracer catalogs, the r̂-conditioned and no-line-of-sight models trained at depth 4 (same physical reach as depth 5 at 512³), scored on the validation wedge, and their gap compared with the 512³ gap; section 5 screens survey-mask training through the DR7 mask; section 6 compares tracer selections, weights and extra channels (mass vs luminosity selection; mass, count and luminosity weights; luminosity plus a counts or a color channel; with `SubhaloFlag`), the Dice + cross-entropy loss on the luminosity-weighted inputs, and (6d) how much of each model's wall and filament error lies in thin structure, which chooses the thickness for the thin-wall loss weighting |
| `33_labels_and_weights.ipynb` | Checks on the labels and loss for the galaxy models (256³, validation wedge): every input channel of the `lum-light` models as the model sees it; wall and filament thickness in the T-web labels and the thickness at which the `lum-light` models call walls void (chooses `training.loss.thin_wall`); class shares and nested voids across T-web thresholds; what `class_weights: auto` does (scores re-weighted after training, and `lum-light` trained without class weights); how much the color channel and four other ways of presenting color tell about the class beyond luminosity (conditional mutual information with a noise floor). Sections 1–3 and 5 on CPU, section 4 on a GPU |

Planned:

| Notebook | Purpose |
|---|---|
| `25_calibration.ipynb` | Reliability of the class scores and temperature scaling |
