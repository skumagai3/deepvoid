# Training

```python
from deepvoid.train import run, run_seeds, evaluate_run, spacing_sweep

out = run("configs/research/tng_dm_baseline.yaml")                       # one run
summary = run_seeds("configs/research/tng_dm_baseline.yaml", [1, 2, 3])  # mean and std over seeds
evaluate_run(out)                                               # re-score a finished run
spacing_sweep(out, "tng300-3/subhalos/L10", [3, 5, 7, 10])     # FiLM check, see below
```

From a shell: `python -m deepvoid.train configs/research/tng_dm_baseline.yaml [--seeds 1 2 3]`.

## Settings

A config only needs `name`, `data.inputs` and `data.labels`; everything else
has a default (`src/deepvoid/config.py`). Misspelled settings raise an error
instead of being ignored. The full config used, defaults included, is saved
as `config.yaml` in the run folder.

| Setting | Default | What it does |
|---|---|---|
| `name` | required | Run folder name, under `output` |
| `output` | `runs` | Parent folder for runs (use a Drive path on Colab) |
| `seed` | 12 | Seed for weights and for the crops drawn each step |
| `data.inputs` | required | Input datasets from the catalog; several share one label set |
| `data.labels` | required | Mask dataset from the catalog |
| `data.split` | 0.7/0.15/0.15, buffer 16, axis 0 | Train, validation and test slabs |
| `data.smoothing` | null | Add a Gaussian-smoothed copy of each input as a second channel: `{sigma_spacing: 0.5}` (sigma as a fraction of the tracer spacing) or `{sigma_mpc: 5}`; `keep_raw: false` drops the raw channel |
| `data.survey` | null | training through survey masks, each crop gridded from tracers; see "Survey masks" below |
| `data.line_of_sight` | null | `{observer: [x, y, z]}` for inputs seen in redshift space from one observer (`rsd: radial`): adds four line-of-sight channels; `channels: false` keeps the same inputs without them; `distance: false` keeps the three unit-vector channels only; see "Radial line of sight" below |
| `model.depth`, `model.base_filters` | 4, 16 | U-Net size |
| `model.batch_norm`, `model.bn_momentum` | true, 0.99 | Batch normalization |
| `model.dropout` | 0 | Dropout at the bottom of the U-Net |
| `model.conditioning` | null | Condition on tracer spacing (FiLM, feature-wise linear modulation), e.g. `{units: 32, noise: 0.1}`; see below |
| `model.deep_supervision` | false | Extra training outputs at each coarser level; see below |
| `model.strip_pool` | null | Strip pooling after the bottleneck, e.g. `{axes: [z], length: 5}`; see below |
| `model.los_conditioning` | null | Line-of-sight conditioning of chosen blocks, e.g. `{blocks: [enc0, bottom], units: 32}` or `{blocks: all}`; see "Radial line of sight" below |
| `model.residual` | false | A shortcut around the two convolutions of every block; see below |
| `model.attention_gates` | null | Attention gates on chosen skip connections, e.g. `{levels: [1, 2]}`; see below |
| `model.bottleneck_attention` | null | Transformer blocks after the bottleneck, e.g. `{blocks: 1, heads: 4, mlp_ratio: 4}`; see below |
| `model.external_attention` | null | External attention after the bottleneck, e.g. `{memory: 64}`; see below |
| `training.crop` | 96 | Training crop side in cells |
| `training.batch_size` | 8 | Crops per step |
| `training.steps_per_epoch` | 200 | Steps between validation passes |
| `training.val_crop` | 64 | Validation crop side; must fit inside the validation slab (70 cells for a $512^3$ box with the default split) |
| `training.val_batches` | 32 | Fixed validation crops per input, in batches |
| `training.epochs` | 80 | Length of the learning-rate schedule and upper limit on training |
| `training.rotate` | true | Random cube symmetry per batch (48 rotations and reflections); `z` keeps the z axis fixed (16 symmetries), required for redshift-space inputs; see "Redshift-space inputs" below |
| `training.init_from` | null | Start from a trained model: a `.keras` file or a run folder (its `best.keras`), relative to `output` |
| `training.distill` | null | Also learn a teacher run's class scores: `{teacher: <run>, alpha: 0.5, temperature: 2.0}` |
| `training.curriculum` | null | Sampling weights over inputs that change with the epoch; see below |
| `training.optimizer` | AdamW, lr 1e-3, weight decay 1e-4, clipnorm 1.0 | `name` is `adamw` or `adam`; `clipnorm` clips the gradient norm |
| `training.schedule` | cosine, 3 warmup epochs, min 1% of lr | `cosine` (linear warmup, then cosine decay), `constant`, or, for `data.subcubes` runs only, `plateau` (multiply the rate by `factor` when the validation loss has not improved for `patience` epochs, as in the first paper) |
| `training.ema` | 0.999 | Decay of the weight average; `null` turns it off |
| `training.loss.name` | `scce` | `scce` or `dice_scce` (cross-entropy plus Dice) |
| `training.loss.class_weights` | null | `null`, `auto`, or a list of 4 weights |
| `training.loss.dice_weight` | 1.0 | Weight of the Dice term in `dice_scce` |
| `training.loss.void_weight` | 0 | Weight of an added void-vs-rest term; see below |
| `training.loss.thin_wall` | null | Weight thin walls and filaments more: `{thickness_mpc: T, weight: 3.0, classes: [wall, filament]}`; see below |
| `training.loss.distance` | null | A second output predicting the signed distance to the void boundary: `{weight: α, scale_mpc: 2.4, delta: 1.0}`; see below |
| `training.loss.eigenvalues` | null | A second output predicting the three tidal eigenvalues of the matter: `{weight: α, delta: 1.0}`; see below |
| `training.loss.instances` | null | Outputs that say which void each void voxel belongs to: `{head: flow, weight: w, min_radius_mpc: 3.0, smooth_cells: 1.0}` or `{head: offset, weight: w, center_weight: c, ...}`; see "Instance outputs" below |
| `training.early_stopping` | `val_void_mcc`, patience 15, min_delta 0.002 | Score to track (`val_void_mcc`: void against everything else; `val_mcc`: all four classes), and epochs to wait without a gain of at least `min_delta` |
| `training.mixed_precision` | true | float16 compute, float32 weights |
| `training.xla` | true | Compile the training step with XLA (TensorFlow's Accelerated Linear Algebra compiler) |
| `training.resume` | true | Continue an interrupted run in the same folder |
| `evaluate.crop`, `evaluate.margin` | 128, 32 | Crop size and discarded edge for full-box prediction. The margin should cover the model's effective receptive field: with 16 cells, tile seams showed in the $\lambda = 10$ predictions (notebook 08). Re-score an older run with `evaluate_run(out, margin=32)` |
| `evaluate.tta` | `none` | Test-time augmentation: `none`, `flips` (8x) or `full` (48x) |
| `evaluate.inputs` | null | Inputs to score on the test slab; null means the training inputs |
| `evaluate.labels` | null | Mask on a finer grid to score against; predictions are upsampled to it (see below) |
| `evaluate.void_threshold` | null | Optional: also score the test slab with a void-score threshold (`tune`: chosen on the validation slab; or a number). The predicted classes are always the highest-scoring ones |
| `evaluate.void_objective` | `mcc` | What the tuned threshold maximizes on the validation slab: `mcc`, `f1` or `iou` (void against everything else) |

## What happens in a run

1. The labels are split into slabs, and input normalization is fit on the
   training slab.
2. With `class_weights: auto`, weights proportional to $f^{-1/2}$ are computed
   from the training slab's class fractions f and scaled so the average
   voxel weight is 1.
3. Each step draws `batch_size` crops from the training slab on the GPU and
   applies one random cube symmetry to the batch. The crops for a given seed,
   epoch and step are always the same.
4. After each step the exponential moving average (EMA) of the weights is updated.
5. After each epoch the averaged weights score the fixed validation crops
   (loss, accuracy, Matthews correlation coefficient (MCC), void F1, halo F1). These are $64^3$ by default,
   smaller than the training crops, because the validation slab is thinner
   than the training slab. The best epoch by the monitored
   score is saved as `best.keras` (any gain counts). Training stops after
   `patience` epochs in which the score has not beaten its last reference
   value by at least `min_delta`, so a score creeping up by tiny amounts
   does not keep a run going.
6. At the end, `best.keras` predicts the full box and is scored on the test
   slab, written to `test_scores.json`, with a figure (`test_figure.png`): a slice through the middle of the test slab (input, truth, prediction, wrong voxels) and the confusion matrix for each input.

The learning rate follows its schedule whether or not training stops early,
so `training.epochs` should be close to how long a run actually needs: if
early stopping ends a run well before `epochs`, the learning rate never got
low. The first subhalo run (spacing 10, from scratch) peaked at epoch 11
and stopped at 26 with the learning rate still at 94% of its maximum,
because `epochs` was 150. The dark-matter baseline ran 106 epochs of 150.
The default is now 80, and the mixed subhalo runs use 60.
The schedule is set when a run starts, so changing `training.epochs` when
resuming changes when training ends but not the schedule.

## Several inputs, spacing and curriculum

`data.inputs` can list several fields that share one label set, such as
subhalo fields at tracer spacings 3, 5, 7 and $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$
(`configs/research/subhalo/`). Each crop in a training batch comes from its own
randomly chosen input, with equal probability unless a curriculum says
otherwise. Mixing within the batch matters with batch normalization:
when every batch came from a single input, training looked fine but the
running averages used at inference matched none of the inputs, and
validation fell apart (the first `C_mixed` run). Each input gets
its own normalization, fit on the training slab. Validation crops are drawn
from every input, and with more than one input the log also has
`val_mcc_<label>` for each (`val_mcc_L3`, ...). `val_mcc` itself is pooled
over all inputs. `test_scores.json` has one entry per input scored.

Starting from a trained model: `training.init_from` copies weights from
a saved model, layer by layer, matching names and shapes; the run log says
how many layers were copied. Every layer stays trainable. Use a lower
learning rate than from scratch (`configs/research/subhalo/B_finetune_L10.yaml` uses
2e-4 with one warmup epoch). Started from the dark-matter model, the
four-spacing subhalo model scored about 0.01 MCC below the same model
trained from scratch at 1e-3; a from-scratch run at 2e-4 scored the same as
the pretrained one, so the lower rate, not the start, cost the 0.01.

Distillation (Hinton, Vinyals & Dean 2015): `training.distill` names a
trained teacher run (a run folder, or a name under `output`) whose labels
are the same mask. The teacher predicts its own input's whole box once; the
class scores are cached in its folder as `teacher_scores_<label>.npy` and
cut from the same place as each training crop, turned the same way. The
loss per voxel is

$$w_y\thinspace[\thinspace\alpha\thinspace\mathrm{CE}(y, p) + (1-\alpha)\thinspace T^2\thinspace\mathrm{KL}(q_T \thinspace\Vert\thinspace p_T)\thinspace]$$

with $p$ the student's scores, $q$ the teacher's, $x_T = \mathrm{softmax}(\log x / T)$
(the scores softened by the temperature $T$) and $w_y$ the class weight of
the label. $\alpha = 1$ is the plain loss. The teacher can see more than the
student: `configs/research/distill/` uses the dark-matter model as the
teacher of the tracer model, which sees only the tracers. The crops drawn
are the same as without distillation, the validation scores still use the
labels only, and the accuracy in the log reads the label from the targets.
Not available with deep supervision, subcubes, or inputs turned onto z.

Spacing conditioning (FiLM, feature-wise linear modulation; Perez et al. 2018): With `model.conditioning`, the model also
takes the tracer spacing $\lambda = n^{-1/3}$, read from each input's
`spacing` in the catalog. $\log\lambda$ goes through a two-layer network
with `units` outputs, and after every normalization layer the features are
scaled and shifted by amounts computed from it (`models/film.py`). Those
layers start at zero, so the conditioned model starts out identical to the
plain one, and a plain model's weights can be loaded into it with
`init_from`. During training $\lambda$ is multiplied by $e^{\epsilon}$, with
$\epsilon$ drawn from a normal distribution of mean 0 and standard deviation
`noise`, so the model cannot rely on its exact value.

To check the model uses $\lambda$, `spacing_sweep(out, name, spacings)`
scores one input while telling the model each of the given spacings, and
writes `spacing_sweep_<label>.json`. If the scores barely change when the
spacing is wrong, the conditioning is doing nothing.

Curriculum: `training.curriculum` changes how often each input is drawn:

```yaml
curriculum: {start: [4, 3, 2, 1], end: [1, 1, 1, 1], epochs: 30}
```

The weights (one per input, in the order of `data.inputs`) move linearly
from `start` to `end` over `epochs` epochs and stay at `end` after that.
All weights must be positive, so every input is seen from the first epoch
on; only the mix changes. Training on one input at a time tends to forget
the earlier ones, which this avoids.

## Survey masks

`data.survey` (with `data.line_of_sight`) trains on what a survey would
observe. Each input needs a tracer catalog (catalog setting `tracers`,
notebook 25 section 1d), and the masks of notebook 30 must be in
`data.survey.mask_dir` under the catalog root. For each crop
(`survey_sampler.py`, NumPy reference in `survey_inputs.py`):

1. A mask is drawn (`mask_mix`: DR7 or one of the synthetic training
   masks; the configs in `configs/research/survey/` use DR7 only for now),
   turned by a uniformly random rotation, with a survey depth r_max
   uniform in `r_max`. The view is drawn again until at least
   `min_observed` of the crop is observed.
2. The tracers that can reach the crop padded by 4 sigma of the smoothing
   are kept with probability equal to the completeness of their direction
   (0 in a bright-star hole) and within r_max, and weighted by
   mass / (c (1 - f_star)), f_star the mask's share of covered sky in star
   holes. With `fill: random`, Poisson tracers at the mean density (masses
   drawn from the real ones) go wherever nothing is observed.
3. On the GPU: cloud-in-cell gridding without wrapping, the coverage of
   every grid point (inside the box, within r_max, completeness > 0 in the
   map), Gaussian smoothing (normalized by the smoothed coverage for empty
   fill; plain for random fill), normalization with ρ̄ the box mean of the
   unmasked grid, the coverage channel (`coverage_channel`), labels
   `labels.IGNORE` where not observed, then the line-of-sight channels and
   the symmetry.

`data.extra_channels: [wide]` adds the same tracers smoothed with twice the
sigma, corrected at the survey's edges the same way; the padding grows with the
wider kernel, so crops cost more at large λ. The other extra channels need a
second tracer catalog per input and are not available here yet. Before
training, one crop is compared with the NumPy reference and the most padded
crop is built once (`survey_run.check_sampler`); the run stops there if they
differ or it does not fit in memory.

Ignored voxels are left out of the loss (mean over the batch's scored
voxels), of the logged accuracy and of the validation scores. Validation
crops use the validation masks (`validation_mix`). After training, the test
wedge is scored through fixed views (`score_views`: DR7 rotations and
masks of the synthetic test set, each observing at least 20% of the
region), predicted tile by tile through the same GPU path, also by distance
to the nearest unobserved point (`survey_run.score_survey`). Each view's
predicted classes are saved in the run folder; with
`score_survey(..., reuse_predictions=True)` (off by default) a view whose file
is newer than `best.keras` and matches the view and settings is read from it
instead of being predicted again. Notebook 31 draws what a training crop sees.

## Void scores and the void threshold

Voids are the science product, so void-vs-rest scores come first:
`void_mcc` and `void_iou` (void against all other classes) are in every
score file, `val_void_mcc` is logged each epoch (and per input with
several inputs), and it is the default early-stopping score.

The network's outputs are class scores, not probabilities (see
`docs/conventions.md`). The predicted class is the one with the highest
score (argmax), as is standard for multi-class segmentation; all headline
scores and figures use it.

Every score file also records, for void against the rest, the void
precision, recall and MCC at every threshold on the void score, on the
validation and test slabs (`void_curve`). These describe the scores and do
not change any prediction; notebook 06 draws them as precision-recall
curves.

`class_curves.json`, next to it, has the precision-recall and ROC curves of
all four classes on both slabs. Research notebook 35 draws them for any
finished run (`CURVE_RUNS`). For a run trained through a survey mask the
curves are for the test region only, over the observed voxels of all its
scoring views; `survey_run.survey_curves(run_folder)` makes them for a run
that was scored before this file existed.

Optionally, `evaluate.void_threshold` also scores the test slab with a
void-score threshold: void wherever the void score is at least t,
otherwise the highest-scoring other class. With `tune`, t maximizes
`evaluate.void_objective` on the validation slab (never the test slab).
The results go under `tuned`. This trades void purity against completeness
and is meant for analysis (e.g. choosing an operating point for a void
catalog), not as the default decision rule.

`void_reliability` in the same file says whether the void score is
calibrated on the test slab: voxels binned by void score, with each bin's
mean score, the fraction labelled void, and the expected calibration error.
The test figure shows the argmax prediction, the test-slab void curve and
this reliability curve.

## Thin-wall weighting, clDice, void-vs-rest loss and deep supervision

Thin-wall weighting: With `training.loss.thin_wall: {thickness_mpc: T, weight: w}`,
wall and filament voxels (or the classes in `classes`) that belong to thin
structure get $w$ times their class weight in the loss. A voxel is thin if,
along at least one grid axis, the unbroken run of non-void voxels through it
is at most T long (`thin.thin_structure`, converted to whole cells of the
label grid, at least one; periodic box). A layer at most T thick along an
axis is tagged in full and a thicker one not at all; a layer tilted against
the grid counts as up to $\sqrt{3}$ times thicker along the axis closest to
its normal. The run counts every non-void class, so it measures how far apart
the voids on either side are. The tags are computed once on each whole label
grid and cut and turned with the labels, so crop edges do not matter; the
crop sampler hands Keras a per-voxel sample weight of $w$ at thin voxels and 1
elsewhere. Validation and test scores are unweighted. The run folder gets
`thin_wall.json` with the settings, the thickness in cells and the share of
each class's voxels tagged. T has no default; notebook 32 section 6d measures
how much of a model's wall-to-void error lies in thin structure at several
thicknesses. With survey masks the tags are still found on the full label grid,
before the mask, and unobserved voxels stay out of the loss whatever their
weight. Not available with distillation, deep supervision or the first paper's
subcubes.

Distance output: With `training.loss.distance: {weight: α, scale_mpc: L, delta: δ}`,
the U-Net gets a second output, `distance`: a linear 1×1×1 convolution on the same
last decoder features as the class logits. It is trained against the signed distance
to the void boundary (`voids.signed_distance`): in a void voxel, the distance to the
nearest non-void voxel; in any other voxel, minus the distance to the nearest void
voxel; both less half a cell, so the boundary sits at zero and the sign is the void
mask; in h⁻¹ Mpc, periodic, with no cap, so void centers stay the maxima. The output
predicts the distance divided by L, and the loss is α times a Huber loss on that
(quadratic for errors below δ, i.e. δ L in h⁻¹ Mpc, linear above), added to the class
loss (`losses.DistanceLoss`). The target is precomputed for each label grid as the
catalog entry `<data.labels>/signed-distance` (notebook 33 section 6), rolled with the
labels for shifted views, and refused if its sign is not the void mask; the crop
sampler cuts and turns it with the labels. Thin-wall weights act on the class loss
only. Validation, early stopping and `best.keras` stay on the class output;
`best_distance.keras` holds the distance output of the same epoch, and
`runs.Run.predict(output="distance")` predicts it in h⁻¹ Mpc. Each epoch the validation crops also log `val_distance_mae` (mean absolute error, h⁻¹ Mpc), `val_distance_mae_boundary` (within L of the true boundary) and `val_distance_sign` (share of voxels whose predicted sign matches the true void mask), and `val_distance_mae_<input>` per input; they are logged only, not used for model selection. Not available with
deep supervision, distillation, survey masks, subcubes, UNETR or inputs whose line
of sight is turned onto z.

Eigenvalue output: With `training.loss.eigenvalues: {weight: α, delta: δ}`, the
U-Net gets a second output, `eigenvalues`: a linear 1×1×1 convolution with three
channels on the same last decoder features as the class logits. It is trained to
predict the three eigenvalues of the tidal tensor of the matter, smallest first, which
are what the T-web labels count: a voxel's class is the number of eigenvalues above
λ_th = 0.65. Output and target are arcsinh of the eigenvalue, close to the eigenvalue
itself near the threshold and logarithmic above it, so halos do not dominate; the loss
is α times a Huber loss on that (`losses.EigenvalueLoss`), averaged over the three and
added to the class loss. The targets are the catalog entries
`<data.labels>/eigenvalue1` to `3` (notebook 33 section 12), rolled with the labels for
shifted views, and refused if counting them above the threshold does not give back the
labels. Validation, early stopping and `best.keras` stay on the class output;
`best_eigenvalues.keras` holds both outputs of the same epoch as one 7-channel output,
which `runs.Run.predict(output="eigenvalues")` predicts. Each epoch also logs
`val_eigenvalue_mae` (mean absolute error of arcsinh of the largest eigenvalue) and
`val_eigenvalue_mcc` (four-class MCC of the classes counted from the predicted
eigenvalues), not used for model selection. The same settings as for the distance
output are not supported, nor is combining it with the distance or instance outputs.

Instance outputs: With `training.loss.instances`, the U-Net gets outputs for
splitting the void class into separate voids (`instances.py`). The targets are made
when training starts from the void class of `data.labels`: the voids are its periodic
connected components (cores), and only cores with R_eff ≥ `min_radius_mpc` get a
target; the voxels of smaller cores stay void in the class labels.

With `head: flow` (the default; after Omnipose, Cutler et al. 2022, Nature Methods)
there is one more output, `flow`: at each core voxel, the unit vector along the
gradient of the distance to structure, smoothed by a periodic Gaussian of
`smooth_cells` cells (`instances.flow_targets`). Inside a core these vectors point
towards its medial axis, and on either side of a wall between two cores they point
away from each other. The loss adds `weight` times the L1 error of the flow, summed
over the three components and averaged over core voxels (`losses.OffsetLoss` with
scale 1; about 1.5 for a zero output, close to the class loss at the start).
`instances.group_flow` groups a predicted void: every void voxel moves along the
predicted flow by `step`/(t + 1) cells at step t, the cells where voxels end up are
joined into clusters by 26-connectivity, and a void is the voxels of one connected
component of predicted void that end in one cluster; pieces below `min_voxels` join
the neighbouring piece they touch most. The flow depends only on a voxel's
surroundings, however large its core.

With `head: offset` (after Panoptic-DeepLab, Cheng et al. 2020, CVPR) there are two
more outputs: `center`, a heatmap of Gaussians of width `sigma_mpc` at each core's
deepest voxel, trained with `center_weight` times its mean squared error, and
`offset`, the vector from each core voxel to its core's center divided by
`scale_mpc`, trained with `weight` times its L1 error over core voxels;
`instances.group_instances` groups a predicted void around heatmap peaks or around
where the shifted voxels pile up (Panoptic-PHNet, Li et al. 2022). Offsets to the
centers of the largest cores are longer than half a training crop, so the flow is
the default.

The targets are rolled with the labels for shifted views and cut and turned with
them by the crop sampler, the vector components permuted and sign-flipped with the
crop. Thin-wall weights act on the class loss only. `best.keras` stays on the class
output; `best_instances.keras` holds the new outputs of the same epoch, and
`runs.Run.predict(output="heads")` predicts them (offsets in h⁻¹ Mpc).
`instances.json` in the run folder records the cores. Each epoch the validation
crops also log `val_flow_error` (mean length of predicted minus true flow over core
voxels) and `val_flow_cosine`, or `val_offset_epe` (h⁻¹ Mpc) and `val_center_mse`.
With `freeze_backbone: true` only the new heads train, on a copy of
`training.init_from`, so the class output stays that model's; early stopping must
then watch `val_flow_error` or `val_offset_epe`. Not available with the distance
output, deep supervision, distillation, survey masks, subcubes, UNETR or inputs
whose line of sight is turned onto z.

clDice term: With `training.loss.cldice: {weight: a, iterations: k}`, the loss
gains $a\thinspace(1 - \mathrm{clDice})$ (Shit et al. 2021, CVPR; `losses.ClDiceSCCE`) on
the not-void mask: the predicted mask is $1 - s_v$, the true one 1 wherever the
label is wall, filament or halo. Soft skeletons of both are built from $k$ soft
erosions (min-pools along each axis) and openings (3×3×3 max-pools); topology
precision is the share of the predicted skeleton inside the true mask, topology
sensitivity the share of the true skeleton inside the predicted mask, and clDice
their harmonic mean, pooled over the batch. A skeleton counts a one-cell wall as
much as the mid-plane of a thick slab, so a wall missed where it separates two
voids costs far more than its share of voxels. Structure thicker than about
$2k$ cells keeps a core in its skeleton. The term is one number per batch added
to every voxel's cross-entropy, like the Dice term of `dice_scce`; with
thin-wall weighting on, Keras scales it by the batch's mean sample weight
(slightly above 1). Builds on `name: scce`; not available with distillation
or deep supervision.

Void-vs-rest loss: With `training.loss.void_weight: w`, every voxel's
loss gains $w$ times the binary cross-entropy of its void score $s_v$ against
its void label $y_v$ (1 for void, 0 otherwise): $-[\thinspace y_v \log s_v + (1 - y_v) \log(1 - s_v)\thinspace]$. The
four-class loss is unchanged; the added term trains the void score directly
for the two-class decision voids are judged on.

Deep supervision: With `model.deep_supervision: true`, the U-Net gets
one extra output per level below full resolution: after each decoder block
at 1/2, 1/4, ... resolution and after the bottleneck, so depth d gives d - 1
extra outputs (a depth-4 model has them at 1/2, 1/4 and 1/8; depth 5 adds
1/16). Each is trained against the class fractions in the blocks of the
full-resolution labels it covers (the one-hot labels averaged over $2^3$,
$4^3$, … voxels), so blocks that straddle a boundary keep both classes. The
losses are weighted 1, 1/2, 1/4, ... from full resolution down, normalized
to sum to 1. The coarse outputs exist only during training: validation,
`best.keras` and everything downstream use the full-resolution output
alone. The training crop and validation crop must be divisible by
$2^{\mathrm{depth}-1}$, as for any U-Net of that depth.

Strip pooling: With `model.strip_pool: {axes: [z], length: n}`, a
block after the bottleneck adds context averaged along long, narrow
strips, adapted to 3D from Hou et al. (2020,
[CVPR](https://openaccess.thecvf.com/content_CVPR_2020/html/Hou_Strip_Pooling_Rethinking_Spatial_Pooling_for_Scene_Parsing_CVPR_2020_paper.html)).
For each listed axis, the bottleneck features are averaged over $n$ cells
along that axis and 1 cell across it, then mixed across the other two
axes by a $3\times3$ convolution. The strips are summed, passed through a
ReLU and a $1\times1\times1$ convolution, and added to the bottleneck
output. It is meant for redshift-space inputs, where fingers of God
stretch structure along the line of sight (z). Two differences from Hou et
al.:

- The block is added to the features rather than multiplying them by a
  sigmoid gate, and its last convolution starts at zero. A model with the
  block therefore starts out computing exactly what the same model without
  it computes, and `training.init_from` can start it from a trained model
  without changing that model's predictions.
- The window has a fixed length instead of spanning the whole crop, so
  96-cell training crops and 128-cell prediction crops see the same
  context.

`length` counts bottleneck cells, each $2^{\mathrm{depth}-1}$ grid cells
wide, and must be odd so the window is centered. At depth 5 on the
$0.4\thinspace h^{-1}$ Mpc TNG grid, `length: 5` spans 80 grid cells,
$32\thinspace h^{-1}$ Mpc.

Residual blocks: With `model.residual: true`, every convolution block
(encoder, bottleneck and decoder) gets a shortcut from its input to its
output, added after the second convolution's normalization (and FiLM, if
any) and before its ReLU: the post-activation block of He et al. (2016,
[arXiv:1512.03385](https://arxiv.org/abs/1512.03385)). Every block of
this U-Net changes the number of channels (the first from the input
channels, each encoder block doubles them, each decoder block halves the
joined channels), so the shortcut is always a $1\times1\times1$
convolution with batch normalization, never the identity; they call this a
projection shortcut. The number of blocks, max pooling and batch
normalization stay as they are. nnU-Net's residual encoder (Isensee et al.
2024, [arXiv:2404.09556](https://arxiv.org/abs/2404.09556)) differs: it
has residual blocks in the encoder only, more of them at coarser levels,
strided-convolution downsampling and instance normalization.

Attention gates: With `model.attention_gates: {levels: [...]}`, the skip
connection at each listed level (0 is full resolution, the coarsest skip
is depth - 2) is scaled before it is joined to the upsampled decoder
features, as in Attention U-Net (Oktay et al. 2018,
[arXiv:1804.03999](https://arxiv.org/abs/1804.03999)). With $x$ the skip
features and $g$ the decoder features on the grid twice as coarse (the
ones about to be upsampled to this level),

$$\alpha = \sigma\big(\psi(\mathrm{ReLU}(W_x x + W_g g + b_g)) + b_\psi\big),$$

where $W_x$ is a $2\times2\times2$ convolution with stride 2 and no bias,
bringing $x$ to $g$'s grid, $W_g$ and $\psi$ are $1\times1\times1$
convolutions, $\psi$ to a single channel, and $\sigma$ is the sigmoid.
$\alpha$, one number between 0 and 1 per voxel, is brought to $x$'s grid
by trilinear interpolation and multiplies every channel of $x$. $\psi$
starts at zero, so every gate starts at $\alpha = 0.5$ everywhere. The
paper leaves the finest skip ungated. `gates_per_skip: 2` and
`output_transform: true` add what the paper's code has beyond its
equations: several gates on one skip, joined by a $1\times1\times1$
convolution, batch normalization and ReLU, and a $1\times1\times1$
convolution and batch normalization after each gate. The layers
`gate{level}_alpha` hold the coefficients.

Bottleneck attention: With `model.bottleneck_attention: {blocks, heads,
mlp_ratio}`, transformer blocks follow the bottleneck's convolution
block, so every bottleneck cell of the crop can draw on every other
(multi-head self-attention, then two dense layers, each with layer
normalization before it and added to its input, as in the UNETR blocks
below). There is no position embedding, as in the non-local blocks of
Wang et al. (2018, [arXiv:1711.07971](https://arxiv.org/abs/1711.07971)),
so the block works on any crop size. Each block's attention output and
last dense layer start at zero, so the block starts as the identity and
the untrained model computes what the plain U-Net computes. The
bottleneck width, `base_filters` $\times 2^{\mathrm{depth}-1}$, must be
divisible by `heads`.

External attention: With `model.external_attention: {memory}`, an
external attention block (Guo et al. 2022,
[arXiv:2105.02358](https://arxiv.org/abs/2105.02358)) follows the
bottleneck, after any transformer blocks. Instead of comparing every
bottleneck cell with every other, it compares each cell with `memory`
learned rows that are shared by all crops, and builds its output from a
second set of learned rows: a $1\times1\times1$ convolution, a dense layer
to the memory rows, a softmax over all cells of the crop for each row,
division by the sum over the rows at each cell, a dense layer back to the
channels, a $1\times1\times1$ convolution and batch normalization, added to
the input, then ReLU, as in the authors' code. The cost is about that of
a $1\times1\times1$ convolution. Because of the softmax over the crop, the
output at a cell depends on the whole crop, as with self-attention. The
last batch normalization's scale starts at zero, so the block starts as
the identity.

With none of the four, the model and its layer names are exactly those of
the plain U-Net, so models trained before they existed load and predict
unchanged.

Redshift-space inputs: Inputs marked `rsd: true` in the catalog have
their tracers moved along one axis, the line of sight (`los_axis`), by
their peculiar velocities; the labels stay the real-space T-web. Rotating
such an input freely would put the line of sight along other axes, so
these runs use `training.rotate: z`, which keeps 16 of the cube's 48
orientations. An input whose line of sight is x or y is turned so it lies
along z: the input and its labels are swapped (y with z, say) when loaded,
for training, validation and test scoring alike (`config.los_swap`,
`observe.los_to_z`). A line of sight along the split axis (x by default)
is refused, because tracers would move between the training, validation
and test slabs; so is a swap that would move the split axis. With the
default split, z and y lines of sight together give 32 of the 48
orientations, each paired with the distortions it would really show.

Radial line of sight (one observer): In a survey the line of sight is
the direction from the observer, so it changes across the volume. Inputs
marked `rsd: radial` in the catalog are made with `observe.radial_view`:
an observer at the box corner, every tracer moved along its own line of
sight (optionally after shifting the box by `grid_shift_cells`, which gives
the same structure a second view; its labels are shifted to match). Such
runs set `data.line_of_sight: {observer: [0, 0, 0]}`, and every input must
be radial. Four channels are appended to every crop and prediction tile
(`geometry.py`): the unit vector from the observer and the distance,
standardized with its mean and standard deviation over the training slab
(saved in `normalization.json` as `#line_of_sight` and never refit). All 48
symmetries are used: the unit vector's components are permuted and
sign-flipped with the crop. The smoothed channel is normalized at the box
faces instead of wrapped, because the box faces are the edges of the
observed volume; training crops never cross the box faces. Test-time
augmentation is refused for these runs. `Pretrained.predict(...,
observer=...)` places the observer in any box.

An observer outside the box (`observe.outside_view`, e.g. at
`observe.diagonal_observer(d)`, d h^-1 Mpc beyond the corner on the box
diagonal) sees one copy of the box: positions are measured from it without
wrapping, the box is not shifted, so the labels are unchanged. Such inputs
are for scoring only for now (notebook 25 section 1c, notebook 26
`OUTSIDE_VIEWS`): the training crops' line-of-sight channels wrap positions
around the box, so `data.line_of_sight.observer` with a negative coordinate
is refused.

`data.line_of_sight: {observer: [0, 0, 0], channels: false}` trains on the
same radial inputs, split, crops and symmetries without the four channels:
the no-line-of-sight baseline. The test slab is still scored by distance to
the box edge. `distance: false` keeps the three unit-vector channels and
drops the distance channel (the training slab, validation slab and test slab
lie at increasing distance from a corner observer, so a model reading the
distance extrapolates on the later slabs).

Line-of-sight conditioning: Input channels alone were ignored by the
trained radial models (notebook 26). With `model.los_conditioning: {blocks:
[...], units: 32}` the line-of-sight channels also act inside the named
blocks (`enc0` ... `bottom` ... `dec0`, or `all`): averaged to the block's
resolution, embedded per voxel by one shared two-layer network
(`LineOfSightEmbedding`), they scale and shift every feature after each
normalization, x -> x (1 + gamma) + beta (`FiLM` with a per-voxel embedding,
the placement of SPADE, Park et al. 2019). The FiLM layers start at zero, so
the untrained model computes the same as the plain U-Net. Not combined with
`model.conditioning`.

Wedge split for radial views: A slab lies at one range of distances
from a corner observer (training, validation and test slabs at increasing
distance along x), so the three slabs are not alike for a radial run.
`data.split: {method: wedges}` cuts the box instead by the azimuth of each
grid point around the z axis through the observer (`split.wedge_split`).
Each part runs from the observer to the far side of the box and spans all z;
the validation and test wedges are mirror images across the plane x = y
(same distances from the observer, heights and distances to the box faces).
`layout: middle` (default) puts validation and test around the diagonal
(33.4 to 45 and 45 to 56.6 degrees for fractions 0.66 / 0.17 / 0.17), training
on both sides; `layout: edges` puts them along the box faces (0 to 16.7 and
73.3 to 90 degrees for 0.7 / 0.15 / 0.15), where 41% of their voxels lie
within 10 h^-1 Mpc of a face (middle: 13%) and the scores drop. Gaps: grid points within `buffer / 2` cells of an inner
boundary plane are left out, and those within `buffer` cells of the far
faces x = n and y = n, which the periodic box joins to the wedges along the
near faces. Training crops lie entirely inside the training wedge, also in a
shifted view, whose wedge is rolled with its labels. Needs
`data.line_of_sight` with the observer at [0, 0, 0]. Data-limit tests with
`layout: middle`, validation and test unchanged: `train_part: one_side`
trains on the side next to validation only (0 to 33.4 degrees for
0.66 / 0.17 / 0.17); `train_part: z_layers` keeps both sides but only
alternate layers of `z_layer` cells in z (default 128: z = 0 to 127 and 256
to 383 on a 512 grid; at least `training.crop`). Each keeps half the training
volume, and 96^3 crops reach half as much of the box as with the whole
training part (29% against 58.5%). Trimming each side to a narrower wedge
does not work: near the observer 96^3 crops no longer fit.

Rotated subcubes (`data.split.method: rotated_subcubes`), for real-space
inputs and radial views: the box is cut into subcubes of `size` cells, one per octant is
held out completely (`fold` picks which), and the 48 orientations of each of the others
are divided into `val_orientations`, `test_orientations` and the rest, which are
for training. Each crop lies inside one subcube and is turned to one of that
subcube's allowed orientations, with its line-of-sight channels; shifted
views follow the same subcubes. Validation uses the validation orientations.
After training every subcube is predicted on its own and scored in three sets:
training subcubes in training orientations, training subcubes in test
orientations, and held-out subcubes. `test_scores.json` has the held-out scores and all
three under `sets`; `subcube_scores.json` has a confusion matrix per subcube.
These scores see less context than whole-box predictions, so they do not compare
with slab or wedge scores. `rotated_subcubes.paired_difference` compares runs
with different folds subcube by subcube.

Where the training data lives (`training.data_device`): The sampler
stacks all inputs (float16) and labels into one array. With `auto` (default)
it stays on the GPU if it takes at most 20% of the GPU's memory (read with
`nvidia-smi`; kept on the GPU if that fails), which is fastest. Otherwise it
is kept in ordinary memory: each batch's crops are cut there and only they
(e.g. 8 x 96^3 x 2 channels, about 28 MB) go to the GPU, where the
line-of-sight channels, the turn and the model run. Eight subhalo inputs
take 4.3 GB, too much next to a line-of-sight-conditioned model on a 16 GB
T4. `gpu` or `cpu` force the choice. The batches are identical either way.
Each run records its GPU in `env.json` (one entry per session).

Batches by global step: `train.run` hands Keras a generator of batches
for global steps `first_epoch * steps` to `epochs * steps`
(`CropSampler.batches`); each batch's random draws come from (seed, global
step) alone. Keras feeds generators through `tf.data` with
`prefetch(AUTOTUNE)`, so the next batches are made while the model trains,
and neither that prefetching (across epoch boundaries too) nor resuming can
change which batches a run sees.

Prediction on radial views: A radial view is not periodic: its box
faces are the edges of the observed volume. `evaluate_run`,
`Pretrained.predict` and `predict_volume(periodic=False)` keep every
prediction crop inside the box (a crop at a face is moved inward) and smooth
without wrapping. A periodic box (real space, or a fixed line of sight) is
predicted with crops wrapping around its edges, as before.

Planned, not yet implemented: weighting the loss by distance to the
void boundary.

## Vision transformer encoder (UNETR, experimental)

With `model.arch: unetr`, the U-Net's encoder is replaced by a vision
transformer, following UNETR (Hatamizadeh et al. 2022,
[arXiv:2103.10504](https://arxiv.org/abs/2103.10504)); see
`models/unetr.py`. The crop is cut into cubic patches of `vit.patch` cells
a side, and a strided convolution turns each patch into a token, a vector
of `vit.dim` numbers. A stack of `vit.blocks` transformer blocks follows.
In each block every token is compared with every other token in the crop
(multi-head self-attention), then passed through two dense layers; both
steps are added to the block's input and preceded by layer normalization.
The token grids after several blocks are upsampled by transposed
convolutions and merged into a decoder built from the U-Net's convolution
blocks, which also takes the input at full resolution. With patch
$2^m$, the decoder has $m + 1$ levels, and level $j$ ($1/2^j$ resolution)
takes block $\mathrm{round}(j \cdot \mathrm{blocks}/m)$; the last block is the
bottleneck. With 16-cell patches and 12 blocks this picks blocks 3, 6, 9
and 12, as in the paper. `model.depth`, `conditioning`,
`deep_supervision`, `strip_pool`, `residual`, `attention_gates`,
`bottleneck_attention` and `external_attention` do not apply.

Differences from the paper:

- Position embedding: Attention compares tokens by their contents
  only, so each token gets a vector added that encodes where it sits in
  the crop. The paper learns one vector per token position, which ties the
  model to one crop size. Here the vector is fixed: along each axis, token
  index $n$ gets $\sin(n\omega_k)$ and $\cos(n\omega_k)$ for
  $\omega_k = 10000^{-k/K}$, $k = 0 \ldots K-1$, $K = \mathrm{dim}/6$
  (Vaswani et al. 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)),
  the three axes taking a third of the channels each. It is defined for
  any grid, so the 64-cell validation crops (the validation slab is 70
  cells thick) use the model unchanged, and the dot product of two
  tokens' vectors depends only on their offset. This is a choice, not the
  only reasonable one: a learned embedding interpolated to other grid
  sizes, or a learned bias on the attention scores that depends on the
  offset between tokens (as in Swin), are the main alternatives and have
  not been tried.
- Prediction crop: The model has only seen the token positions of a
  training crop, so `evaluate.crop` may not exceed `training.crop`.
  `configs/research/vit/C_mixed_smooth2ch_unetr.yaml` predicts on 96-cell
  crops with a 24-cell margin, a 48-cell core per crop
  ($11^3 = 1331$ crops for a 512-cell box, against $8^3 = 512$ for the
  default 128-cell crops with a 32-cell margin).
- Size: The paper uses 16-cell patches and 12 blocks of width 768
  (92.6M weights in total). The default here is 8-cell patches ($3.2\thinspace h^{-1}$
  Mpc on the TNG grid; a 96-cell crop is 1728 tokens) and 9 blocks of width
  240 with 8 heads: 7.4M weights, 6.2M of them in the transformer, against
  5.6M for the depth-5 U-Net with two input channels.
- Learning rate: The paper trains with AdamW at $10^{-4}$; the research
  config does the same, against $10^{-3}$ for the U-Net.
- Stem (optional): With `vit.stem: conv`, the single patch convolution
  is replaced by a stack of stride-2 $3^3$ convolutions (one per halving,
  three for 8-cell patches; channels doubling up to `dim`, each with batch
  normalization and ReLU) and a $1^3$ convolution to `dim`, following Xiao
  et al. 2021 ([arXiv:2106.14881](https://arxiv.org/abs/2106.14881)), who
  found it made ViTs less sensitive to optimizer settings and more accurate.
  The token grid is the same; what changes is that the reduction of a patch
  to one token is spread over several nonlinear steps that overlap
  neighbouring patches. The paper also removes one transformer block to keep
  the computation equal; here the number of blocks is left to `vit.blocks`.
  The default, `patch`, is the paper's single convolution.

Like the U-Net, the model is not rotation-invariant by construction (the
patch convolution and the position embedding both change under a
rotation), so the rotation augmentation applies as before.

## Training on a coarser grid

A model can train on a coarser grid, so a crop of the same cell count
covers more of the box, and still be scored at full resolution.
`scripts/make_coarse.py` (notebook 07) writes $256^3$ inputs and a $256^3$
mask recomputed from the dark matter with the same $\sigma_\mathrm{eff}$. A config
then sets `evaluate.labels` to the $512^3$ mask: each $256^3$ prediction fills
its $2 \times 2 \times 2$ fine cells and is scored on the same test slab at $512^3$.
Halving `data.split.buffer` (8 instead of 16) makes the $256^3$ slabs exactly
half the $512^3$ ones. See `configs/research/subhalo/A256_scratch_L10.yaml`.

## The first paper's split (split test)

`data.subcubes` replaces the slab split with the first paper's protocol, to
test whether that protocol affects the scores (`src/deepvoid/subcubes.py`,
configs in `configs/research/papersplit/`). The box is cut into non-overlapping $128^3$
subcubes, each stored with copies rotated by 90, 180 and 270 degrees about
one axis, and the examples are split 80/20 at random. One layer of subcubes
(x in [384, 512) by default) is held out entirely and used only for the
final scores.

| Setting | Default | What it does |
|---|---|---|
| `size` | 128 | Subcube side in cells |
| `rotations` | 4 | Copies per subcube (0, 90, 180, 270 degrees) |
| `val_fraction` | 0.2 | Fraction of examples (or regions) for validation |
| `split_by` | `copy` | `copy`: each rotated copy is its own example, as in the paper; `region`: the copies of a region stay together |
| `holdout` | [384, 512] | x range of the held-out test subcubes |
| `seed` | 12 | Seed for the split |

Training uses whole subcubes, shuffled each epoch, with no other
augmentation. `test_scores.json` has `validation` and `test` scores, both
from predicting each subcube whole, and the fraction of validation examples
whose region also has a copy in training, plus per-region scores with their
mean and standard error. If rotated copies in training helped, a `copy` run
would score higher on validation than on test; a `region` run is the
control. At spacing $10\thinspace h^{-1}\thinspace\mathrm{Mpc}$ the two agree within the errors
([overview](overview.md), section 7).

## Watching a run

- `log.csv` in the run folder gets a row per epoch with the training loss
  and accuracy, the validation scores and the learning rate. The whole file
  is rewritten each epoch, so the copy on Google Drive stays current.
- TensorBoard shows the same numbers as curves, plus a validation slice
  each epoch with the truth above and the prediction below. Logs are written
  to local disk and copied to `tensorboard/` in the run folder each epoch.
  In Colab, start it before training:
  `%tensorboard --logdir /tmp/deepvoid_tensorboard`.
- The cell output prints one line per epoch with the monitored score and the
  best so far.

On track looks like validation MCC rising over the first 10 to 20 epochs and
the predicted slice coming to resemble the truth.

## Resuming

Every epoch saves `last.keras` (weights and optimizer state), `ema.npz` and
`state.json` (epoch, best score, epochs without improvement). If a run is
interrupted (a Colab timeout, a disconnect, the computer sleeping), run the
same config again: it picks up after the last completed epoch, with the same
learning-rate schedule and the same sequence of crops. At most the epoch in
progress is lost.

Resuming refuses to continue if any setting other than `training.epochs` or
`evaluate` has changed; start a new run with a new name instead.

## Several seeds

`run_seeds(config, [1, 2, 3])` trains one run per seed, in folders
`<name>_seed1`, `<name>_seed2`, ..., and returns the mean and standard
deviation of each test score. Differences between configs smaller than the
seed-to-seed spread are not meaningful. Each seed's run resumes on its own,
so the whole call can simply be rerun after an interruption.
