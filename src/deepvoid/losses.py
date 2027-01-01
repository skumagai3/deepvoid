"""Loss functions. Requires TensorFlow / Keras 3.

All losses are differentiable in every term and serializable, so saved
models reload without extra bookkeeping.

- :class:`WeightedSCCE`: cross-entropy over the four classes, with optional
  per-class weights, plus optionally ``void_weight`` times a void-vs-rest
  term: the binary cross-entropy of the void score s_v against the void
  label, -[1(void) log s_v + (1 - 1(void)) log(1 - s_v)]. That term trains
  the void score directly for the two-class decision voids are judged on.
- :class:`DiceSCCE`: the same, plus a soft Dice term.
- :class:`ClDiceSCCE`: the same cross-entropy plus a clDice term (Shit et al.
  2021, CVPR, "clDice - a Novel Topology-Preserving Loss Function for Tubular
  Structure Segmentation") on the not-void mask: it compares soft skeletons
  of the predicted and true structure (wall, filament, halo), so a gap in a
  predicted wall, which lets two voids join, costs more than its few voxels.
- :class:`DeepSupervisionLoss`: cross-entropy for an extra output at a
  coarser resolution, against the class fractions in each block of the
  full-resolution labels (see ``models.unet``).
- :class:`DistanceLoss`: Huber loss for the signed-distance output, on the
  distance divided by a fixed length (see ``models.unet``, ``distance_head``).
- :class:`EigenvalueLoss`: Huber loss for the output that predicts the tidal
  eigenvalues, on their arcsinh (see ``models.unet``, ``eigenvalue_head``).
- :class:`CenterLoss` and :class:`OffsetLoss`: mean squared error of the
  center heatmap, and L1 error of a vector output (the flow, or the offset
  to the void's center) over the voxels that have a target (see
  ``models.unet``, ``instance_heads``, and ``instances.py``).
- :class:`DistillLoss`: knowledge distillation (Hinton, Vinyals & Dean 2015):
  the weighted cross-entropy against the labels plus a term pulling the
  student's softened class scores towards a teacher's.

With ``ignore_label`` set (training through survey masks, label
``labels.IGNORE`` outside the observed volume), :class:`WeightedSCCE` and
:class:`DiceSCCE` leave those voxels out: the loss is the mean over the
batch's other voxels. :class:`DeepSupervisionLoss` needs no setting: an
ignored voxel has no class, so it adds nothing to a coarse cell's class
fractions.
"""

from __future__ import annotations

import keras
from keras import ops


@keras.saving.register_keras_serializable(package="deepvoid")
class WeightedSCCE(keras.losses.Loss):
    """Sparse categorical cross-entropy with optional per-class weights.

    With ``void_weight`` > 0, adds that multiple of the void-vs-rest binary
    cross-entropy of the void score (class 0) at every voxel.
    """

    def __init__(self, class_weights=None, void_weight=0.0, ignore_label=None, name="weighted_scce",
                 **kwargs):
        super().__init__(name=name, **kwargs)
        self.class_weights = None if class_weights is None else [float(w) for w in class_weights]
        self.void_weight = float(void_weight)
        self.ignore_label = None if ignore_label is None else int(ignore_label)

    def _valid(self, y_true):
        """(labels with ignored voxels set to 0, 1.0 where scored, scale to average over scored voxels)."""
        y_true = ops.cast(y_true, "int32")
        if self.ignore_label is None:
            return y_true, None, None
        valid = ops.cast(ops.not_equal(y_true, self.ignore_label), "float32")
        scale = ops.cast(ops.size(valid), "float32") / ops.maximum(ops.sum(valid), 1.0)
        return ops.where(ops.not_equal(y_true, self.ignore_label), y_true, 0), valid, scale

    def call(self, y_true, y_pred):
        y_true, valid, scale = self._valid(y_true)
        y_pred = ops.clip(ops.cast(y_pred, "float32"), 1e-7, 1.0 - 1e-7)
        ce = -ops.log(ops.take_along_axis(y_pred, y_true[..., None], axis=-1))[..., 0]
        if self.class_weights is not None:
            ce = ce * ops.take(ops.convert_to_tensor(self.class_weights), y_true)
        if self.void_weight:
            is_void = ops.cast(ops.equal(y_true, 0), "float32")
            s_void = y_pred[..., 0]
            bce = -(is_void * ops.log(s_void) + (1.0 - is_void) * ops.log(1.0 - s_void))
            ce = ce + self.void_weight * bce
        if valid is not None:
            ce = ce * valid * scale
        return ce

    def get_config(self):
        return {**super().get_config(), "class_weights": self.class_weights,
                "void_weight": self.void_weight, "ignore_label": self.ignore_label}


@keras.saving.register_keras_serializable(package="deepvoid")
class DiceSCCE(WeightedSCCE):
    """Weighted cross-entropy plus ``dice_weight`` times the soft Dice loss.

    The Dice term is 1 minus the mean soft Dice score over classes, computed
    over the whole batch, so every class counts equally however rare it is.
    """

    def __init__(self, class_weights=None, dice_weight=1.0, n_classes=4, void_weight=0.0,
                 ignore_label=None, name="dice_scce", **kwargs):
        super().__init__(class_weights=class_weights, void_weight=void_weight,
                         ignore_label=ignore_label, name=name, **kwargs)
        self.dice_weight = float(dice_weight)
        self.n_classes = int(n_classes)

    def call(self, y_true, y_pred):
        ce = super().call(y_true, y_pred)
        p = ops.cast(y_pred, "float32")
        labels, valid, _ = self._valid(y_true)
        t = ops.one_hot(labels, self.n_classes)
        if valid is not None:
            p, t = p * valid[..., None], t * valid[..., None]
        axes = tuple(range(len(p.shape) - 1))
        intersection = ops.sum(p * t, axis=axes)
        total = ops.sum(p, axis=axes) + ops.sum(t, axis=axes)
        dice = (2.0 * intersection + 1.0) / (total + 1.0)
        return ce + self.dice_weight * (1.0 - ops.mean(dice))

    def get_config(self):
        return {**super().get_config(), "dice_weight": self.dice_weight,
                "n_classes": self.n_classes}


def _soft_erode(x):
    """Soft erosion of a (batch, n, n, n, 1) field in [0, 1]: the minimum of three 1D min-pools
    (Shit et al. 2021, their soft-skeleton code), so a one-voxel sheet is removed in one step."""
    p = [-ops.max_pool(-x, pool_size=k, strides=1, padding="same") for k in ((3, 1, 1), (1, 3, 1), (1, 1, 3))]
    return ops.minimum(ops.minimum(p[0], p[1]), p[2])


def _soft_dilate(x):
    return ops.max_pool(x, pool_size=(3, 3, 3), strides=1, padding="same")


def soft_skeleton(x, iterations: int):
    """Soft morphological skeleton of a (batch, n, n, n, 1) field in [0, 1] (Shit et al. 2021,
    Algorithm 1): what each of ``iterations`` erosions removes that an opening would not.
    Structure thicker than about 2 x ``iterations`` voxels keeps an unskeletonized core."""
    skel = ops.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iterations):
        x = _soft_erode(x)
        delta = ops.relu(x - _soft_dilate(_soft_erode(x)))
        skel = skel + ops.relu(delta - skel * delta)
    return skel


def cldice(true_mask, pred_mask, iterations: int, valid=None, smooth: float = 1.0):
    """1 - clDice of two (batch, n, n, n) masks in [0, 1], pooled over the batch.

    Topology precision: share of the predicted skeleton inside the true mask; topology
    sensitivity: share of the true skeleton inside the predicted mask; clDice is their
    harmonic mean. ``valid`` (1 where scored) leaves voxels out of both.
    """
    t, p = true_mask[..., None], pred_mask[..., None]
    if valid is not None:
        t, p = t * valid[..., None], p * valid[..., None]
    s_t, s_p = soft_skeleton(t, iterations), soft_skeleton(p, iterations)
    tprec = (ops.sum(s_p * t) + smooth) / (ops.sum(s_p) + smooth)
    tsens = (ops.sum(s_t * p) + smooth) / (ops.sum(s_t) + smooth)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


@keras.saving.register_keras_serializable(package="deepvoid")
class ClDiceSCCE(WeightedSCCE):
    """Weighted cross-entropy plus ``cldice_weight`` times the clDice loss on the not-void mask.

    The predicted mask is 1 minus the void score, the true one 1 where the label is not void.
    Like the Dice term of :class:`DiceSCCE`, the clDice term is one number for the batch, added
    to every voxel's loss; with sample weights (thin-wall weighting) Keras then scales it by the
    batch's mean sample weight.
    """

    def __init__(self, class_weights=None, cldice_weight=0.3, iterations=5, void_weight=0.0,
                 ignore_label=None, name="cldice_scce", **kwargs):
        super().__init__(class_weights=class_weights, void_weight=void_weight,
                         ignore_label=ignore_label, name=name, **kwargs)
        self.cldice_weight = float(cldice_weight)
        self.iterations = int(iterations)

    def call(self, y_true, y_pred):
        ce = super().call(y_true, y_pred)
        labels, valid, _ = self._valid(y_true)
        structure_true = ops.cast(ops.not_equal(labels, 0), "float32")
        structure_pred = 1.0 - ops.cast(y_pred, "float32")[..., 0]
        return ce + self.cldice_weight * cldice(structure_true, structure_pred, self.iterations, valid)

    def get_config(self):
        return {**super().get_config(), "cldice_weight": self.cldice_weight,
                "iterations": self.iterations}


@keras.saving.register_keras_serializable(package="deepvoid")
class DeepSupervisionLoss(keras.losses.Loss):
    """Cross-entropy for an output ``factor`` times coarser than the labels.

    The target for each coarse cell is the fraction of each class among the
    factor^3 full-resolution voxels it covers (the one-hot labels averaged
    over the block), so blocks that straddle a boundary keep both classes
    rather than being forced to one. Per-class weights, if given, weight each
    cell by sum_c fraction_c * weight_c.
    """

    def __init__(self, factor: int, class_weights=None, n_classes=4,
                 name="deep_supervision", **kwargs):
        super().__init__(name=name, **kwargs)
        self.factor = int(factor)
        self.class_weights = None if class_weights is None else [float(w) for w in class_weights]
        self.n_classes = int(n_classes)

    def call(self, y_true, y_pred):
        t = ops.one_hot(ops.cast(y_true, "int32"), self.n_classes)
        t = ops.average_pool(t, pool_size=self.factor, strides=self.factor, padding="valid")
        p = ops.clip(ops.cast(y_pred, "float32"), 1e-7, 1.0)
        ce = -ops.sum(t * ops.log(p), axis=-1)
        if self.class_weights is not None:
            ce = ce * ops.sum(t * ops.convert_to_tensor(self.class_weights), axis=-1)
        return ce

    def get_config(self):
        return {**super().get_config(), "factor": self.factor,
                "class_weights": self.class_weights, "n_classes": self.n_classes}


@keras.saving.register_keras_serializable(package="deepvoid")
class DistanceLoss(keras.losses.Loss):
    """Huber loss of the distance output against the signed distance / ``scale``.

    The output predicts d / scale (``scale`` in the same units as the target,
    h^-1 Mpc), so a fresh head starts on the right scale and the loss is of
    the order of the cross-entropy. Errors below ``delta`` (in units of scale)
    are penalized quadratically, larger ones linearly, so the deepest voids
    do not dominate. Targets have shape (..., 1).
    """

    def __init__(self, scale: float, delta: float = 1.0, name="distance", **kwargs):
        super().__init__(name=name, **kwargs)
        self.scale, self.delta = float(scale), float(delta)

    def call(self, y_true, y_pred):
        err = ops.abs(ops.cast(y_pred, "float32") - ops.cast(y_true, "float32") / self.scale)
        quad = ops.minimum(err, self.delta)
        return ops.mean(0.5 * quad ** 2 + self.delta * (err - quad), axis=-1)

    def get_config(self):
        return {**super().get_config(), "scale": self.scale, "delta": self.delta}


@keras.saving.register_keras_serializable(package="deepvoid")
class EigenvalueLoss(keras.losses.Loss):
    """Huber loss of the eigenvalue output, averaged over the three eigenvalues.

    Target and output are arcsinh(eigenvalue), shape (..., 3). arcsinh is close
    to the eigenvalue itself near the T-web threshold (arcsinh 0.65 = 0.61) and
    grows like a logarithm above it, so the large values in halos do not
    dominate. Errors above ``delta`` are penalized linearly.
    """

    def __init__(self, delta: float = 1.0, name="eigenvalues", **kwargs):
        super().__init__(name=name, **kwargs)
        self.delta = float(delta)

    def call(self, y_true, y_pred):
        err = ops.abs(ops.cast(y_pred, "float32") - ops.cast(y_true, "float32"))
        quad = ops.minimum(err, self.delta)
        return ops.mean(0.5 * quad ** 2 + self.delta * (err - quad), axis=-1)

    def get_config(self):
        return {**super().get_config(), "delta": self.delta}


@keras.saving.register_keras_serializable(package="deepvoid")
class CenterLoss(keras.losses.Loss):
    """Mean squared error of the center heatmap, over all voxels.

    Targets and outputs have shape (..., 1); the target is the Gaussian
    heatmap of ``instances.center_heatmap``. Panoptic-DeepLab (Cheng et al.
    2020) found MSE better than sigmoid cross-entropy for this output.
    """

    def __init__(self, name="center", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        err = ops.cast(y_pred, "float32") - ops.cast(y_true, "float32")
        return ops.mean(err ** 2, axis=-1)


@keras.saving.register_keras_serializable(package="deepvoid")
class OffsetLoss(keras.losses.Loss):
    """L1 error of a vector output, averaged over the voxels that have a target.

    ``y_true`` (..., 4): the target vector along x, y, z and the mask (1
    where the voxel has a target). ``y_pred`` (..., 3) predicts the vector
    divided by ``scale``: for offsets to a void's center (h^-1 Mpc) a fixed
    length, so a fresh head starts on the right scale; for the flow (unit
    vectors) 1. Per voxel the loss
    is the sum over the three components of |pred - true / scale|; it is
    averaged over the masked voxels of the batch (voxels without a target add
    nothing), so its size does not depend on how much of a crop is void.
    """

    def __init__(self, scale: float, name="offset", **kwargs):
        super().__init__(name=name, **kwargs)
        self.scale = float(scale)

    def call(self, y_true, y_pred):
        y_true = ops.cast(y_true, "float32")
        mask = y_true[..., 3]
        err = ops.sum(ops.abs(ops.cast(y_pred, "float32") - y_true[..., :3] / self.scale), axis=-1)
        # Keras averages the returned values over all voxels; rescale so that this
        # average is the mean over masked voxels only.
        share = ops.sum(mask) / ops.cast(ops.size(mask), "float32")
        return err * mask / ops.maximum(share, 1e-6)

    def get_config(self):
        return {**super().get_config(), "scale": self.scale}


@keras.saving.register_keras_serializable(package="deepvoid")
class DistillLoss(keras.losses.Loss):
    """Labels and a teacher's class scores together.

    ``y_true`` packs both, as the crop sampler serves them: channel 0 is the
    class label, channels 1.. the teacher's class scores at that voxel. Per
    voxel,

        w_y [ alpha * CE(y, p) + (1 - alpha) * T^2 * KL(q_T || p_T) ]

    where p are the student's scores, q the teacher's, x_T = softmax(log x / T)
    (the scores softened by temperature T; log x equals the logits up to a
    constant, which the softmax removes, so this is exact), and w_y the class
    weight of the label. T^2 keeps the soft term's gradients on the same scale
    as T changes (Hinton et al. 2015). Weighting both terms by w_y keeps the
    class balance of the plain loss. alpha = 1 is the plain weighted
    cross-entropy.
    """

    def __init__(self, class_weights=None, alpha=0.5, temperature=2.0, n_classes=4,
                 name="distill", **kwargs):
        super().__init__(name=name, **kwargs)
        self.class_weights = None if class_weights is None else [float(w) for w in class_weights]
        self.alpha, self.temperature = float(alpha), float(temperature)
        self.n_classes = int(n_classes)

    def call(self, y_true, y_pred):
        y_true = ops.cast(y_true, "float32")
        label = ops.cast(ops.round(y_true[..., 0]), "int32")
        q = ops.clip(y_true[..., 1:], 1e-7, 1.0)
        p = ops.clip(ops.cast(y_pred, "float32"), 1e-7, 1.0)
        ce = -ops.log(ops.take_along_axis(p, label[..., None], axis=-1))[..., 0]
        t = self.temperature
        log_p_t = ops.log_softmax(ops.log(p) / t, axis=-1)
        log_q_t = ops.log_softmax(ops.log(q) / t, axis=-1)
        kl = ops.sum(ops.exp(log_q_t) * (log_q_t - log_p_t), axis=-1)
        loss = self.alpha * ce + (1.0 - self.alpha) * t * t * kl
        if self.class_weights is not None:
            loss = loss * ops.take(ops.convert_to_tensor(self.class_weights), label)
        return loss

    def get_config(self):
        return {**super().get_config(), "class_weights": self.class_weights,
                "alpha": self.alpha, "temperature": self.temperature,
                "n_classes": self.n_classes}


@keras.saving.register_keras_serializable(package="deepvoid")
def label_accuracy(y_true, y_pred):
    """Voxel accuracy when ``y_true`` packs the label with a teacher's scores
    (channel 0 is the label), as for :class:`DistillLoss`."""
    label = ops.cast(ops.round(ops.cast(y_true, "float32")[..., 0]), "int32")
    return ops.cast(ops.equal(label, ops.cast(ops.argmax(y_pred, axis=-1), "int32")), "float32")


@keras.saving.register_keras_serializable(package="deepvoid")
def observed_accuracy(y_true, y_pred):
    """Voxel accuracy over voxels not labeled ``labels.IGNORE`` (0 weight for those).

    Keras averages it over all voxels, so the logged value is the share of
    all voxels that are observed and right; the validation scores
    (``callbacks.Validation``) count observed voxels only.
    """
    from .labels import IGNORE
    y = ops.cast(y_true, "int32")
    right = ops.equal(y, ops.cast(ops.argmax(y_pred, axis=-1), "int32")) & ops.not_equal(y, IGNORE)
    return ops.cast(right, "float32")


def build_loss(cfg: dict, class_weights, ignore_label=None):
    name = cfg["name"]
    void_weight = cfg.get("void_weight", 0.0)
    cl = cfg.get("cldice")
    if cl:
        if name != "scce":
            raise ValueError("training.loss.cldice builds on the 'scce' loss")
        return ClDiceSCCE(class_weights, cldice_weight=cl["weight"], iterations=cl["iterations"],
                          void_weight=void_weight, ignore_label=ignore_label)
    if name == "scce":
        return WeightedSCCE(class_weights, void_weight=void_weight, ignore_label=ignore_label)
    if name == "dice_scce":
        return DiceSCCE(class_weights, dice_weight=cfg["dice_weight"], void_weight=void_weight,
                        ignore_label=ignore_label)
    raise ValueError(f"unknown loss {name!r}; use 'scce' or 'dice_scce'")


def deep_supervision_weights(depth: int) -> list[float]:
    """Loss weights for the outputs at factors 1, 2, ..., 2^(depth-1): 1, 1/2, ... normalized."""
    w = [2.0 ** -level for level in range(depth)]
    return [x / sum(w) for x in w]
