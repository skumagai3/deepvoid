"""3D U-Net for voxel-wise classification."""

from __future__ import annotations

import keras
from keras import layers

from .film import FiLM, LastChannels, LineOfSightEmbedding, SpacingEmbedding


def _conv_block(x, filters: int, batch_norm: bool, bn_momentum: float, name: str,
                embedding=None):
    for i in (1, 2):
        x = layers.Conv3D(filters, 3, padding="same", use_bias=not batch_norm,
                          name=f"{name}_conv{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(momentum=bn_momentum, name=f"{name}_bn{i}")(x)
        if embedding is not None:
            x = FiLM(filters, name=f"{name}_film{i}")([x, embedding])
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return x


STRIP_SHAPES = {  # (pooling window, in-plane convolution) for a strip along each axis
    "x": (lambda n: (n, 1, 1), (1, 3, 3)),
    "y": (lambda n: (1, n, 1), (3, 1, 3)),
    "z": (lambda n: (1, 1, n), (3, 3, 1)),
}


def _strip_context(x, axes, length: int, name: str):
    """Add context averaged along long, narrow strips (Hou et al. 2020, 3D).

    For each axis in ``axes``, the features are averaged over a window of
    ``length`` cells along that axis (1 cell across the others), then mixed
    across the other two axes by a 3x3 convolution. The strips are summed,
    passed through a ReLU and a 1x1x1 convolution, and added to the input.
    That last convolution starts at zero, so the block starts as the
    identity: a model built with it computes the same thing as one without,
    until training changes it. (Hou et al. multiply the input by a sigmoid
    gate instead; the residual form is used here so a trained model can be
    copied in unchanged.) The window has a fixed length rather than spanning
    the whole crop, so training and prediction crops of different sizes see
    the same context.
    """
    channels = x.shape[-1]
    strips = []
    for axis in axes:
        window, kernel = STRIP_SHAPES[axis]
        s = layers.AveragePooling3D(window(length), strides=1, padding="same",
                                    name=f"{name}_strip_{axis}_pool")(x)
        strips.append(layers.Conv3D(channels, kernel, padding="same",
                                    name=f"{name}_strip_{axis}_conv")(s))
    s = strips[0] if len(strips) == 1 else layers.Add(name=f"{name}_strip_sum")(strips)
    s = layers.Activation("relu", name=f"{name}_strip_relu")(s)
    s = layers.Conv3D(channels, 1, kernel_initializer="zeros", name=f"{name}_strip_out")(s)
    return layers.Add(name=f"{name}_strip_add")([x, s])


def unet3d(depth: int = 4, base_filters: int = 16, n_classes: int = 4,
           in_channels: int = 1, batch_norm: bool = True, bn_momentum: float = 0.99,
           dropout: float = 0.0, conditioning: dict | None = None,
           deep_supervision: bool = False, strip_pool: dict | None = None, distance_head: bool = False,
           instance_heads: str | None = None, eigenvalue_head: bool = False,
           los_conditioning: dict | None = None, n_los: int = 4,
           name: str = "unet3d") -> keras.Model:
    """Build a 3D U-Net.

    The input side length is left open, so a model trained on 64^3 crops can
    predict on larger cubes, as long as the side is divisible by
    2^(depth - 1). Layers are named by block (``enc0``, ``enc1``, ...,
    ``bottom``, ``dec...``) so they can be matched or frozen by name. The
    output is a float32 softmax, which keeps it stable under mixed precision.

    With ``conditioning`` (a dict of :class:`SpacingEmbedding` settings,
    e.g. ``{"units": 32, "noise": 0.1}``), the model takes a second input,
    ``spacing``, of shape (batch, 1, 1, 1, 1) holding the tracer spacing in
    h^-1 Mpc, and every convolution is followed by a FiLM layer (see
    ``film.py``). Inputs are then passed as a dict with keys ``density``
    and ``spacing``.

    With ``distance_head``, the model has a second output, ``distance``: a
    linear 1x1x1 convolution on the same last decoder features as the class
    logits, predicting the signed distance to the void boundary divided by a
    fixed length (``losses.DistanceLoss``). Not with deep supervision.

    With ``eigenvalue_head``, the model has a second output, ``eigenvalues``:
    a linear 1x1x1 convolution with 3 channels on the same last decoder
    features as the class logits, predicting arcsinh of the three tidal
    eigenvalues of the matter, smallest first (``losses.EigenvalueLoss``). Not
    with deep supervision or the other extra outputs.

    With ``instance_heads="flow"``, the model has two outputs: the class
    scores and ``flow`` (3 channels, linear: the direction in which a void
    voxel gets deeper inside its void). With ``instance_heads="offset"``, it
    has three: the class scores, ``center`` (1 channel, linear: the heatmap
    of void centers) and ``offset`` (3 channels, linear: the vector from each
    voxel to its void's center, divided by a fixed length). Each head is a
    3x3x3 convolution with ``base_filters`` filters and ReLU, then a 1x1x1
    convolution, on the same last decoder features as the class logits
    (layers ``flow_conv``, ``flow_out``, or ``center_conv``, ``center_out``,
    ``offset_conv``, ``offset_out``). See ``instances.py`` and
    ``losses.OffsetLoss``. Not with deep supervision or ``distance_head``.

    With ``deep_supervision``, the model has one extra output per level
    below full resolution: after each decoder block at 1/2, 1/4, ... and
    after the bottleneck, a 1x1x1 convolution and softmax give class scores
    at that resolution (outputs ``ds1`` ... ``ds{depth-1}``, at 2^level times
    coarser). The outputs are then a list, full resolution first; these
    extra outputs are only for training (see ``losses.DeepSupervisionLoss``),
    and :func:`main_output` gives the model with the full-resolution output
    alone, which is what gets saved for prediction.

    With ``strip_pool`` (e.g. ``{"axes": ["z"], "length": 5}``), a strip
    pooling block (:func:`_strip_context`) follows the bottleneck. ``length``
    counts bottleneck cells, each 2^(depth-1) grid cells wide.

    With ``los_conditioning`` (``{"blocks": [...], "units": 32}``; block
    names ``enc0`` ... ``bottom`` ... ``dec0``), the last ``n_los`` input
    channels are the line-of-sight channels (unit vector to the observer
    and standardized distance). They stay part of the input, and in each
    named block they also set a per-voxel scale and shift of the features
    after every normalization: averaged over 2^level cells to the block's
    resolution, embedded by one shared :class:`LineOfSightEmbedding`, and
    applied by :class:`FiLM`. The FiLM layers start at zero, so the
    untrained model computes the same as the plain U-Net.
    """
    inputs = keras.Input(shape=(None, None, None, in_channels), name="density")
    emb = None
    model_inputs = inputs
    if conditioning is not None:
        spacing = keras.Input(shape=(None, None, None, 1), name="spacing")
        emb = SpacingEmbedding(**conditioning, name="spacing_embedding")(spacing)
        model_inputs = {"density": inputs, "spacing": spacing}
    block = dict(batch_norm=batch_norm, bn_momentum=bn_momentum, embedding=emb)
    los_at = {}                            # block name -> per-voxel line-of-sight embedding
    if los_conditioning is not None:
        if conditioning is not None:
            raise ValueError("los_conditioning and conditioning cannot be combined")
        if in_channels <= n_los:
            raise ValueError(f"los_conditioning needs more than {n_los} input channels")
        los = LastChannels(n_los, name="los_channels")(inputs)
        embed = LineOfSightEmbedding(los_conditioning.get("units", 32), name="los_embedding")
        per_level = {}                     # resolution level -> embedded channels at it
        for blk in los_conditioning["blocks"]:
            level = depth - 1 if blk == "bottom" else int(blk[3:])
            if level not in per_level:
                pooled = los if level == 0 else layers.AveragePooling3D(
                    2 ** level, name=f"los_pool{level}")(los)
                per_level[level] = embed(pooled)
            los_at[blk] = per_level[level]

    def blk_kw(name):
        return {**block, "embedding": los_at.get(name, emb)}

    x, skips = inputs, []
    for level in range(depth - 1):
        x = _conv_block(x, base_filters * 2 ** level, name=f"enc{level}", **blk_kw(f"enc{level}"))
        skips.append(x)
        x = layers.MaxPooling3D(2, name=f"enc{level}_pool")(x)

    x = _conv_block(x, base_filters * 2 ** (depth - 1), name="bottom", **blk_kw("bottom"))
    if strip_pool:
        x = _strip_context(x, strip_pool["axes"], strip_pool["length"], name="bottom")
    if dropout:
        x = layers.Dropout(dropout, name="bottom_dropout")(x)
    coarse = {depth - 1: x}

    for level in reversed(range(depth - 1)):
        x = layers.Conv3DTranspose(base_filters * 2 ** level, 2, strides=2,
                                   name=f"dec{level}_up")(x)
        x = layers.Concatenate(name=f"dec{level}_concat")([x, skips[level]])
        x = _conv_block(x, base_filters * 2 ** level, name=f"dec{level}", **blk_kw(f"dec{level}"))
        if level > 0:
            coarse[level] = x

    logits = layers.Conv3D(n_classes, 1, name="logits")(x)
    probs = layers.Activation("softmax", dtype="float32", name="probs")(logits)
    if eigenvalue_head:
        if deep_supervision or distance_head or instance_heads:
            raise ValueError("eigenvalue_head does not work with deep_supervision, distance_head or instance_heads")
        e = layers.Conv3D(3, 1, name="eigenvalues_conv")(x)
        eig = layers.Activation("linear", dtype="float32", name="eigenvalues")(e)
        return keras.Model(model_inputs, [probs, eig], name=name)
    if instance_heads:
        if deep_supervision or distance_head:
            raise ValueError("instance_heads does not work with deep_supervision or distance_head")
        if instance_heads not in ("flow", "offset"):
            raise ValueError("instance_heads must be 'flow' or 'offset'")
        if instance_heads == "flow":
            f = layers.Conv3D(base_filters, 3, padding="same", activation="relu", name="flow_conv")(x)
            f = layers.Conv3D(3, 1, name="flow_out")(f)
            flow = layers.Activation("linear", dtype="float32", name="flow")(f)
            return keras.Model(model_inputs, [probs, flow], name=name)
        c = layers.Conv3D(base_filters, 3, padding="same", activation="relu", name="center_conv")(x)
        c = layers.Conv3D(1, 1, name="center_out")(c)
        center = layers.Activation("linear", dtype="float32", name="center")(c)
        o = layers.Conv3D(base_filters, 3, padding="same", activation="relu", name="offset_conv")(x)
        o = layers.Conv3D(3, 1, name="offset_out")(o)
        offset = layers.Activation("linear", dtype="float32", name="offset")(o)
        return keras.Model(model_inputs, [probs, center, offset], name=name)
    if distance_head:
        if deep_supervision:
            raise ValueError("distance_head does not work with deep_supervision")
        d = layers.Conv3D(1, 1, name="distance_conv")(x)
        dist = layers.Activation("linear", dtype="float32", name="distance")(d)
        return keras.Model(model_inputs, [probs, dist], name=name)
    if not deep_supervision:
        return keras.Model(model_inputs, probs, name=name)
    heads = []
    for level in range(1, depth):
        h = layers.Conv3D(n_classes, 1, name=f"ds{level}_logits")(coarse[level])
        heads.append(layers.Activation("softmax", dtype="float32", name=f"ds{level}")(h))
    return keras.Model(model_inputs, [probs] + heads, name=name)


def main_output(model: keras.Model) -> keras.Model:
    """The model with only its full-resolution output (shares all weights)."""
    if len(model.outputs) == 1:
        return model
    return keras.Model(model.input, model.outputs[0], name=model.name)


def is_conditioned(model: keras.Model) -> bool:
    """True if the model takes a ``spacing`` input."""
    return any(layer.name == "spacing_embedding" for layer in model.layers)


def copy_weights(source: keras.Model, target: keras.Model) -> tuple[list[str], list[str]]:
    """Copy weights layer by layer, matching layers by name and weight shapes.

    Used to start a run from a trained model, including a plain model into a
    conditioned one (the FiLM layers, absent from the source, keep their
    identity initialization). Returns the names of the layers copied and of
    the target layers with weights that were left as they were.
    """
    by_name = {layer.name: layer for layer in source.layers}
    copied, skipped = [], []
    for layer in target.layers:
        weights = layer.get_weights()
        if not weights:
            continue
        old = by_name.get(layer.name)
        old_weights = old.get_weights() if old is not None else []
        if [w.shape for w in old_weights] == [w.shape for w in weights]:
            layer.set_weights(old_weights)
            copied.append(layer.name)
        else:
            skipped.append(layer.name)
    return copied, skipped


def freeze_encoder(model: keras.Model, levels: int) -> None:
    """Freeze the first ``levels`` encoder blocks (all their layers, by name)."""
    prefixes = tuple(f"enc{i}_" for i in range(levels))
    for layer in model.layers:
        if layer.name.startswith(prefixes):
            layer.trainable = False
