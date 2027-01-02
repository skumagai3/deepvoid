"""3D U-Net for voxel-wise classification."""

from __future__ import annotations

import keras
from keras import layers, ops

from .film import FiLM, LastChannels, LineOfSightEmbedding, SpacingEmbedding


def _conv_block(x, filters: int, batch_norm: bool, bn_momentum: float, name: str,
                embedding=None, residual: bool = False):
    """Two 3x3x3 convolutions, each followed by batch normalization, FiLM (if
    conditioned) and ReLU.

    With ``residual``, the block's input is also carried around the two
    convolutions and added before the last ReLU (He et al. 2016, "Deep
    residual learning", post-activation form). The input has a different
    number of channels from the output in every block of this U-Net, so the
    shortcut is always a 1x1x1 convolution with batch normalization (their
    "projection shortcut"), never the identity. FiLM acts on the main path
    only. Layers ``{name}_short_conv``, ``{name}_short_bn`` and
    ``{name}_add``; the other layer names are the same with or without it.
    """
    block_input = x
    for i in (1, 2):
        x = layers.Conv3D(filters, 3, padding="same", use_bias=not batch_norm,
                          name=f"{name}_conv{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(momentum=bn_momentum, name=f"{name}_bn{i}")(x)
        if embedding is not None:
            x = FiLM(filters, name=f"{name}_film{i}")([x, embedding])
        if i == 2 and residual:
            s = layers.Conv3D(filters, 1, use_bias=not batch_norm, name=f"{name}_short_conv")(block_input)
            if batch_norm:
                s = layers.BatchNormalization(momentum=bn_momentum, name=f"{name}_short_bn")(s)
            x = layers.Add(name=f"{name}_add")([x, s])
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return x


def upsample2_linear(x, axes=(1, 2, 3), xp=None):
    """Double a (batch, n1, n2, n3, c) grid along ``axes`` by linear interpolation
    (trilinear for the three spatial axes).

    Cell centers are kept in place: output cells 2i and 2i + 1 lie a quarter
    cell either side of input cell i, so they get 0.75 of cell i and 0.25 of
    its neighbour on that side; at the edges the edge cell is repeated. This
    is the same as PyTorch's ``interpolate(scale_factor=2, mode="trilinear",
    align_corners=False)``. ``xp``: the array module, ``keras.ops`` by
    default (``numpy`` works too).
    """
    xp = ops if xp is None else xp
    for axis in axes:
        def part(a, b):
            idx = [slice(None)] * 5
            idx[axis] = slice(a, b)
            return x[tuple(idx)]
        before = xp.concatenate([part(0, 1), part(0, -1)], axis=axis)      # cell i - 1, edge repeated
        after = xp.concatenate([part(1, None), part(-1, None)], axis=axis)  # cell i + 1, edge repeated
        pair = xp.stack([0.75 * x + 0.25 * before, 0.75 * x + 0.25 * after], axis=axis + 1)
        shape = xp.shape(x)
        x = xp.reshape(pair, tuple(shape[:axis]) + (-1,) + tuple(shape[axis + 1:]))
    return x


@keras.saving.register_keras_serializable(package="deepvoid")
class GateApply(layers.Layer):
    """Scale skip features by attention coefficients computed on a grid half as fine.

    Inputs ``[x, alpha]``: x of shape (batch, n1, n2, n3, c) and alpha of
    shape (batch, n1/2, n2/2, n3/2, 1). alpha is brought to x's grid by
    :func:`upsample2_linear` and multiplies every channel of x.
    """

    def call(self, inputs):
        x, alpha = inputs
        return x * ops.cast(upsample2_linear(alpha), x.dtype)

    def compute_output_shape(self, input_shape):
        return input_shape[0]


@keras.saving.register_keras_serializable(package="deepvoid")
class MemoryNorm(layers.Layer):
    """The double normalization of external attention (Guo et al. 2022, eqs. 9 to 11).

    Input of shape (batch, n1, n2, n3, S): the similarity of every position
    to each of S memory rows. A softmax over all positions of the crop for
    each memory row, then, at each position, division by the sum over the S
    rows. Computed in float32.
    """

    def call(self, a):
        dtype = a.dtype
        a = ops.cast(a, "float32")
        a = ops.exp(a - ops.max(a, axis=(1, 2, 3), keepdims=True))
        a = a / ops.sum(a, axis=(1, 2, 3), keepdims=True)
        a = a / (1e-9 + ops.sum(a, axis=-1, keepdims=True))
        return ops.cast(a, dtype)


def _external_attention(x, memory: int, batch_norm: bool, bn_momentum: float, name: str):
    """External attention (Guo et al. 2022), as in their EANet code, in 3D.

    A 1x1x1 convolution, then the similarity of every position to ``memory``
    learned rows (a dense layer without bias, M_k), :class:`MemoryNorm`, a
    dense layer without bias back to the channels (M_v), a 1x1x1 convolution
    without bias and batch normalization, added to the input, then ReLU.
    The memory rows are shared by all crops and all training examples. The
    softmax runs over every position of the crop, so the output at a voxel
    depends on the whole crop. The last batch normalization's scale starts at
    zero (with ``batch_norm`` off, the last convolution's kernel does), so the
    block starts as ReLU of its input; after the bottleneck block's own ReLU
    that's the identity. Layers ``{name}_in``, ``_keys``, ``_norm``,
    ``_values``, ``_out``, ``_bn``, ``_add`` and ``_relu``.
    """
    channels = x.shape[-1]
    y = layers.Conv3D(channels, 1, name=f"{name}_in")(x)
    y = layers.Dense(memory, use_bias=False, name=f"{name}_keys")(y)
    y = MemoryNorm(name=f"{name}_norm")(y)
    y = layers.Dense(channels, use_bias=False, name=f"{name}_values")(y)
    if batch_norm:
        y = layers.Conv3D(channels, 1, use_bias=False, name=f"{name}_out")(y)
        y = layers.BatchNormalization(momentum=bn_momentum, gamma_initializer="zeros", name=f"{name}_bn")(y)
    else:
        y = layers.Conv3D(channels, 1, use_bias=False, kernel_initializer="zeros", name=f"{name}_out")(y)
    y = layers.Add(name=f"{name}_add")([x, y])
    return layers.ReLU(name=f"{name}_relu")(y)


def _attention_gate(x, g, batch_norm: bool, bn_momentum: float, name: str,
                    gates_per_skip: int = 1, output_transform: bool = False):
    """An additive attention gate on a skip connection (Oktay et al. 2018).

    ``x``: the skip features (c channels); ``g``: the gating signal, the
    decoder features on the grid twice as coarse. Then

        alpha = sigmoid(psi(ReLU(W_x x + W_g g + b_g)) + b_psi)

    where W_x is a 2x2x2 convolution with stride 2 and no bias, bringing x to
    g's grid, W_g a 1x1x1 convolution to c channels, and psi a 1x1x1
    convolution to one channel. alpha is one number per voxel, computed on
    g's grid and brought to x's grid by trilinear interpolation
    (:class:`GateApply`); the gate returns alpha times x. psi starts at zero,
    so alpha starts at 0.5 everywhere: every voxel is passed equally.

    The paper's reference code (github.com/ozan-oktay/Attention-Gated-Networks)
    adds two things, used here with ``output_transform`` and
    ``gates_per_skip=2``: a 1x1x1 convolution and batch normalization on
    alpha x, and several gates on the same skip whose outputs are joined and
    brought back to c channels by a 1x1x1 convolution, batch normalization and
    ReLU. Layers ``{name}_theta``, ``_phi``, ``_add``, ``_relu``, ``_psi``,
    ``_alpha`` (the coefficients), ``_apply``, with a letter after ``name``
    for each gate when there are several.
    """
    c = x.shape[-1]
    outs = []
    for k in range(gates_per_skip):
        n = name if gates_per_skip == 1 else f"{name}{'abcdefgh'[k]}"
        theta = layers.Conv3D(c, 2, strides=2, use_bias=False, name=f"{n}_theta")(x)
        phi = layers.Conv3D(c, 1, name=f"{n}_phi")(g)
        a = layers.Add(name=f"{n}_add")([theta, phi])
        a = layers.Activation("relu", name=f"{n}_relu")(a)
        q = layers.Conv3D(1, 1, kernel_initializer="zeros", bias_initializer="zeros", name=f"{n}_psi")(a)
        alpha = layers.Activation("sigmoid", name=f"{n}_alpha")(q)
        y = GateApply(name=f"{n}_apply")([x, alpha])
        if output_transform:
            y = layers.Conv3D(c, 1, use_bias=not batch_norm, name=f"{n}_out_conv")(y)
            if batch_norm:
                y = layers.BatchNormalization(momentum=bn_momentum, name=f"{n}_out_bn")(y)
        outs.append(y)
    if gates_per_skip == 1:
        return outs[0]
    y = layers.Concatenate(name=f"{name}_concat")(outs)
    y = layers.Conv3D(c, 1, use_bias=not batch_norm, name=f"{name}_combine_conv")(y)
    if batch_norm:
        y = layers.BatchNormalization(momentum=bn_momentum, name=f"{name}_combine_bn")(y)
    return layers.Activation("relu", name=f"{name}_combine_relu")(y)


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
           residual: bool = False, attention_gates: dict | None = None,
           bottleneck_attention: dict | None = None, external_attention: dict | None = None,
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

    With ``residual``, every convolution block (encoder, bottleneck and
    decoder) gets a shortcut around its two convolutions (see
    :func:`_conv_block`).

    With ``attention_gates`` (``{"levels": [1, 2], "gates_per_skip": 1,
    "output_transform": False}``), the skip connection at each listed level
    passes through an attention gate before it is joined to the upsampled
    decoder features (:func:`_attention_gate`, layers ``gate{level}_...``).
    The gating signal is the decoder features about to be upsampled to that
    level: the bottleneck output for the coarsest skip, the ``dec{level+1}``
    output for the others. Skip levels run from 0 (full resolution) to
    depth - 2.

    With ``bottleneck_attention`` (``{"blocks": 1, "heads": 4, "mlp_ratio": 4}``),
    transformer blocks (``models.unetr.TransformerBlock``, layers
    ``bottom_attn1`` ...) follow the bottleneck's convolution block, letting
    every bottleneck cell of the crop mix with every other. There is no
    position embedding. Each block starts as the identity (its attention
    output and last dense layer start at zero), so the untrained model
    computes the same as the plain U-Net.

    With ``external_attention`` (``{"memory": 64}``), an external attention
    block (:func:`_external_attention`, layers ``bottom_ea_...``) follows the
    bottleneck (after any transformer blocks). It also starts as the identity.

    With none of these four, the layers and their names are exactly those
    of the plain U-Net, so models saved before they existed load unchanged.
    """
    inputs = keras.Input(shape=(None, None, None, in_channels), name="density")
    emb = None
    model_inputs = inputs
    if conditioning is not None:
        spacing = keras.Input(shape=(None, None, None, 1), name="spacing")
        emb = SpacingEmbedding(**conditioning, name="spacing_embedding")(spacing)
        model_inputs = {"density": inputs, "spacing": spacing}
    block = dict(batch_norm=batch_norm, bn_momentum=bn_momentum, embedding=emb, residual=residual)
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
    if bottleneck_attention:
        from .unetr import TransformerBlock
        for i in range(1, bottleneck_attention["blocks"] + 1):
            x = TransformerBlock(base_filters * 2 ** (depth - 1), bottleneck_attention["heads"],
                                 bottleneck_attention["mlp_ratio"], zero_start=True, name=f"bottom_attn{i}")(x)
    if external_attention:
        x = _external_attention(x, external_attention["memory"], batch_norm, bn_momentum, name="bottom_ea")
    if strip_pool:
        x = _strip_context(x, strip_pool["axes"], strip_pool["length"], name="bottom")
    if dropout:
        x = layers.Dropout(dropout, name="bottom_dropout")(x)
    coarse = {depth - 1: x}

    gated = set(attention_gates["levels"]) if attention_gates else set()
    if gated - set(range(depth - 1)):
        raise ValueError(f"attention_gates levels must be skip levels 0 to {depth - 2}")
    for level in reversed(range(depth - 1)):
        skip = skips[level]
        if level in gated:
            skip = _attention_gate(skip, x, batch_norm, bn_momentum, name=f"gate{level}",
                                   gates_per_skip=attention_gates.get("gates_per_skip", 1),
                                   output_transform=attention_gates.get("output_transform", False))
        x = layers.Conv3DTranspose(base_filters * 2 ** level, 2, strides=2,
                                   name=f"dec{level}_up")(x)
        x = layers.Concatenate(name=f"dec{level}_concat")([x, skip])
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
