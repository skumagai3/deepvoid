"""Training batches drawn straight from whole volumes held on the GPU.

Nothing is pre-cut into patches. Crop origins are drawn so every crop lies
inside the training slab, the crops are gathered in a single GPU call, and
the whole batch gets one of the 48 symmetries of a cube. A 512^3 volume in
float16 is about 0.27 GB, so the data never has to leave the GPU.

With several inputs, each crop in a batch comes from its own randomly chosen
input, with the probabilities set by ``curriculum.py`` (equal by default).
Mixing inputs within a batch matters for batch normalization: if every batch
came from a single input, the batch statistics used in training would
differ from the running averages used at inference, which mix all inputs.
(The first mixed-spacing subhalo run trained well and validated badly for
exactly this reason.) When ``spacings`` are given, each batch is a dict with
the density crops and the tracer spacing of each crop's input, for a model
conditioned on spacing.

Randomness is stateless: batch ``i`` of epoch ``e`` always uses the same
crops for a given seed, which makes resumed runs see the same data they
would have seen without the interruption.

Requires TensorFlow.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras

from .curriculum import input_probabilities
from .geometry import observer_outside
from .split import AXIS_ORDERS, Region, Subcubes

# Axis orders for the 6 permutations of (x, y, z); with the 8 sign flips
# these give the 48 symmetries of a cube.
PERMUTATIONS = tf.constant(AXIS_ORDERS, dtype=tf.int32)
Z_PERMUTATIONS = tf.constant([0, 5], dtype=tf.int32)   # indices of the two that keep z


class CropSampler(keras.utils.PyDataset):
    """Random crops for ``model.fit``.

    Parameters
    ----------
    inputs, labels:
        One normalized input array, (n, n, n) or (n, n, n, channels), and one
        integer label array, (n, n, n), per volume. Several inputs may share
        a label array.
    region:
        The slab or wedge (``split.py``) crops are drawn from; they never
        leave it. Or ``Subcubes``: each crop lies inside one subcube and the
        batch is turned to an orientation allowed for all its subcubes, every
        allowed (subcube, orientation) pair being equally likely. ``rotate`` is
        then ignored: validation crops are turned to validation orientations.
    crop, batch_size, steps_per_epoch:
        Crop side in cells, crops per batch, batches per epoch.
    rotate:
        ``True``: apply one of the 48 symmetries of a cube to each batch.
        ``"z"``: only the 16 that keep the z axis as z (swapping x and y,
        and flipping any axis), for redshift-space inputs whose line of sight
        is z. ``False``: none.
    seed:
        Base seed; with the epoch and batch index it fixes every batch.
    spacings:
        Tracer spacing of each input (h^-1 Mpc). If given, batches are
        ``({"density": x, "spacing": s}, y)`` with s of shape (batch, 1, 1, 1, 1).
    curriculum:
        Sampling weights over epochs, see :func:`input_probabilities`.
    label_copies:
        For a model with several outputs (deep supervision), the labels are
        returned this many times as a tuple, one per output; each output's
        loss coarsens them as needed.
    soft:
        A teacher's class scores on the same grid, (n, n, n, classes), for
        distillation. The targets are then float32 (batch, c, c, c,
        1 + classes): the label, then the teacher's scores, cut from the same
        place and turned the same way (see ``losses.DistillLoss``). The
        crops drawn are the same as without it.
    line_of_sight:
        For inputs seen by one observer with a radial line of sight
        (``observe.radial_view``): ``{"n", "box_size", "observer", "r_mean",
        "r_std", "distance"}``. Four channels are appended to every crop, computed
        from the crop's place in the box (see ``geometry.py``): the unit vector
        from the observer and the standardized distance (three, without the
        distance, with ``"distance": False``). Under a rotation or flip the
        unit vector's components are permuted and sign-flipped with the crop,
        so it still points along the crop's own lines of sight. Every input
        shares the observer (an input's own frame; a shifted view has its own
        shifted labels).
    thin_wall:
        ``{"weight": w, "thickness_cells": T, "classes": [ids]}``: each batch is
        ``(x, y, sample_weight)`` with sample_weight (batch, c, c, c) equal to
        w at thin voxels of the labels (``thin.thin_structure``, computed once
        on each whole label array, periodic) and 1 elsewhere, cut and turned
        with the labels. Keras multiplies each voxel's loss by it. Not with
        ``soft`` or ``label_copies`` > 1.
    distance:
        For a model with a distance output: one signed distance array per label
        array (``voids.signed_distance``, h^-1 Mpc; same order as ``labels``),
        cut and turned with the labels. The targets are then a pair
        ``(y, d)`` with d float32 (batch, c, c, c, 1), and with ``thin_wall``
        the weights a pair ``(w, 1)``: the thin-wall weights act on the class
        loss only. Not with ``soft`` or ``label_copies`` > 1.
    eigenvalues:
        For a model with an eigenvalue output: one (n, n, n, 3) array per label
        array with arcsinh of the tidal eigenvalues (same order as ``labels``),
        cut and turned with the labels (eigenvalues are scalars). The targets
        are then a pair ``(y, e)`` with e float32 (batch, c, c, c, 3), and with
        ``thin_wall`` the weights ``(w, 1)``. Not with ``distance``,
        ``instances``, ``soft`` or ``label_copies`` > 1.
    instances:
        For a model with center and offset outputs: one packed target array
        per label array (``instances.target_stack``: (n, n, n, 5) with the
        center heatmap, the offset to the core's center along x, y, z in
        h^-1 Mpc, and the mask of voxels with an offset target; same order as
        ``labels``), cut and turned with the labels. Under a rotation or flip
        the offset components are permuted and sign-flipped with the crop,
        as the line-of-sight vector is. The targets are then a triple
        ``(y, c, o)`` with c float32 (batch, c, c, c, 1), the heatmap, and o
        float32 (batch, c, c, c, 4), the offsets and the mask; with
        ``thin_wall`` the weights are ``(w, 1, 1)``. For flow targets
        (``instance_head="flow"``, channel 0 the distance to structure, channels
        1-3 the flow) the targets are a pair ``(y, o)`` with o the flow and the
        mask, and the weights ``(w, 1)``. Not with ``distance``, ``soft`` or
        ``label_copies`` > 1.
    instance_head:
        ``"offset"`` (default) or ``"flow"``: the kind of ``instances`` targets.
    shifts:
        With a wedge, each input's ``grid_shift_cells`` (catalog): the wedge
        is rolled with that input's labels. Slabs are not shifted along the
        split axis (``config.check_line_of_sight``), so they ignore it.
    data_device:
        Where the stacked inputs and labels are kept: "gpu" (crops are cut
        on the GPU, fastest), "cpu" (kept in ordinary memory; each batch's
        crops are cut there and only they go to the GPU, for data that would
        crowd the model out of GPU memory), or "auto" (default): the GPU if
        the stack takes at most ``AUTO_GPU_SHARE`` of the GPU's memory. The
        batches are the same either way (stateless random numbers).
    """

    def __init__(self, inputs: list[np.ndarray], labels: list[np.ndarray], region: Region,
                 crop: int = 96, batch_size: int = 8, steps_per_epoch: int = 200,
                 rotate: bool = True, seed: int = 0, spacings: list[float] | None = None,
                 curriculum: dict | None = None, label_copies: int = 1,
                 soft: np.ndarray | None = None, line_of_sight: dict | None = None,
                 shifts: list | None = None, data_device: str = "auto",
                 thin_wall: dict | None = None, distance: list[np.ndarray] | None = None,
                 instances: list[np.ndarray] | None = None, instance_head: str = "offset",
                 eigenvalues: list[np.ndarray] | None = None, **kwargs):
        super().__init__(**kwargs)
        if len(inputs) != len(labels):
            raise ValueError("need one label array per input array")
        if spacings is not None and len(spacings) != len(inputs):
            raise ValueError("need one spacing per input array")
        self.spacings, self.curriculum = spacings, curriculum
        self.label_copies = label_copies
        self.n_inputs = len(inputs)
        if thin_wall is not None and (soft is not None or label_copies > 1):
            raise ValueError("thin_wall weights do not work with teacher scores or several outputs")
        if distance is not None and (soft is not None or label_copies > 1):
            raise ValueError("a distance target does not work with teacher scores or deep supervision")
        if distance is not None and len(distance) != len(labels):
            raise ValueError("need one distance array per label array")
        if instances is not None and (soft is not None or label_copies > 1 or distance is not None):
            raise ValueError("instance targets do not work with teacher scores, deep supervision "
                             "or a distance target")
        if instances is not None and len(instances) != len(labels):
            raise ValueError("need one instance target array per label array")
        if eigenvalues is not None:
            if soft is not None or label_copies > 1 or distance is not None or instances is not None:
                raise ValueError("an eigenvalue target does not work with teacher scores, deep supervision, "
                                 "a distance target or instance targets")
            if len(eigenvalues) != len(labels):
                raise ValueError("need one eigenvalue array per label array")
        if instance_head not in ("offset", "flow"):
            raise ValueError("instance_head must be 'offset' or 'flow'")
        self.instance_head = instance_head
        self.device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
        # float16 inputs, uint8 labels and thin-structure tags (each distinct label
        # array once), float16 teacher scores
        n_label_arrays = len({id(a) for a in labels}) * (2 if thin_wall is not None else 1)
        stack_bytes = (sum(int(np.prod(np.shape(a))) * 2 for a in inputs)
                       + n_label_arrays * int(np.prod(np.shape(labels[0])))
                       + (len({id(a) for a in labels}) * 2 * int(np.prod(np.shape(labels[0])))
                          if distance is not None else 0)
                       + (len({id(a) for a in labels}) * 10 * int(np.prod(np.shape(labels[0])))
                          if instances is not None else 0)
                       + (len({id(a) for a in labels}) * 6 * int(np.prod(np.shape(labels[0])))
                          if eigenvalues is not None else 0)
                       + (int(np.prod(np.shape(soft))) * 2 if soft is not None else 0))
        self.data_device = resolve_data_device(data_device, stack_bytes, self.device)
        # All inputs stacked into one (inputs, n, n, n) tensor so a batch can mix
        # them. Inputs often share one label array, so labels are stacked once
        # per distinct array and each input points at its labels.
        label_ids = list(dict.fromkeys(id(a) for a in labels))
        by_id = {id(a): a for a in labels}
        self.thin_weight, self.thin_share = None, None
        tags = None
        if thin_wall is not None:
            from .thin import thin_structure
            tags = [thin_structure(np.asarray(by_id[i]), thin_wall["thickness_cells"],
                                   thin_wall["classes"]).astype(np.uint8) for i in label_ids]
            first = np.asarray(by_id[label_ids[0]])
            # share of each chosen class's voxels tagged, whole first label array
            self.thin_share = {int(c): float(tags[0][first == c].mean()) if (first == c).any()
                               else float("nan") for c in thin_wall["classes"]}
            self.thin_weight = float(thin_wall["weight"])
        with tf.device(self.data_device):
            self.x = tf.identity(tf.constant(np.stack([_with_channels(np.asarray(a, np.float16))
                                                       for a in inputs])))
            self.y = tf.identity(tf.constant(np.stack([np.asarray(by_id[i], np.uint8)
                                                       for i in label_ids])))
            self.thin = None if tags is None else tf.identity(tf.constant(np.stack(tags)))
            self.dist = None
            if distance is not None:
                first_of = {}
                for a, d in zip(labels, distance):
                    if np.shape(d) != np.shape(a):
                        raise ValueError(f"distance {np.shape(d)} does not match labels {np.shape(a)}")
                    first_of.setdefault(id(a), d)
                self.dist = tf.identity(tf.constant(np.stack([np.asarray(first_of[i], np.float16)
                                                              for i in label_ids])))
            self.eig = None
            if eigenvalues is not None:
                first_of = {}
                for a, e in zip(labels, eigenvalues):
                    if np.shape(e) != np.shape(a) + (3,):
                        raise ValueError(f"eigenvalues {np.shape(e)} do not match labels {np.shape(a)} "
                                         "(need (n, n, n, 3))")
                    first_of.setdefault(id(a), e)
                self.eig = tf.identity(tf.constant(np.stack([np.asarray(first_of[i], np.float16)
                                                             for i in label_ids])))
            self.inst = None
            if instances is not None:
                first_of = {}
                for a, t in zip(labels, instances):
                    if np.shape(t) != np.shape(a) + (5,):
                        raise ValueError(f"instance targets {np.shape(t)} do not match labels "
                                         f"{np.shape(a)} (need (n, n, n, 5))")
                    first_of.setdefault(id(a), t)
                self.inst = tf.identity(tf.constant(np.stack([np.asarray(first_of[i], np.float16)
                                                              for i in label_ids])))
            self.soft = None
            if soft is not None:
                if soft.shape[:3] != np.shape(labels[0]):
                    raise ValueError(f"teacher scores {soft.shape} do not match the labels "
                                     f"{np.shape(labels[0])}")
                self.soft = tf.identity(tf.constant(np.asarray(soft, np.float16)[None]))
        del tags
        if soft is not None and len(label_ids) != 1:
            raise ValueError("distillation needs one label array shared by all inputs")
        self.label_of = tf.constant([label_ids.index(id(a)) for a in labels], tf.int32)
        self.spacing_of = tf.constant(spacings if spacings is not None else [0.0] * len(inputs),
                                      tf.float32)
        n = inputs[0].shape[0]
        self.table, self.cubes = None, None
        if isinstance(region, Subcubes):
            shifts = shifts or [(0, 0, 0)] * len(inputs)
            if len(shifts) != len(inputs):
                raise ValueError("need one shift per input array")
            if crop > region.size or region.n != n:
                raise ValueError(f"crops of {crop} on a grid of {n} do not fit subcubes of "
                                 f"{region.size} on a grid of {region.n}")
            allowed = region.allowed()                             # (subcubes, 48)
            self.cubes = tf.constant(np.stack([region.shifted_origins(sh) for sh in shifts]), tf.int32)
            self.cube_room = region.size - crop + 1                # crop positions along a subcube
            with np.errstate(divide="ignore"):
                self.turn_logits = tf.constant(np.log(allowed.sum(0))[None], tf.float32)
                self.cube_logits = tf.constant(np.log(allowed.T.astype(np.float32)), tf.float32)
            rotate = True
        elif hasattr(region, "crop_origin_table"):
            # A wedge: (x, y) origins where the crop fits, one table per input
            # (a shifted view's wedge is rolled with its labels); any z origin.
            shifts = shifts or [(0, 0, 0)] * len(inputs)
            if len(shifts) != len(inputs):
                raise ValueError("need one shift per input array")
            tables = [region.crop_origin_table(crop, n, tuple(sh)) for sh in shifts]
            self.table = tf.constant(np.concatenate(tables), tf.int32)
            self.table_start = tf.constant(np.cumsum([0] + [len(t) for t in tables[:-1]]), tf.int32)
            self.table_count = tf.constant([len(t) for t in tables], tf.int32)
            # z origins per input: all of 0 .. n - crop, or only inside the kept z layers
            z_tables = [region.z_origins(crop, n, int(sh[2])) if hasattr(region, "z_origins")
                        else np.arange(n - crop + 1, dtype=np.int32) for sh in shifts]
            self.z_table = tf.constant(np.concatenate(z_tables), tf.int32)
            self.z_start = tf.constant(np.cumsum([0] + [len(t) for t in z_tables[:-1]]), tf.int32)
            self.z_count = tf.constant([len(t) for t in z_tables], tf.int32)
        else:
            ranges = region.crop_origins(crop, n)
            self.low = tf.constant([r.start for r in ranges], tf.int32)
            self.count = tf.constant([len(r) for r in ranges], tf.int32)
        self.crop, self.batch_size, self.steps = crop, batch_size, steps_per_epoch
        self.rotate, self.seed = rotate, seed
        self.offsets = tf.range(crop, dtype=tf.int32)
        self.los = None
        self.n_density = _with_channels(np.asarray(inputs[0][:1, :1, :1])).shape[-1]
        if line_of_sight is not None:
            los = dict(line_of_sight)
            if int(los["n"]) != n:
                raise ValueError(f"line_of_sight n ({los['n']}) differs from the input grid ({n})")
            if observer_outside(los.get("observer", (0, 0, 0)), float(los["box_size"])):
                raise ValueError("an observer outside the box is for scoring only: the training "
                                 "crops' line-of-sight channels wrap positions around the box")
            self.los = {"cell": float(los["box_size"]) / n, "box": float(los["box_size"]),
                        "observer": tf.constant(np.asarray(los.get("observer", (0, 0, 0)),
                                                           np.float32)),
                        "r_mean": float(los["r_mean"]), "r_std": float(los["r_std"]),
                        "distance": bool(los.get("distance", True))}
        self.set_epoch(0)

    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.log_p = self._log_p(epoch)

    def _log_p(self, epoch: int):
        p = input_probabilities(self.curriculum, self.n_inputs, epoch)
        return tf.constant(np.log(p)[None], tf.float32)

    def __getitem__(self, index):
        return self.batch_at(self.epoch * self.steps + index)

    def batch_at(self, step: int):
        """The batch of global training step ``step`` (epoch * steps per epoch + index).

        It depends on nothing else, so batches can be prepared ahead of time
        and a resumed run gets the batches it would have had.
        """
        key = tf.constant([self.seed, step], tf.int64)
        log_p = self._log_p(step // self.steps)
        with tf.device(self.data_device):         # cut the crops where the data is
            raw = self._crops(key, log_p)
        with tf.device(self.device):              # the rest where the model runs
            return self._finish(*raw)

    def batches(self, first_step: int, last_step: int):
        """Batches for global steps ``first_step`` to ``last_step - 1``, in order.

        For ``model.fit(..., steps_per_epoch=len(self))``. Keras feeds a
        generator through ``tf.data`` with ``prefetch(AUTOTUNE)``, so the next
        batches are prepared while the model trains; since each batch depends
        only on its step, prefetching across an epoch boundary or resuming
        cannot change it.
        """
        for step in range(first_step, last_step):
            yield self.batch_at(step)

    def batch(self, key):
        """One batch for a stateless random key of shape (2,), at the current epoch's mixture."""
        return self._finish(*self._crops(key, self.log_p))

    def _crops(self, key, log_p):
        """The random draws for one batch, and its crops (before any turn)."""
        keys = tf.random.experimental.stateless_split(key, num=4)
        v = tf.random.stateless_categorical(log_p, self.batch_size, keys[0],
                                            dtype=tf.int32)[0]
        u = tf.random.stateless_uniform([self.batch_size, 3], keys[1])
        g = None
        if self.cubes is not None:
            # The batch's orientation, then subcubes that may be shown in it.
            k_turn, k_cube = tf.unstack(tf.random.experimental.stateless_split(keys[2], num=2))
            g = tf.random.stateless_categorical(self.turn_logits, 1, k_turn, dtype=tf.int32)[0, 0]
            cube = tf.random.stateless_categorical(self.cube_logits[g][None], self.batch_size, k_cube,
                                                   dtype=tf.int32)[0]
            inside = tf.minimum(tf.cast(u * self.cube_room, tf.int32), self.cube_room - 1)
            origins = tf.gather_nd(self.cubes, tf.stack([v, cube], axis=1)) + inside
        elif self.table is None:
            origins = self.low + tf.cast(u * tf.cast(self.count, tf.float32), tf.int32)
        else:
            count = tf.gather(self.table_count, v)
            row = tf.gather(self.table_start, v) + tf.minimum(
                tf.cast(u[:, 0] * tf.cast(count, tf.float32), tf.int32), count - 1)
            z_count = tf.gather(self.z_count, v)
            z_row = tf.gather(self.z_start, v) + tf.minimum(
                tf.cast(u[:, 2] * tf.cast(z_count, tf.float32), tf.int32), z_count - 1)
            z = tf.gather(self.z_table, z_row)
            origins = tf.concat([tf.gather(self.table, row), z[:, None]], axis=1)
        x = _gather_crops(self.x, v, origins, self.offsets)
        y = _gather_crops(self.y, tf.gather(self.label_of, v), origins, self.offsets)
        q = (_gather_crops(self.soft, tf.zeros_like(v), origins, self.offsets)
             if self.soft is not None else None)
        tw = (_gather_crops(self.thin, tf.gather(self.label_of, v), origins, self.offsets)
              if self.thin is not None else None)
        dd = (_gather_crops(self.dist, tf.gather(self.label_of, v), origins, self.offsets)
              if self.dist is not None else None)
        if self.eig is not None:              # same slot as the distance: never both
            dd = _gather_crops(self.eig, tf.gather(self.label_of, v), origins, self.offsets)
        if self.inst is not None:
            dd = _gather_crops(self.inst, tf.gather(self.label_of, v), origins, self.offsets)
        p = flips = None
        if g is not None:                     # numbered as split.orientation_parts
            p, flips = g // 8, tf.stack([g // 4 % 2, g // 2 % 2, g % 2])
        elif self.rotate:
            if self.rotate == "z":           # permutations 0 and 5 leave axis 2 in place
                p = tf.gather(Z_PERMUTATIONS,
                              tf.random.stateless_uniform([], keys[2], 0, 2, dtype=tf.int32))
            else:
                p = tf.random.stateless_uniform([], keys[2], 0, 6, dtype=tf.int32)
            flips = tf.random.stateless_uniform([3], keys[3], 0, 2, dtype=tf.int32)
        return v, origins, x, y, q, tw, dd, p, flips

    def _finish(self, v, origins, x, y, q, tw, dd, p, flips):
        """Line-of-sight channels, the turn, types and the batch's final form."""
        if self.los is not None:
            g = _line_of_sight(origins, self.offsets, self.los["cell"], self.los["box"],
                               self.los["observer"], self.los["r_mean"], self.los["r_std"])
            if not self.los["distance"]:
                g = g[..., :3]
            x = tf.concat([x, tf.cast(g, x.dtype)], axis=-1)
        if self.rotate:
            x, y = _symmetry(x, p, flips), _symmetry(y, p, flips)
            if self.los is not None:
                x = _turn_vectors(x, p, flips, self.n_density)
            if self.soft is not None:
                q = _symmetry(q, p, flips)
            if tw is not None:
                tw = _symmetry(tw, p, flips)
            if dd is not None:
                dd = _symmetry(dd, p, flips)
                if self.inst is not None:     # offsets are vectors: channels 1-3
                    dd = _turn_vectors(dd, p, flips, 1)
        x, y = tf.cast(x, tf.float32), tf.cast(y, tf.int32)
        if self.soft is not None:
            y = tf.concat([tf.cast(y, tf.float32)[..., None], tf.cast(q, tf.float32)], axis=-1)
        if self.label_copies > 1:
            y = (y,) * self.label_copies
        if self.spacings is not None:
            s = tf.reshape(tf.gather(self.spacing_of, v), [-1, 1, 1, 1, 1])
            x = {"density": x, "spacing": s}
        if dd is not None and self.inst is not None:
            dd = tf.cast(dd, tf.float32)
            y = (y, dd[..., 1:]) if self.instance_head == "flow" else (y, dd[..., :1], dd[..., 1:])
        elif dd is not None:                  # distance (one value, given a channel axis) or eigenvalues
            dd = tf.cast(dd, tf.float32)
            y = (y, dd if self.eig is not None else dd[..., None])
        if tw is None:
            return x, y
        w = 1.0 + (self.thin_weight - 1.0) * tf.cast(tw, tf.float32)
        if dd is not None:                  # thin-wall weights on the class loss only
            w = ((w, tf.ones_like(w), tf.ones_like(w))
                 if self.inst is not None and self.instance_head == "offset" else (w, tf.ones_like(w)))
        return x, y, w


AUTO_GPU_SHARE = 0.2   # "auto": data on the GPU if it takes at most this share of its memory


def gpu_memory_bytes() -> int | None:
    """Total memory of the first GPU (nvidia-smi), or None if it cannot be read."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        return int(out.split()[0]) * 2 ** 20
    except Exception:
        return None


def resolve_data_device(choice: str, stack_bytes: int, compute_device: str,
                        total: int | None = -1) -> str:
    """The device for the stacked training data: see ``CropSampler(data_device=...)``.

    ``total`` is the GPU's memory in bytes (-1: read it; None: unknown, which
    keeps the data on the GPU as before).
    """
    if choice not in ("auto", "gpu", "cpu"):
        raise ValueError("data_device must be 'auto', 'gpu' or 'cpu'")
    if compute_device == "/CPU:0" or choice == "cpu":
        return "/CPU:0"
    if choice == "gpu":
        return compute_device
    total = gpu_memory_bytes() if total == -1 else total
    if total is None or stack_bytes <= AUTO_GPU_SHARE * total:
        return compute_device
    print(f"training data ({stack_bytes / 2 ** 30:.1f} GiB) kept in ordinary memory: more than "
          f"{AUTO_GPU_SHARE:.0%} of the GPU's {total / 2 ** 30:.1f} GiB")
    return "/CPU:0"


@tf.function(reduce_retracing=True)
def _gather_crops(volumes, which, origins, offsets):
    """Crop i of side len(offsets) from volumes[which[i]] at origins[i].

    Returns (batch, c, c, c) for label volumes and (batch, c, c, c, channels)
    for input volumes. The indices are 64-bit: with 32-bit indices the GPU
    gather refuses stacks of 2^31 elements or more (e.g. eight two-channel
    512^3 inputs).
    """
    b, c = tf.shape(origins)[0], tf.shape(offsets)[0]
    shape = [b, c, c, c]
    ix = origins[:, 0, None] + offsets
    iy = origins[:, 1, None] + offsets
    iz = origins[:, 2, None] + offsets
    idx = tf.stack([
        tf.broadcast_to(which[:, None, None, None], shape),
        tf.broadcast_to(ix[:, :, None, None], shape),
        tf.broadcast_to(iy[:, None, :, None], shape),
        tf.broadcast_to(iz[:, None, None, :], shape),
    ], axis=-1)
    return tf.gather_nd(volumes, tf.cast(idx, tf.int64))


@tf.function(reduce_retracing=True)
def _symmetry(batch, p, flips):
    """Apply permutation ``PERMUTATIONS[p]`` and the given axis flips to (b, x, y, z, ...)."""
    perm = tf.concat([[0], PERMUTATIONS[p] + 1, tf.range(4, tf.rank(batch))], axis=0)
    batch = tf.transpose(batch, perm)
    axes = tf.boolean_mask(tf.constant([1, 2, 3]), tf.cast(flips, tf.bool))
    return tf.reverse(batch, axes)


@tf.function(reduce_retracing=True)
def _line_of_sight(origins, offsets, cell, box, observer, r_mean, r_std):
    """(batch, c, c, c, 4): unit vector from the observer and standardized distance.

    Same values as ``geometry.line_of_sight_channels`` (grid point i at
    i * cell, positions modulo the box measured from the observer).
    ``box`` None: no box to wrap around, for an observer with voxels on every side.
    """
    def coord(a):
        idx = tf.cast(origins[:, a, None] + offsets, tf.float32) * cell
        return idx - observer[a] if box is None else tf.math.floormod(idx - observer[a], box)
    x = coord(0)[:, :, None, None]
    y = coord(1)[:, None, :, None]
    z = coord(2)[:, None, None, :]
    shape = tf.stack([tf.shape(origins)[0], tf.shape(offsets)[0], tf.shape(offsets)[0],
                      tf.shape(offsets)[0]])
    x, y, z = (tf.broadcast_to(a, shape) for a in (x, y, z))
    r = tf.sqrt(x * x + y * y + z * z)
    inv = tf.math.divide_no_nan(tf.ones_like(r), r)
    return tf.stack([x * inv, y * inv, z * inv, (r - r_mean) / r_std], axis=-1)


@tf.function(reduce_retracing=True)
def _turn_vectors(batch, p, flips, first):
    """Turn the unit-vector channels ``first:first + 3`` with the crop.

    ``_symmetry`` moved old axis ``PERMUTATIONS[p][i]`` to axis i and then
    reversed the axes in ``flips``; a vector's components follow: component
    i becomes old component ``PERMUTATIONS[p][i]``, negated where axis i was
    reversed.
    """
    before, vec, after = batch[..., :first], batch[..., first:first + 3], batch[..., first + 3:]
    vec = tf.gather(vec, PERMUTATIONS[p], axis=-1)
    sign = tf.cast(1 - 2 * flips, vec.dtype)
    return tf.concat([before, vec * sign, after], axis=-1)


def _with_channels(a: np.ndarray) -> np.ndarray:
    return a[..., None] if a.ndim == 3 else a
