"""Training callbacks: weight averaging, validation scores, and run state.

Requires TensorFlow / Keras 3.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import shutil
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .evaluate import confusion_matrix, scores
from .labels import IGNORE
from .stopping import Stopper

PALETTE = np.array([[43, 108, 176], [154, 230, 180], [246, 173, 85], [197, 48, 48]],
                   dtype=np.uint8)  # void, wall, filament, halo


class EMA(keras.callbacks.Callback):
    """Exponential moving average of the model weights.

    After every step, ``shadow = d * shadow + (1 - d) * weights``, where the
    decay d ramps up to ``decay`` over the first steps so early averages are
    not dominated by the random initialization. The averaged weights are
    usually smoother and slightly better than the raw ones; they are used
    for validation and for the saved best model, while training continues on
    the raw weights.
    """

    def __init__(self, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.shadow = None
        self.step = tf.Variable(0, dtype=tf.int64, trainable=False)
        self._pending = None

    def on_train_begin(self, logs=None):
        if self.shadow is None:
            # Float weights only: this skips integer states such as RNG seeds.
            self.vars = [w for w in self.model.weights if "float" in str(w.dtype)]
            self.shadow = [tf.Variable(w, trainable=False) for w in self.vars]
            if self._pending is not None:
                self._set(self._pending)
            self._update = tf.function(self._update_fn)

    def _update_fn(self):
        self.step.assign_add(1)
        step = tf.cast(self.step, tf.float32)
        d = tf.minimum(self.decay, (1.0 + step) / (10.0 + step))
        for s, w in zip(self.shadow, self.vars):
            s.assign(d * s + (1.0 - d) * tf.cast(w, s.dtype))

    def on_train_batch_end(self, batch, logs=None):
        self._update()

    @contextlib.contextmanager
    def swapped(self):
        """Temporarily put the averaged weights into the model."""
        raw = [w.numpy() for w in self.vars]
        for s, w in zip(self.shadow, self.vars):
            w.assign(s)
        try:
            yield
        finally:
            for r, w in zip(raw, self.vars):
                w.assign(r)

    def save(self, path: Path) -> None:
        arrays = {f"w{i}": s.numpy() for i, s in enumerate(self.shadow)}
        np.savez(path, step=self.step.numpy(), **arrays)

    def load(self, path: Path) -> None:
        with np.load(path) as f:
            self.step.assign(int(f["step"]))
            self._pending = [f[f"w{i}"] for i in range(len(f.files) - 1)]

    def _set(self, arrays):
        for s, a in zip(self.shadow, arrays):
            s.assign(a)


def _colors(classes: np.ndarray) -> np.ndarray:
    """RGB image of a class slice; ignored voxels (outside a survey) gray."""
    out = PALETTE[np.where(classes == IGNORE, 0, classes)]
    out[classes == IGNORE] = 128
    return out


class Validation(keras.callbacks.Callback):
    """Scores the fixed validation crops at the end of every epoch.

    ``batches`` maps a label (one per input, e.g. ``"L10"``) to that input's
    list of (x, y) batches. Adds ``val_loss`` (unweighted cross-entropy),
    ``val_accuracy``, ``val_mcc`` (four classes), ``val_void_mcc`` (void
    against the rest), ``val_void_f1`` and ``val_halo_f1``, pooled over all
    inputs, to the epoch logs, and with more than one input also
    ``val_mcc_<label>`` and ``val_void_mcc_<label>`` for each. Writes a
    validation slice (truth above, prediction below) to TensorBoard. Uses the averaged weights when
    an :class:`EMA` is given.

    With ``distance_scale`` set (a model with a distance output, ``training.loss.distance``), the
    batches are (x, y, d) with d the true signed distance (h^-1 Mpc), the model's two outputs are
    predicted together, and the logs also get ``val_distance_mae`` (mean absolute error, h^-1 Mpc),
    ``val_distance_mae_boundary`` (the same within ``distance_scale`` of the true boundary) and
    ``val_distance_sign`` (share of voxels whose predicted sign matches the true void mask), pooled
    over all inputs, and with more than one input ``val_distance_mae_<label>`` for each.

    With ``eigenvalue_threshold`` set (a model with an eigenvalue output, ``training.loss.eigenvalues``),
    the batches are (x, y, e) with e arcsinh of the true tidal eigenvalues, and the logs also get
    ``val_eigenvalue_mae`` (mean absolute error of arcsinh of the largest eigenvalue, the one that
    decides void against wall) and ``val_eigenvalue_mcc`` (four-class MCC of the classes from counting
    the predicted eigenvalues above the threshold), pooled over all inputs, and with more than one
    input ``val_eigenvalue_mcc_<label>`` for each.

    With ``instance_head`` set (``training.loss.instances``): for ``"flow"`` the batches are
    (x, y, o) with o the true flow (unit vectors) and mask, and the logs also get ``val_flow_error``
    (mean length of predicted minus true flow over the voxels with a target) and
    ``val_flow_cosine`` (mean cosine of the angle between them), pooled over all inputs, and with
    more than one input ``val_flow_error_<label>`` for each. For ``"offset"`` the batches are
    (x, y, c, o) with c the true heatmap and o the true offsets (h^-1 Mpc) and mask, and the logs
    get ``val_offset_epe`` (end-point error: mean length of predicted minus true offset over the
    voxels with a target, h^-1 Mpc, the output times ``instance_scale``) and ``val_center_mse``
    (mean squared error of the heatmap over all voxels), and ``val_offset_epe_<label>``.
    """

    def __init__(self, batches: dict[str, list], log_dir: Path, ema: EMA | None = None,
                 predictor=None, distance_scale: float | None = None,
                 instance_scale: float | None = None, instance_head: str | None = None,
                 eigenvalue_threshold: float | None = None):
        super().__init__()
        self.batches, self.ema, self.predictor = batches, ema, predictor
        self.distance_scale = distance_scale
        self.instance_scale = instance_scale
        self.eigenvalue_cut = None if eigenvalue_threshold is None else float(np.arcsinh(eigenvalue_threshold))
        self.instance_head = instance_head
        self.writer = tf.summary.create_file_writer(str(log_dir / "validation"))

    def on_epoch_end(self, epoch, logs=None):
        total, nll, count, first, per_input = 0, 0.0, 0, None, {}
        dist = {"abs": 0.0, "n": 0, "abs_b": 0.0, "n_b": 0, "sign": 0}
        dist_in = {}
        inst = {"epe": 0.0, "n": 0, "c_se": 0.0, "c_n": 0, "cos": 0.0}
        inst_in = {}
        eig, eig_total, eig_in = {"abs": 0.0, "n": 0}, 0, {}
        with self.ema.swapped() if self.ema else contextlib.nullcontext():
            for label, batches in self.batches.items():
                cm = 0
                d_abs, d_n = 0.0, 0
                e_sum, e_n = 0.0, 0
                eig_cm = 0
                for batch in batches:
                    x, y = batch[0], np.asarray(batch[1])
                    if self.instance_head == "flow":
                        # both outputs: class scores, flow
                        p, op = self.model.predict_on_batch(x)
                        p = np.asarray(p, dtype=np.float32)
                        ot = np.asarray(batch[2], dtype=np.float32)
                        m = ot[..., 3] > 0
                        op = np.asarray(op, dtype=np.float32)[m]
                        tv = ot[..., :3][m]
                        err = np.sqrt(((op - tv) ** 2).sum(-1))
                        cos = (op * tv).sum(-1) / np.maximum(np.sqrt((op ** 2).sum(-1)), 1e-12)
                        inst["epe"] += float(err.sum()); inst["n"] += err.size
                        inst["cos"] += float(cos.sum())
                        e_sum += float(err.sum()); e_n += err.size
                    elif self.instance_head == "offset":
                        # all three outputs: class scores, heatmap, offset / scale
                        p, cp, op = self.model.predict_on_batch(x)
                        p = np.asarray(p, dtype=np.float32)
                        ct = np.asarray(batch[2], dtype=np.float32)
                        ot = np.asarray(batch[3], dtype=np.float32)
                        m = ot[..., 3] > 0
                        op = np.asarray(op, dtype=np.float32) * self.instance_scale
                        err = np.sqrt(((op - ot[..., :3]) ** 2).sum(-1))[m]
                        inst["epe"] += float(err.sum()); inst["n"] += err.size
                        e_sum += float(err.sum()); e_n += err.size
                        inst["c_se"] += float(((np.asarray(cp, np.float32)[..., 0] - ct) ** 2).sum())
                        inst["c_n"] += ct.size
                    elif self.eigenvalue_cut is not None:
                        # both outputs: class scores, arcsinh of the eigenvalues
                        p, ep = self.model.predict_on_batch(x)
                        p, ep = np.asarray(p, dtype=np.float32), np.asarray(ep, dtype=np.float32)
                        err = np.abs(ep[..., 2] - np.asarray(batch[2], dtype=np.float32)[..., 2])
                        eig["abs"] += float(err.sum()); eig["n"] += err.size
                        eig_cm = eig_cm + confusion_matrix(y, (ep > self.eigenvalue_cut).sum(-1))
                    elif self.distance_scale is not None:
                        # both outputs of the full model: class scores, distance / scale
                        p, dp = self.model.predict_on_batch(x)
                        p = np.asarray(p, dtype=np.float32)
                        dp = np.asarray(dp, dtype=np.float32)[..., 0] * self.distance_scale
                        dt = np.asarray(batch[2], dtype=np.float32)
                        err = np.abs(dp - dt)
                        near = np.abs(dt) <= self.distance_scale
                        dist["abs"] += float(err.sum()); dist["n"] += err.size
                        dist["abs_b"] += float(err[near].sum()); dist["n_b"] += int(near.sum())
                        dist["sign"] += int(((dp > 0) == (dt > 0)).sum())
                        d_abs += float(err.sum()); d_n += err.size
                    else:
                        p = np.asarray((self.predictor or self.model).predict_on_batch(x),
                                       dtype=np.float32)
                    pred = p.argmax(-1)
                    scored = y != IGNORE                 # voxels outside a survey are not scored
                    cm = cm + confusion_matrix(y, pred, mask=scored)
                    yv = np.where(scored, y, 0)
                    nll += -(np.log(np.clip(np.take_along_axis(p, yv[..., None], -1)[..., 0],
                                            1e-7, 1)) * scored).sum()
                    count += int(scored.sum())
                    if first is None:
                        first = (y[0], pred[0])
                per_input[label] = scores(cm)
                if d_n:
                    dist_in[label] = d_abs / d_n
                if self.eigenvalue_cut is not None:
                    eig_in[label] = scores(eig_cm)["mcc"]
                    eig_total = eig_total + eig_cm
                if e_n:
                    inst_in[label] = e_sum / e_n
                total = total + cm
        s = scores(total)
        if logs is not None:
            logs.update(val_loss=nll / count, val_accuracy=s["accuracy"], val_mcc=s["mcc"],
                        val_void_mcc=s["void_mcc"], val_void_f1=s["void_f1"],
                        val_halo_f1=s["halo_f1"])
            if len(per_input) > 1:
                logs.update({f"val_mcc_{k}": v["mcc"] for k, v in per_input.items()})
                logs.update({f"val_void_mcc_{k}": v["void_mcc"] for k, v in per_input.items()})
            if dist["n"]:
                logs.update(val_distance_mae=dist["abs"] / dist["n"],
                            val_distance_mae_boundary=dist["abs_b"] / max(dist["n_b"], 1),
                            val_distance_sign=dist["sign"] / dist["n"])
                if len(dist_in) > 1:
                    logs.update({f"val_distance_mae_{k}": v for k, v in dist_in.items()})
            if eig["n"]:
                logs.update(val_eigenvalue_mae=eig["abs"] / eig["n"], val_eigenvalue_mcc=scores(eig_total)["mcc"])
                if len(eig_in) > 1:
                    logs.update({f"val_eigenvalue_mcc_{k}": v for k, v in eig_in.items()})
            if self.instance_head == "flow":
                logs.update(val_flow_error=inst["epe"] / max(inst["n"], 1),
                            val_flow_cosine=inst["cos"] / max(inst["n"], 1))
                if len(inst_in) > 1:
                    logs.update({f"val_flow_error_{k}": v for k, v in inst_in.items()})
            elif self.instance_head == "offset":
                logs.update(val_offset_epe=inst["epe"] / max(inst["n"], 1),
                            val_center_mse=inst["c_se"] / max(inst["c_n"], 1))
                if len(inst_in) > 1:
                    logs.update({f"val_offset_epe_{k}": v for k, v in inst_in.items()})
        k = first[0].shape[0] // 2
        image = np.concatenate([_colors(first[0][k]), _colors(first[1][k])], axis=0)
        with self.writer.as_default():
            tf.summary.image("validation slice: truth (top), prediction (bottom)",
                             image[None], step=epoch)
        self.writer.flush()


class TimeLeft(keras.callbacks.Callback):
    """Prints the time per epoch, and the longest the run can still take, after its first three epochs.

    The first epoch of a session includes compiling, so it is left out of the
    average once there is another. Early stopping can end the run sooner.
    """

    def __init__(self, epochs: int, report: int = 3):
        super().__init__()
        self.epochs, self.report, self.times = epochs, report, []

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self.start)
        if len(self.times) <= self.report:
            used = self.times[1:] or self.times
            each = sum(used) / len(used)
            print(f"about {each / 60:.1f} min per epoch; at most {each * (self.epochs - epoch - 1) / 3600:.1f} h left "
                  f"to epoch {self.epochs}, less with early stopping", flush=True)


class RunState(keras.callbacks.Callback):
    """Checkpoints, early stopping, the CSV log and everything needed to resume.

    At the end of each epoch it

    - records the learning rate and writes the full ``log.csv`` again, so the
      copy on Google Drive is always complete;
    - saves ``best.keras`` (with averaged weights if an EMA is used) when the
      monitored score improves, and with it each model in ``also_best``
      (file name: model; e.g. the distance output of a model that has one);
    - saves ``last.keras`` (raw weights and optimizer state), the EMA weights
      and ``state.json``, which together let a stopped run continue;
    - copies the TensorBoard logs from fast local disk to the run folder;
    - stops training once the score has not improved by at least
      ``min_delta`` for ``patience`` epochs (see ``stopping.py``).
    """

    def __init__(self, out: Path, sampler, monitor: str = "val_mcc", patience: int = 15,
                 min_delta: float = 0.0, ema: EMA | None = None,
                 tb_local: Path | None = None, state: dict | None = None,
                 rows: list[dict] | None = None, best_model=None, also_best: dict | None = None):
        super().__init__()
        self.out, self.sampler, self.ema = out, sampler, ema
        self.best_model, self.also_best = best_model, also_best or {}
        self.monitor, self.tb_local = monitor, tb_local
        # lower is better for losses and for the offset and flow errors
        self.stopper = Stopper("min" if "loss" in monitor
                               or monitor.startswith(("val_offset_epe", "val_flow_error")) else "max",
                               patience, min_delta, state)
        self.rows = rows or []

    def on_epoch_begin(self, epoch, logs=None):
        self.sampler.set_epoch(epoch)

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        logs["learning_rate"] = float(keras.ops.convert_to_numpy(
            self.model.optimizer.learning_rate))
        self.rows.append({"epoch": epoch, **{k: float(v) for k, v in logs.items()}})
        self._write_log()

        value = logs[self.monitor]
        if self.stopper.update(epoch, value):
            with self.ema.swapped() if self.ema else contextlib.nullcontext():
                _atomic_save(self.best_model or self.model, self.out / "best.keras")
                for fname, m in self.also_best.items():
                    _atomic_save(m, self.out / fname)

        _atomic_save(self.model, self.out / "last.keras")
        if self.ema:
            self.ema.save(self.out / "ema.npz")
        state = {"epoch": epoch, **self.stopper.state(), "monitor": self.monitor}
        (self.out / "state.json").write_text(json.dumps(state, indent=2))
        if self.tb_local is not None:
            shutil.copytree(self.tb_local, self.out / "tensorboard", dirs_exist_ok=True)

        st = self.stopper
        print(f"epoch {epoch}: {self.monitor} {value:.4f} "
              f"(best {st.best:.4f} at epoch {st.best_epoch}; "
              f"{st.wait}/{st.patience} epochs without a gain of {st.min_delta})")
        if st.should_stop:
            print(f"stopping: {self.monitor} has not improved by {st.min_delta} "
                  f"in {st.patience} epochs")
            self.model.stop_training = True

    def _write_log(self):
        fields = list(dict.fromkeys(k for row in self.rows for k in row))
        tmp = self.out / "log.csv.tmp"
        with open(tmp, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.rows)
        os.replace(tmp, self.out / "log.csv")


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [{k: float(v) if k != "epoch" else int(float(v)) for k, v in row.items() if v}
                for row in csv.DictReader(f)]


def _atomic_save(model, path: Path) -> None:
    tmp = path.with_name(path.stem + ".tmp.keras")
    model.save(tmp)
    os.replace(tmp, path)
