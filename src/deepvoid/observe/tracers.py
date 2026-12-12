"""Tracer selection."""

from __future__ import annotations

import numpy as np

from ..sources import Tracers


def select_by_spacing(tracers: Tracers, spacing: float, rank: np.ndarray | None = None,
                      keep: np.ndarray | None = None, rank_name: str | None = None,
                      return_index: bool = False, flag: np.ndarray | None = None):
    """Keep the top-ranked tracers so that the mean separation is ``spacing``.

    The number kept is N = (box_size / spacing)^3, the convention used in the
    DeepVoid papers (lambda = n^(-1/3)).

    By default the ranking is by ``tracers.mass`` (the most massive kept), as
    in every sample made before December 2026. Two optional arguments change
    the selection:

    ``rank``
        One value per tracer; the largest are kept. For a luminosity
        selection pass minus the absolute magnitude (brightest first).
        ``rank_name`` names it in ``meta["selection"]``.
    ``keep``
        Boolean, one per tracer: only tracers with ``True`` can be selected,
        and N is then counted among them. Used for TNG's ``SubhaloFlag``
        and to drop subhalos without stars.
    ``flag``
        TNG's ``SubhaloFlag``, one per tracer. When given, only tracers with
        flag 1 can be selected (the TNG team's default; Nelson et al. 2019),
        combined with ``keep``, and ``meta["flag"]`` records it. Every galaxy
        sample from December 2026 on passes it; sample names do not mention
        it. Same as ``keep=flag == 1``.

    With none of ``rank``, ``keep``, ``flag`` the result is exactly the original top-mass
    selection (same code path), so existing grids rebuild identically.
    The masses of the kept tracers are returned unchanged whatever the
    ranking; gridding weights are a separate choice.

    Returns the selected tracers (and their indices into ``tracers`` if
    ``return_index``, to compare two selections of the same catalog).
    """
    n_keep = round((tracers.box_size / spacing) ** 3)
    if flag is not None:
        flag = np.asarray(flag)
        if flag.shape != (len(tracers),):
            raise ValueError(f"flag has shape {flag.shape}, expected ({len(tracers)},)")
        keep = flag == 1 if keep is None else np.asarray(keep, dtype=bool) & (flag == 1)
    if rank is None and keep is None:
        if tracers.mass is None:
            raise ValueError("selection by spacing needs tracer masses")
        if n_keep > len(tracers):
            raise ValueError(f"spacing {spacing} needs {n_keep} tracers, only {len(tracers)} exist")
        keep_idx = np.argsort(tracers.mass)[-n_keep:]
        out = tracers.subset(keep_idx)
        out.meta["spacing"] = spacing
        out.meta["selection"] = "top mass"
        return (out, keep_idx) if return_index else out

    if rank is None:
        if tracers.mass is None:
            raise ValueError("selection by spacing needs tracer masses or a rank")
        rank, rank_name = tracers.mass, "mass"
    rank = np.asarray(rank, dtype=np.float64)
    if rank.shape != (len(tracers),):
        raise ValueError(f"rank has shape {rank.shape}, expected ({len(tracers)},)")
    if keep is None:
        candidates = np.arange(len(tracers))
    else:
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (len(tracers),):
            raise ValueError(f"keep has shape {keep.shape}, expected ({len(tracers)},)")
        candidates = np.flatnonzero(keep)
    if not np.all(np.isfinite(rank[candidates])):
        raise ValueError("rank must be finite for every tracer that can be selected "
                         "(exclude the others with keep)")
    if n_keep > len(candidates):
        raise ValueError(f"spacing {spacing} needs {n_keep} tracers, only {len(candidates)} can be selected")
    order = np.argsort(rank[candidates], kind="stable")
    keep_idx = candidates[order[-n_keep:]]
    out = tracers.subset(keep_idx)
    out.meta["spacing"] = spacing
    out.meta["selection"] = f"top {rank_name or 'rank'}"
    out.meta["selection_pool"] = int(len(candidates))
    out.meta["selection_threshold"] = float(rank[keep_idx].min())
    if flag is not None:
        out.meta["flag"] = "SubhaloFlag == 1"
    return (out, keep_idx) if return_index else out
