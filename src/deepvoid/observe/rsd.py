"""Redshift-space distortions.

Two versions:

- :func:`to_redshift_space`: the plane-parallel (distant-observer) limit,
  every tracer moved along one box axis. For periodic boxes.
- :func:`to_redshift_space_radial`: each tracer moved along its own line of
  sight from an observer. For survey geometry (every survey-shaped analysis
  in project doc 12 uses this).
"""

from __future__ import annotations

import numpy as np

from ..geometry import observer_outside
from ..sources import Cosmology, Tracers
from .survey import C_KM_S, comoving_distance, redshift_at_distance


def to_redshift_space(tracers: Tracers, axis: int = 2,
                      cosmology: Cosmology | None = None) -> Tracers:
    """Move tracers along one axis by their peculiar velocity.

    s = x + v_los (1 + z) / H(z), with H(z) = 100 E(z) h km/s/Mpc, so
    positions stay in h^-1 Mpc. Positions wrap around the periodic box.

    ``tracers.vel`` must be the peculiar velocity in km/s. (TNG particle
    snapshots store velocities that need a factor sqrt(a); subhalo catalogs
    are already peculiar.)
    """
    if tracers.vel is None:
        raise ValueError("redshift-space distortions need tracer velocities")
    cosmology = cosmology or tracers.meta.get("cosmology")
    if cosmology is None:
        raise ValueError("pass a cosmology or set tracers.meta['cosmology']")
    z = tracers.meta.get("redshift", 0.0)

    shift = tracers.vel[:, axis] * (1 + z) / (100.0 * cosmology.hubble_e(z))
    pos = tracers.pos.copy()
    pos[:, axis] = (pos[:, axis] + shift) % tracers.box_size

    out = Tracers(pos=pos, box_size=tracers.box_size, mass=tracers.mass,
                  vel=tracers.vel, meta=dict(tracers.meta))
    out.meta["rsd"] = True
    out.meta["los_axis"] = axis
    return out


def _signed_comoving_distance(z: np.ndarray, cosmology: Cosmology) -> np.ndarray:
    """Comoving distance, continued to z < 0 as -D(-z) (a blueshift nearer than the observer)."""
    return np.sign(z) * comoving_distance(np.abs(z), cosmology)


def to_redshift_space_radial(tracers: Tracers, observer=(0.0, 0.0, 0.0),
                             cosmology: Cosmology | None = None,
                             octant_radius: float | None = None) -> Tracers:
    """Move each tracer along its own line of sight from ``observer``.

    Positions are measured from the observer modulo the box (as
    :meth:`deepvoid.observe.survey.CornerSurvey.relative`), so every tracer
    is seen in the octant x, y, z >= 0 from the observer. For a tracer at
    comoving distance r in direction r_hat with peculiar velocity v (km/s):

        z_cos = z(r),   1 + z_obs = (1 + z_cos)(1 + v . r_hat / c),
        s = D(z_obs) r_hat,

    as in Lilow et al. 2024 (2MRS); D is the comoving distance of
    :func:`~deepvoid.observe.survey.comoving_distance`. At low redshift the
    shift s - r is (1 + z) v . r_hat / H(z), the same shift as
    :func:`to_redshift_space` along the line of sight. The velocities are
    used as they are: one snapshot, no evolution with redshift. A tracer
    with z_obs < 0 (blueshifted, within a few h^-1 Mpc of the observer) is
    placed at -D(-z_obs) r_hat, i.e. behind the observer; then wrapped into
    the box, it lands far away from the observer's octant.

    Which periodic image moves. A shift along r_hat never changes a
    tracer's direction, so it cannot cross a plane through the observer;
    only the image matters. In the octant frame a tracer just across one of
    the planes x, y, z = 0 sits near the far face of the box (coordinate
    ~box), more than one box side away; moved outward it would wrap through
    the face and land next to the observer, inside the octant. With
    ``octant_radius`` set, tracers farther than it in the octant frame are
    moved along the line of sight of their nearest image instead (each
    coordinate in [-box/2, box/2)), which is where the observer sees them.
    For a corner survey of radius r_max, any value with
    r_max + max|shift| < octant_radius < box - max|shift| is exact for the
    survey; (r_max + box) / 2 leaves the most room on both sides. Without
    it (default) every tracer uses its octant image.

    Returns new tracers with positions wrapped into the box; ``meta``
    records ``rsd = "radial"``, the observer and ``octant_radius``.
    """
    if tracers.vel is None:
        raise ValueError("redshift-space distortions need tracer velocities")
    cosmology = cosmology or tracers.meta.get("cosmology")
    if cosmology is None:
        raise ValueError("pass a cosmology or set tracers.meta['cosmology']")
    observer = np.asarray(observer, dtype=float)
    box = tracers.box_size
    rel = (tracers.pos - observer) % box
    if octant_radius is not None:
        if not 0 < octant_radius <= box:
            raise ValueError("octant_radius must be in (0, box_size]")
        far = np.linalg.norm(rel, axis=1) > octant_radius
        rel[far] = (rel[far] + box / 2) % box - box / 2       # nearest image
    r = np.linalg.norm(rel, axis=1)
    rhat = np.divide(rel, r[:, None], out=np.zeros_like(rel), where=r[:, None] > 0)
    v_los = np.einsum("ij,ij->i", tracers.vel, rhat)
    z_cos = redshift_at_distance(r, cosmology)
    z_obs = (1 + z_cos) * (1 + v_los / C_KM_S) - 1
    s = _signed_comoving_distance(z_obs, cosmology)
    pos = (observer + s[:, None] * rhat) % tracers.box_size

    out = Tracers(pos=pos, box_size=tracers.box_size, mass=tracers.mass,
                  vel=tracers.vel, meta=dict(tracers.meta))
    out.meta["rsd"] = "radial"
    out.meta["observer"] = observer.tolist()
    out.meta["octant_radius"] = octant_radius
    return out


def radial_view(tracers: Tracers, shift_cells=(0, 0, 0), n: int | None = None,
                cosmology: Cosmology | None = None) -> Tracers:
    """A periodic box as seen in redshift space by an observer at its corner.

    The tracers are first moved by ``shift_cells`` (cells of an ``n``^3 grid;
    the box wraps), then every tracer is shifted along its own line of sight
    from the corner (0, 0, 0) by :func:`to_redshift_space_radial`, using its
    image in the octant x, y, z >= 0 (distances up to sqrt(3) box sides).

    Shifting the box gives the same structure a second view: each structure
    sits at a new distance and angle from the observer, which no rotation or
    flip of the unshifted view produces. The observer stays at the corner,
    so the faces where the redshift-space box is not periodic (the three
    planes through the observer, the edges of the observed volume) stay at
    the box faces, which training crops never cross. Labels must be shifted by
    the same cells to match (``np.roll`` along y and z for a y-z shift).
    """
    shift_cells = tuple(int(c) for c in shift_cells)
    if any(shift_cells):
        if n is None:
            raise ValueError("a shift in cells needs the grid size n")
        cell = tracers.box_size / n
        moved = Tracers(pos=(tracers.pos + np.asarray(shift_cells) * cell) % tracers.box_size,
                        box_size=tracers.box_size, mass=tracers.mass, vel=tracers.vel,
                        meta=dict(tracers.meta))
    else:
        moved = tracers
    out = to_redshift_space_radial(moved, (0.0, 0.0, 0.0), cosmology)
    out.meta["grid_shift_cells"] = list(shift_cells)
    return out


def outside_view(tracers: Tracers, observer, cosmology: Cosmology | None = None,
                 margin: float = 40.0) -> Tracers:
    """A periodic box as seen in redshift space by an observer outside it.

    ``observer`` (h^-1 Mpc) must lie outside the box [0, box_size)^3, e.g.
    -(d / sqrt(3)) (1, 1, 1) for an observer at distance d beyond the corner
    on the box diagonal. The observer sees one copy of the box: positions
    are measured from it without wrapping, so every tracer keeps one
    distance and direction, and the box spans distances of roughly d to
    d + sqrt(3) box sides. Each tracer is moved along its own line of sight
    as in :func:`to_redshift_space_radial` (same formula for s).

    Tracers near the box in the neighboring periodic copies (within
    ``margin`` of a face) are moved too, so material carried into the box
    across a face is kept; tracers that end outside the box are dropped. So
    the output holds about, not exactly, the input's tracers. Raises if any
    of the moved tracers shifted by ``margin`` or more (then tracers from
    beyond the margin could have landed inside). The labels are those of
    the unmoved box: no shift, no wrap.

    Returns tracers with positions in [0, box_size); ``meta`` records
    ``rsd = "radial"``, the observer, ``margin``, ``max_shift`` (largest
    |s - r|, h^-1 Mpc), ``tracers_in`` and ``tracers_out`` (moved into and
    out of the box).
    """
    if tracers.vel is None:
        raise ValueError("redshift-space distortions need tracer velocities")
    cosmology = cosmology or tracers.meta.get("cosmology")
    if cosmology is None:
        raise ValueError("pass a cosmology or set tracers.meta['cosmology']")
    box = tracers.box_size
    observer = np.asarray(observer, dtype=float)
    if not observer_outside(observer, box):
        raise ValueError(f"observer {observer.tolist()} is inside the box; use to_redshift_space_radial")
    if not 0 < margin < box / 2:
        raise ValueError("margin must be in (0, box_size / 2)")
    pos0 = np.asarray(tracers.pos, dtype=float) % box
    parts, idx = [], []
    for off in np.array(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij")).reshape(3, -1).T:
        p = pos0 + off * box
        keep = np.all((p >= -margin) & (p < box + margin), axis=1)
        parts.append(p[keep])
        idx.append(np.flatnonzero(keep))
    pos = np.concatenate(parts)
    idx = np.concatenate(idx)
    vel = tracers.vel[idx]
    rel = pos - observer
    r = np.linalg.norm(rel, axis=1)
    rhat = rel / r[:, None]                              # r > 0: the observer is outside the box
    v_los = np.einsum("ij,ij->i", vel, rhat)
    z_cos = redshift_at_distance(r, cosmology)
    z_obs = (1 + z_cos) * (1 + v_los / C_KM_S) - 1
    s = _signed_comoving_distance(z_obs, cosmology)
    max_shift = float(np.abs(s - r).max()) if len(s) else 0.0
    if max_shift >= margin:
        raise ValueError(f"a tracer moved {max_shift:.1f} h^-1 Mpc, beyond the margin of {margin}; "
                         "pass a larger margin")
    new = observer + s[:, None] * rhat
    was_in = np.all((pos >= 0) & (pos < box), axis=1)
    now_in = np.all((new >= 0) & (new < box), axis=1)
    out = Tracers(pos=new[now_in], box_size=box,
                  mass=None if tracers.mass is None else tracers.mass[idx][now_in],
                  vel=vel[now_in], meta=dict(tracers.meta))
    out.meta.update(rsd="radial", observer=observer.tolist(), margin=float(margin),
                    max_shift=max_shift, tracers_in=int((now_in & ~was_in).sum()),
                    tracers_out=int((was_in & ~now_in).sum()))
    return out


def diagonal_observer(distance: float) -> tuple[float, float, float]:
    """The observer at ``distance`` (h^-1 Mpc) from the box corner (0, 0, 0), on the diagonal outside the box."""
    c = -float(distance) / np.sqrt(3.0)
    return (c, c, c)


def los_to_z(array: np.ndarray, los_axis: int) -> np.ndarray:
    """The array with its line of sight moved to axis 2 (z), by swapping two axes.

    ``los_axis`` 2 returns the array unchanged; 0 or 1 swaps that axis with
    axis 2. Any further axes (channels) are left alone. A swap undoes itself,
    so the same call moves a prediction made in the swapped frame back to the
    original one. Returns a view; use ``np.ascontiguousarray`` for a copy.
    """
    if los_axis not in (0, 1, 2):
        raise ValueError(f"los_axis must be 0, 1 or 2, not {los_axis}")
    return array if los_axis == 2 else np.swapaxes(array, los_axis, 2)
