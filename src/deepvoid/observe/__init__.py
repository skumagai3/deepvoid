"""Observational effects, applied to tracers before they are gridded.

Each function takes a :class:`~deepvoid.sources.Tracers` and returns a new
one, recording what it did in ``meta``. Effects compose in any order the
science calls for, for example::

    t = select_by_spacing(subhalos, spacing=7.0)
    t = to_redshift_space(t, axis=2)
    density = cic(t, n=512)

Labels are always computed from the true real-space matter field, so a model
trained on these inputs learns to recover the underlying structure.
"""

from .rsd import (diagonal_observer, los_to_z, outside_view, radial_view, to_redshift_space,
                  to_redshift_space_radial)
from .survey import CornerSurvey, VolumeLimitedSpec, top_ranked, volume_limited
from .tracers import select_by_spacing

__all__ = ["CornerSurvey", "VolumeLimitedSpec", "diagonal_observer", "los_to_z", "outside_view",
           "radial_view", "select_by_spacing", "to_redshift_space", "to_redshift_space_radial",
           "top_ranked", "volume_limited"]
