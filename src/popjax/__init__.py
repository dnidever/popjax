"""popjax: fast, differentiable synthetic stellar populations in JAX."""

__version__ = "0.0.1"

from .eep import QUANTITIES, PARSEC_SEGMENTS, iso_to_eep, build_eep_grid_parsec  # noqa: F401
from .isogrid import EEPGrid  # noqa: F401
from .bc import BCTable  # noqa: F401
from .tracks import TrackSet, make_isochrones, build_eep_grid_tracks  # noqa: F401
