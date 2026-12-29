"""popjax: fast, differentiable synthetic stellar populations in JAX."""

__version__ = "0.0.1"

from .eep import QUANTITIES, PARSEC_SEGMENTS, PARSEC_HB_SEGMENTS, iso_to_eep, build_eep_grid_parsec  # noqa: F401
from .isogrid import EEPGrid  # noqa: F401
from .bc import BCTable  # noqa: F401
from .tracks import TrackSet, make_isochrones, build_eep_grid_tracks  # noqa: F401
from .imf import PowerLawIMF, kroupa, salpeter  # noqa: F401
from .hess import HessGrid, Response, poisson_lnlike, poisson_lr  # noqa: F401
from .model import CMDModel, components_grid  # noqa: F401
from .fit import Posterior, map_fit, nuts, laplace, fisher, BasisExpansion, fast_fit, check_surrogate  # noqa: F401
