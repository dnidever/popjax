"""popjax: fast, differentiable synthetic stellar populations in JAX.

popjax builds synthetic color-magnitude diagrams (CMDs) from isochrone grids
and fits star formation histories to observed photometry.  The model is
written in JAX, so it can be compiled with ``jit`` and differentiated with
``grad``, which makes gradient-based fitting and sampling practical.

The main entry points, all importable from the top-level package, are:

Isochrones and EEP grids
    :func:`iso_to_eep`, :func:`build_eep_grid_parsec`, :class:`EEPGrid`,
    and the segment layouts ``PARSEC_SEGMENTS`` and ``PARSEC_HB_SEGMENTS``
    (``QUANTITIES`` lists the stored isochrone quantities).
Isochrones from MIST EEP tracks
    :class:`TrackSet`, :func:`make_isochrones`,
    :func:`build_eep_grid_tracks`.
Photometry
    :class:`BCTable` (bolometric corrections).
Initial mass function
    :class:`PowerLawIMF`, :func:`kroupa`, :func:`salpeter`.
Hess diagrams and likelihoods
    :class:`HessGrid`, :class:`Response`, :func:`poisson_lnlike`,
    :func:`poisson_lr`.
Artificial-star tests
    :class:`ArtificialStars` (completeness and error kernels from ASTs or
    crowding files).
CMD model
    :class:`CMDModel`, :func:`components_grid`.
Milky Way foreground
    :class:`MilkyWayModel`, :func:`galaxy_template`, :func:`radec_to_lb`.
Fitting
    :class:`Posterior`, :func:`map_fit`, :func:`nuts`, :func:`laplace`,
    :func:`fisher`, :class:`BasisExpansion`, :func:`fast_fit`,
    :func:`check_surrogate`.
"""

__version__ = "0.0.1"

from .eep import QUANTITIES, PARSEC_SEGMENTS, PARSEC_HB_SEGMENTS, iso_to_eep, build_eep_grid_parsec  # noqa: F401
from .isogrid import EEPGrid  # noqa: F401
from .bc import BCTable  # noqa: F401
from .tracks import TrackSet, make_isochrones, build_eep_grid_tracks  # noqa: F401
from .imf import PowerLawIMF, kroupa, salpeter  # noqa: F401
from .hess import HessGrid, Response, poisson_lnlike, poisson_lr  # noqa: F401
from .artstars import ArtificialStars  # noqa: F401
from .model import CMDModel, components_grid  # noqa: F401
from .milkyway import MilkyWayModel, galaxy_template, radec_to_lb  # noqa: F401
from .fit import Posterior, map_fit, nuts, laplace, fisher, BasisExpansion, fast_fit, check_surrogate  # noqa: F401
