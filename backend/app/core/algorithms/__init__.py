"""Image processing algorithms.

New algorithms should:
1. Subclass BaseAlgorithm
2. Register via @register_algorithm
3. Expose parameters through ParameterDefinition
"""

from app.core.algorithms.base import BaseAlgorithm, ParameterDefinition, ParameterType
from app.core.algorithms.registry import AlgorithmRegistry, get_registry, register_algorithm

# Import concrete algorithms so they self-register on package load.
from app.core.algorithms import builtin_models as _builtin_models  # noqa: F401
from app.core.algorithms import color as _color  # noqa: F401
from app.core.algorithms import contrast as _contrast  # noqa: F401
from app.core.algorithms import detection as _detection  # noqa: F401
from app.core.algorithms import edge as _edge  # noqa: F401
from app.core.algorithms import morphology as _morphology  # noqa: F401
from app.core.algorithms import noise as _noise  # noqa: F401
from app.core.algorithms import ocr_ops as _ocr_ops  # noqa: F401
from app.core.algorithms import restoration as _restoration  # noqa: F401
from app.core.algorithms import segmentation as _segmentation  # noqa: F401
from app.core.algorithms import threshold as _threshold  # noqa: F401
from app.core.algorithms import vessel as _vessel  # noqa: F401

__all__ = [
    "AlgorithmRegistry",
    "BaseAlgorithm",
    "ParameterDefinition",
    "ParameterType",
    "get_registry",
    "register_algorithm",
]
