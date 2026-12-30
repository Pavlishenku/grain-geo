"""Grain: geotechnical finite-element analysis, scriptable from Python.

A project is written like a design note: a ground section, its soils, its water and its
structures, then the phases of the works. Named objects, one indexing convention (everything
grain numbers starts at 1), named and tabular results, errors that say where and what to
correct. SI units throughout (``grain.units`` writes them readably); y up in plane models,
global Z up in 3D::

    import math
    from grain import geo
    from grain.units import kN, kPa, MPa

    clay = geo.SoilMaterial("clay", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=10 * MPa, nu=0.3,
                            c=5 * kPa, phi=math.radians(25))
    mesh = geo.mesh_layered_rectangle((0, 20), (-10, 0), element_size=1.0)
    initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay})
    fill = geo.Phase("fill", parent=initial, soil={1: clay},
                     line_loads=[geo.LineLoad((0, 0), (20, 0), qy=-36 * kPa)])
    results = geo.run(geo.Project("fill on clay", mesh=mesh, phases=[initial, fill]))
    settlement = -results["fill"].displacement[:, 1].min()

:class:`Model` holds the structural kernel: beams, shells and their analyses.
The compiled extension ``grain._grain`` is private and raw: this package is
the only public surface.
"""

from __future__ import annotations

import importlib
from typing import Any

try:
    from grain import _grain
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "the compiled grain._grain extension is missing: build the CMake target `grain_python` "
        "and put <build>/python on PYTHONPATH"
    ) from exc

from grain import errors, files, kinds, params, units
from grain._model import Model
from grain._options import options
from grain.errors import ConvergenceError, GrainError, MechanismError, ModelError, NotFoundError, UnitWarning

__version__: str = _grain.__version__

_LAZY = ("results", "ec2", "ec3", "ec4", "ec8", "road", "rail", "footbridge", "soil", "fire", "wind", "prestress",
         "sections", "rc", "dynamics", "geo", "geo_batch", "geo_design", "geo_dynamics", "geo_journal", "geo_library", "geo_post", "geo_study", "geo_thermal", "geo_tunnel", "geo_user", "ground_motion", "lab", "calibration", "cpt", "cyclic_clay", "lem", "liquefaction", "monopile", "slurry")
_AVAILABLE: tuple[str, ...] = ("results", "ec2", "ec3", "ec4", "ec8", "road", "rail", "footbridge", "soil", "fire", "wind", "rc", "prestress", "sections", "dynamics", "geo", "geo_batch", "geo_design", "geo_dynamics", "geo_journal", "geo_library", "geo_post", "geo_study", "geo_thermal", "geo_tunnel", "geo_user", "ground_motion", "lab", "calibration", "cpt", "cyclic_clay", "lem", "liquefaction", "monopile", "slurry")

__all__: list[str] = [
    "Model", "options", "__version__",
    "GrainError", "ModelError", "MechanismError", "ConvergenceError", "NotFoundError", "UnitWarning",
    "units", "kinds", "params", "files", "errors",
    *_AVAILABLE,
]

def __getattr__(name: str) -> Any:
    if name in _AVAILABLE:
        mod = importlib.import_module(f"grain.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module 'grain' has no attribute {name!r}")

def __dir__() -> list[str]:
    return sorted(__all__)
