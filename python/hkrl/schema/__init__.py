"""Generated FlatBuffers Python bindings live here.

Run ``make gen-schema-py`` to regenerate the checked-in bindings
from ``schema/hkrl.fbs``. The generated subpackage (``hkrl.schema.HKRL.*``)
ships with the Python package.

This ``__init__`` stays in source so the package imports cleanly before codegen;
high-level decode helpers that wrap the bindings live in ``hkrl.protocol``.
"""

from __future__ import annotations

import sys
from contextlib import suppress
from importlib import import_module

with suppress(ModuleNotFoundError):
    # flatc emits intra-package imports like ``from HKRL.Action import Action``.
    # Register a top-level alias so generated modules work from inside hkrl.schema.
    bindings = import_module(f"{__name__}.HKRL")
    sys.modules.setdefault("HKRL", bindings)

    # flatc 23.5.26 escapes the Python keyword in Observation's global field.
    # Preserve the existing accessors emitted by newer Python generators.
    observation = import_module(f"{bindings.__name__}.Observation")
    sys.modules.setdefault("HKRL.Observation", observation)
    if not hasattr(observation.Observation, "Global"):
        observation.Observation.Global = observation.Observation.Global_
        vars(observation).update(
            ObservationAddGlobal=observation.ObservationAddGlobal_,
            AddGlobal=observation.AddGlobal_,
        )
