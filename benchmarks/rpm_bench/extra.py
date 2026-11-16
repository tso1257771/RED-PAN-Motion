"""Models that are scored here but run by programs outside this repository.

The scorers read every model from its result files, so a model run elsewhere can be scored with the
same rules. Such models are declared in a Python module that this repository does not ship: the
module named by the environment variable ``RPM_BENCH_EXTRA_MODELS`` (a ``.py`` file or a module on
the import path), or else ``benchmarks/extra_models.py`` when that file exists. An empty
``RPM_BENCH_EXTRA_MODELS`` reads no module. Every name in the module is optional:

``JOINT_MODELS``
    model keys appended to the default ``--models`` of ``score_table3.py`` and ``score_fig3.py``;
    their rows are read from ``<results_root>/native/<key>/<dataset>.csv`` like any other model.
``FIG3_ORDER``
    the default ``--models`` of ``plot_fig3.py``, in legend and color order.
``LABELS``
    ``{key: display name}`` for Table III, Fig. 3 and the polarity tables and plot.
``POLARITY_STYLES``
    ``{key: (color, marker)}`` for ``polarity_position/plot.py``.
``CONFIG_DEFAULTS``
    ``{key: value}`` added to the location defaults of ``rpm_bench.config`` (the same ``{key}``
    references and ``RPM_BENCH_<KEY>`` overrides), for the paths these models need.
``DENSE_POLARITY``
    ``{key: DenseModel}``: dense polarity models for ``polarity_position/`` (``run_dense.py
    --model KEY``, ``audit.py``, ``score.py --extra-dense``, ``plot.py``).

Without the module, every default is the set of models that this repository runs.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

_UNSET = object()
_module: Any = _UNSET


@dataclass(frozen=True)
class DenseModel:
    """A dense polarity model for ``polarity_position/run_dense.py``.

    ``load(args, cfg, device)`` returns ``(model, checkpoint_path, source_commit)``, and
    ``infer(model, windows, device)`` returns ``(phase, polarity, detector, event)`` for a batch of
    windows ``(n, 3, length)``: phase and polarity ``(n, 3, length)``, and either a detector
    ``(n, 2, length)`` or an event output ``(n, 1, event_length)`` that samples the window evenly
    (the other one None). ``attrs`` are the HDF5 attributes that describe the inputs and the phase
    channels (``phase_input_preprocessing``, ``polarity_input_preprocessing``,
    ``phase_channel_order``, ``phase_p_channel``, ``phase_s_channel``). ``audit.py`` checks a
    cache against ``checkpoint_sha256`` and, when given, ``source_commit``.
    """

    positions: tuple[int, int, int]
    length: int
    batch_size: int
    attrs: dict[str, Any]
    checkpoint_sha256: str
    load: Callable[..., tuple[Any, Any, str | None]]
    infer: Callable[..., tuple[Any, Any, Any, Any]]
    event_length: int | None = None
    source_commit: str | None = None
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = field(default=None)


ENV = "RPM_BENCH_EXTRA_MODELS"
LOCAL = Path(__file__).resolve().parents[1] / "extra_models.py"


def module() -> ModuleType | None:
    """The extra-model module, or None when there is none (read once per process)."""
    global _module
    if _module is _UNSET:
        name = os.environ.get(ENV)
        if name is None:
            name = str(LOCAL) if LOCAL.is_file() else ""
        name = name.strip()
        if not name:
            _module = None
        elif name.endswith(".py"):
            spec = importlib.util.spec_from_file_location("rpm_bench_extra_models", name)
            if spec is None or spec.loader is None:
                raise SystemExit(f"{ENV}={name}: cannot load this file")
            _module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_module)
        else:
            _module = importlib.import_module(name)
    return _module


def get(name: str, default: Any) -> Any:
    """The attribute ``name`` of the module, or ``default`` without the module or the name."""
    m = module()
    return getattr(m, name, default) if m is not None else default


def joint_models() -> list[str]:
    return list(get("JOINT_MODELS", []))


def labels() -> dict[str, str]:
    return dict(get("LABELS", {}))


def dense_polarity() -> dict[str, DenseModel]:
    return dict(get("DENSE_POLARITY", {}))
