"""Runner target for the Doctor's trial run (ADR 0032).

Runs in a child process under limits: compile the model on the backend at the requested
precision, then run it once on seeded random inputs (symbolic dimensions set to 1).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from edgeforge.backends import get_backend
from edgeforge.backends.inputs import random_inputs
from edgeforge.contracts.benchmark import Precision


def trial_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Compile and run once; return output shapes. Errors propagate to the runner."""
    backend = get_backend(str(payload["backend"]))
    device = str(payload["device"])
    model = Path(payload["model_path"])
    with tempfile.TemporaryDirectory(prefix="edgeforge-doctor-") as folder:
        compiled = backend.compile(model, device, Precision(payload["precision"]), Path(folder))
        inputs = backend.inspect(model).inputs
        shapes = {
            t.name: [d if isinstance(d, int) and d > 0 else 1 for d in t.shape] for t in inputs
        }
        feeds = random_inputs(inputs, shapes, seed=0)
        outputs = backend.infer(compiled, device, feeds)
    return {"outputs": {name: list(value.shape) for name, value in outputs.items()}}
