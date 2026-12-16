"""Load the model registry shipped inside the package."""

from __future__ import annotations

from functools import cache
from importlib import resources

from edgeforge.contracts.io import load_document
from edgeforge.contracts.zoo import ModelRegistry

REGISTRY_RESOURCE = "registry.yaml"


@cache
def load_registry() -> ModelRegistry:
    """The curated registry, validated (contracts are frozen, so one copy is shared)."""
    text = (resources.files("edgeforge.zoo") / REGISTRY_RESOURCE).read_bytes()
    return load_document(ModelRegistry, text, "yaml")
