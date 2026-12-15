"""Differentiable triangle splatting for opaque meshes."""

from .core import Camera, Mesh, Model, View
from .fit import fit
from .render import render

__all__ = ["Camera", "Mesh", "Model", "View", "fit", "render"]
