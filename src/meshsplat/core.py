"""Shared model types. Image coordinates start at the upper-left pixel corner."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        self.rotation = np.asarray(self.rotation, dtype=float)
        self.translation = np.asarray(self.translation, dtype=float)
        if min(self.width, self.height, self.fx, self.fy) <= 0 or not np.isfinite(
            [self.fx, self.fy, self.cx, self.cy]
        ).all():
            raise ValueError("Expected positive image dimensions and focal lengths")
        if (self.rotation.shape != (3, 3) or self.translation.shape != (3,)
                or not np.isfinite(self.translation).all()
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.rotation), 1)):
            raise ValueError("Expected a world-to-camera rotation and translation")

    @property
    def center(self):
        return -self.rotation.T @ self.translation

    @property
    def intrinsics(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    def project(self, vertices):
        return (vertices @ self.rotation.T + self.translation) @ self.intrinsics.T

    def resized(self, max_side):
        if not max_side or max(self.width, self.height) <= max_side:
            return self
        scale = max_side / max(self.width, self.height)
        w, h = max(1, round(self.width * scale)), max(1, round(self.height * scale))
        sx, sy = w / self.width, h / self.height
        return Camera(w, h, sx * self.fx, sy * self.fy, sx * self.cx, sy * self.cy,
                      self.rotation, self.translation)


@dataclass
class View:
    name: str
    camera: Camera
    image: np.ndarray
    mask: np.ndarray | None = None


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=float)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if (self.vertices.ndim != 2 or self.vertices.shape[1] != 3
                or not len(self.vertices) or not np.isfinite(self.vertices).all()):
            raise ValueError("Expected a nonempty array of finite 3D vertices")
        if (self.faces.ndim != 2 or self.faces.shape[1] != 3 or not len(self.faces)
                or self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("Expected triangles with valid vertex indices")


@dataclass
class Model:
    mesh: Mesh
    # Per-vertex constant RGB and optionally three first-order directional terms.
    coefficients: np.ndarray
    # Per-face R x R x RGB correction. R=0 disables the correction.
    residual: np.ndarray
    background: np.ndarray

    def __post_init__(self):
        n, m = len(self.mesh.vertices), len(self.mesh.faces)
        if self.coefficients.shape not in ((n, 1, 3), (n, 4, 3)):
            raise ValueError("Invalid vertex coefficients")
        if (self.residual.ndim != 4 or self.residual.shape[0] != m
                or self.residual.shape[1] != self.residual.shape[2]
                or self.residual.shape[3] != 3 or self.residual.shape[1] == 1):
            raise ValueError("Invalid face textures")
        self.background = np.asarray(self.background, dtype=float)
        if self.background.shape != (3,) or not all(
            np.isfinite(a).all() for a in (self.coefficients, self.residual, self.background)
        ):
            raise ValueError("Expected finite RGB arrays")

    def save(self, path: Path):
        np.savez_compressed(path, vertices=self.mesh.vertices, faces=self.mesh.faces,
                            coefficients=self.coefficients, residual=self.residual,
                            background=self.background)

    @classmethod
    def load(cls, path: Path, *, max_bytes=None):
        """Load an NPZ checkpoint or an optional byte prefix of an MSP1 model."""
        if not hasattr(path, "read") and Path(path).suffix.lower() == ".msp":
            from .progressive import load
            return load(path, max_bytes=max_bytes)
        if max_bytes is not None:
            raise ValueError("Byte budgets require a progressive .msp model")
        with np.load(path, allow_pickle=False) as data:
            return cls(Mesh(data["vertices"], data["faces"]), data["coefficients"],
                       data["residual"], data["background"])
