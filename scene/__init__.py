"""
scene/__init__.py — Scene Management for VFE-Augmented 3D Gaussian Splatting
=============================================================================

The Scene class manages the relationship between training cameras, point clouds,
and the GaussianModel. It handles loading COLMAP/NeRF datasets and initializing
the Gaussian belief state.

In the VFE framework, the Scene represents the "environment" that generates
observations (images from cameras), while the GaussianModel represents the
agent's "beliefs" about that environment.
"""

import os
import json
import numpy as np
from typing import List, Optional

from scene.gaussian_model import GaussianModel


class BasicPointCloud:
    """Simple container for a 3D point cloud with colors."""

    def __init__(self, points: np.ndarray, colors: np.ndarray, normals: np.ndarray):
        """
        Args:
            points: (N, 3) array of 3D positions
            colors: (N, 3) array of RGB colors in [0, 1]
            normals: (N, 3) array of surface normals (may be zeros)
        """
        self.points = points
        self.colors = colors
        self.normals = normals


class CameraInfo:
    """Container for a single camera's intrinsic and extrinsic parameters."""

    def __init__(self, uid: int, R: np.ndarray, T: np.ndarray,
                 FoVx: float, FoVy: float,
                 image: Optional[np.ndarray] = None,
                 image_path: str = "",
                 image_name: str = "",
                 width: int = 0, height: int = 0):
        self.uid = uid
        self.R = R              # (3, 3) rotation matrix (world → camera)
        self.T = T              # (3,) translation vector
        self.FoVx = FoVx        # Horizontal field of view (radians)
        self.FoVy = FoVy        # Vertical field of view (radians)
        self.image = image      # (H, W, 3) image array
        self.image_path = image_path
        self.image_name = image_name
        self.width = width
        self.height = height


class Scene:
    """
    Manages a 3D scene: cameras + point cloud + Gaussian model.

    In the Free Energy framework:
        - Cameras are the "sensory channels" providing observations
        - Point cloud is the initial "belief seed"
        - GaussianModel is the "generative model" (beliefs about the world)
        - Training is "belief updating" via VFE minimization
    """

    def __init__(self, dataset_args, gaussians: GaussianModel,
                 load_iteration: Optional[int] = None,
                 shuffle: bool = True,
                 resolution_scales: List[float] = [1.0]):
        """
        Initialize scene from a dataset.

        Args:
            dataset_args: ModelParams instance with dataset configuration
            gaussians: GaussianModel to initialize with scene point cloud
            load_iteration: If set, load a saved model from this iteration
            shuffle: Whether to shuffle camera order
            resolution_scales: Multi-scale resolution factors
        """
        self.model_path = dataset_args.model_path if hasattr(dataset_args, 'model_path') else ""
        self.gaussians = gaussians
        self.train_cameras = {}
        self.test_cameras = {}
        self.cameras_extent = 1.0  # Default scene extent

        # In a full implementation, this would:
        # 1. Load COLMAP cameras from sparse/0/{cameras.bin, images.bin, points3D.bin}
        # 2. Or load NeRF-format transforms.json
        # 3. Split into train/test sets
        # 4. Initialize gaussians from the SfM point cloud
        #
        # For the VFE module implementation, we provide the interface
        # and delegate actual I/O to dataset-specific loaders.

    def getTrainCameras(self, scale: float = 1.0) -> list:
        """Get training camera viewpoints at the specified resolution scale."""
        return self.train_cameras.get(scale, [])

    def getTestCameras(self, scale: float = 1.0) -> list:
        """Get test camera viewpoints at the specified resolution scale."""
        return self.test_cameras.get(scale, [])
