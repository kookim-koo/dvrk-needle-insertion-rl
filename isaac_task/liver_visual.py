"""USD rendering for the liver reset table."""

import numpy as np
import torch

from common.liver_mesh import load_stl
from common.task_spec import PSMSpec, VideoSpec
from isaac_task.liver_layout import liver_instance_translations
from light_env.liver_table import LiverTable


class LiverVisual:
    """Share one opaque mesh prototype across the parallel environments."""

    def __init__(
        self, stage, mesh_path: str, table: LiverTable, psm: PSMSpec, num_envs: int
    ) -> None:
        from isaaclab.sim import PreviewSurfaceCfg
        from pxr import UsdGeom, UsdShade, Vt

        self.psm = psm
        self.rotation = table.rotation_liver_to_tissue
        self.anchor_liver_m = table.anchor_liver_m
        if self.rotation is None or self.anchor_liver_m is None:
            raise ValueError("The liver reset table must contain its rotation and anchor")
        # Bake the two constant rotations into the prototype. Positions carry the world offsets.
        vertices_base_m = (load_stl(mesh_path).reshape(-1, 3) @ self.rotation.T) @ np.asarray(
            psm.rcm_to_base_rotation
        ).T
        path = "/Visuals/Liver"
        instancer = UsdGeom.PointInstancer.Define(stage, path)
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/Mesh")
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices_base_m.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * (len(vertices_base_m) // 3))
        mesh.CreateFaceVertexIndicesAttr(list(range(len(vertices_base_m))))
        mesh.CreateExtentAttr(
            [tuple(vertices_base_m.min(axis=0)), tuple(vertices_base_m.max(axis=0))]
        )
        material_cfg = PreviewSurfaceCfg(diffuse_color=VideoSpec().tissue_color_rgb)
        material_path = f"{path}/Material"
        material_cfg.func(material_path, material_cfg)
        material = UsdShade.Material.Get(stage, material_path)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        instancer.CreatePrototypesRel().SetTargets([mesh.GetPath()])
        instancer.CreateProtoIndicesAttr([0] * num_envs)
        self.positions = instancer.CreatePositionsAttr()
        self._vec3_array = Vt.Vec3fArray

    def update(
        self,
        surface_rcm_m: torch.Tensor,
        entry_offset_tissue_m: torch.Tensor,
        env_origins_world_m: torch.Tensor,
    ) -> None:
        """Update instance translations in world meters as the tissue moves or resets."""
        translations_rcm_m = liver_instance_translations(
            surface_rcm_m.detach().cpu().numpy(),
            entry_offset_tissue_m.detach().cpu().numpy(),
            self.rotation,
            self.anchor_liver_m,
        )
        positions_world_m = (
            translations_rcm_m @ np.asarray(self.psm.rcm_to_base_rotation).T
            + self.psm.rcm_to_base_translation_m
            + env_origins_world_m.detach().cpu().numpy()
        )
        self.positions.Set(self._vec3_array.FromNumpy(positions_world_m.astype(np.float32)))
