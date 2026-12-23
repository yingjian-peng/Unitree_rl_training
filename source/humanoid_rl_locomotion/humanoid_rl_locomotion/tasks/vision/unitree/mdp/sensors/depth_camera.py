"""Depth from the terrain and the current environment's moving G1 visual meshes."""

from dataclasses import MISSING

import numpy as np
import torch
import warp as wp
from pxr import Usd, UsdGeom

from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_mul
from isaaclab.utils.warp import convert_to_warp_mesh

from .depth_processing import DepthHistory, gaussian_kernel, pinhole_rays, process_depth


def _visual_meshes(robot, device):
    """Bake visual transforms into link-local vertices once, shared by all environments."""
    stage = Usd.Stage.Open(robot.cfg.spawn.usd_path)
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    meshes = []
    for name in robot.body_names:
        body = root.GetChild(name)
        visuals = body.GetChild("visuals")
        if not visuals:
            raise ValueError(f"No visual geometry for G1 link {name}")
        vertices, triangles = [], []
        offset = 0
        for prim in Usd.PrimRange(visuals, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                raise ValueError(f"Expected triangulated G1 visuals at {prim.GetPath()}")
            matrix = np.asarray(cache.ComputeRelativeTransform(prim, body)[0])
            points = np.asarray(mesh.GetPointsAttr().Get())
            vertices.append(points @ matrix[:3, :3] + matrix[3, :3])
            triangles.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()) + offset)
            offset += len(points)
        meshes.append(convert_to_warp_mesh(np.concatenate(vertices), np.concatenate(triangles), device))
    return meshes


@wp.kernel
def _depth_rays(
    ground: wp.uint64,
    meshes: wp.array(dtype=wp.uint64),
    poses: wp.array2d(dtype=wp.transform),
    cameras: wp.array(dtype=wp.transform),
    rays: wp.array(dtype=wp.vec3),
    near: float,
    far: float,
    depth: wp.array2d(dtype=float),
):
    env, pixel = wp.tid()
    origin = wp.transform_get_translation(cameras[env])
    ray = rays[pixel]
    direction = wp.transform_vector(cameras[env], ray)
    best = float(far)
    terrain = wp.mesh_query_ray(ground, origin, direction, far)
    if terrain.result and terrain.t > near:
        best = terrain.t
    for i in range(meshes.shape[0]):
        inverse = wp.transform_inverse(poses[env, i])
        source = wp.transform_point(inverse, origin)
        local = wp.transform_vector(inverse, direction)
        hit = wp.mesh_query_ray(meshes[i], source, local, best)
        if hit.result and hit.t > near and hit.t < best:
            best = hit.t
    # Convert Euclidean range to distance along the optical axis.
    depth[env, pixel] = far
    if best < far:
        depth[env, pixel] = best * ray[0]


def _poses(pos, quat):
    # Isaac Lab 2.3 uses wxyz. Warp transforms store translation followed by xyzw.
    packed = torch.cat((pos, quat[..., 1:], quat[..., :1]), dim=-1)
    return wp.from_torch(packed, dtype=wp.transform)


class DepthCamera(SensorBase):
    def _initialize_impl(self):
        super()._initialize_impl()
        cfg = self.cfg
        self.robot = None
        self.offset = torch.tensor(cfg.offset, device=self.device).expand(self._num_envs, -1)
        rotation = torch.tensor(cfg.rotation, device=self.device)
        self.rotation = (rotation / rotation.norm()).expand(self._num_envs, -1)
        self.rays = pinhole_rays(cfg.size, cfg.fov_deg, self.device)
        self.kernel = gaussian_kernel(cfg.sigma, self.device)
        top, bottom, left, right = cfg.crop
        shape = (cfg.size[0] - top - bottom, cfg.size[1] - left - right)
        self.history = DepthHistory(self._num_envs, shape, cfg.frames, cfg.stride, cfg.max_delay, self.device)

    def bind(self, scene):
        if self.robot is not None:
            return
        robot = scene["robot"]
        self.mount = robot.body_names.index(self.cfg.mount)
        self.ground = scene["height_scanner"].meshes[scene.terrain.cfg.prim_path]
        self.links = _visual_meshes(robot, self.device)
        self.handles = wp.array([mesh.id for mesh in self.links], dtype=wp.uint64, device=self.device)
        self.robot = robot

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.history.reset(ids)

    def cast(self, pos, quat, body_pos, body_quat):
        shape = (len(pos), len(self.rays))
        raw = torch.empty(shape, device=self.device)
        wp.launch(
            _depth_rays,
            dim=shape,
            device=self.device,
            inputs=[
                self.ground.id,
                self.handles,
                _poses(body_pos, body_quat),
                _poses(pos, quat),
                wp.from_torch(self.rays, dtype=wp.vec3),
                self.cfg.min_distance,
                self.cfg.max_distance,
            ],
            outputs=[wp.from_torch(raw)],
        )
        return raw.view(-1, *self.cfg.size)

    def _update_buffers_impl(self, env_ids):
        data = self.robot.data
        xyz = data.body_link_pos_w[env_ids]
        quat = data.body_link_quat_w[env_ids]
        position = xyz[:, self.mount] + quat_apply(quat[:, self.mount], self.offset[env_ids])
        rotation = quat_mul(quat[:, self.mount], self.rotation[env_ids])
        image = self.cast(position, rotation, xyz, quat)
        self.history.append(env_ids, process_depth(image, self.cfg.crop, self.kernel, self.cfg.depth_limit))

    @property
    def data(self):
        self._update_outdated_buffers()
        return self.history.read()


@configclass
class DepthCameraCfg(SensorBaseCfg):
    class_type: type = DepthCamera
    mount: str = MISSING
    offset: tuple[float, float, float] = MISSING
    rotation: tuple[float, float, float, float] = MISSING
    size: tuple[int, int] = MISSING
    fov_deg: tuple[float, float] = MISSING
    min_distance: float = 0.1
    max_distance: float = 1e6
    crop: tuple[int, int, int, int] = MISSING
    sigma: float = 1.0
    depth_limit: float = 2.5
    frames: int = 8
    stride: int = 5
    max_delay: int = 1
