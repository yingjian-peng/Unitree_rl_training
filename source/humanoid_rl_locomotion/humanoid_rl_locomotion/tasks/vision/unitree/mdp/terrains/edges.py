"""Non-colliding edge cylinders on the final Parkour triangle mesh."""

import numpy as np
import torch
import warp as wp


def sharp_edges(mesh, angle=70.0):
    """Return shared edges whose adjacent nondegenerate faces differ by more than angle."""
    faces = np.asarray(mesh.faces)
    vertices = np.asarray(mesh.vertices)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    length = np.linalg.norm(normals, axis=1)
    valid = length > 1e-10
    normals = normals[valid] / length[valid, None]
    faces = faces[valid]
    # Encode undirected vertex pairs per tile to bound memory on the 10M-face training grid.
    start = faces.ravel()
    end = faces[:, [1, 2, 0]].ravel()
    keys = np.minimum(start, end) * len(vertices) + np.maximum(start, end)
    order = keys.argsort()
    same = np.flatnonzero(np.diff(keys[order]) == 0)
    left, right = order[same], order[same + 1]
    cosine = np.einsum("ij,ij->i", normals[left // 3], normals[right // 3])
    pick = left[cosine < np.cos(np.deg2rad(angle))]
    return vertices[np.stack((start[pick], end[pick]), axis=1)].astype(np.float32)


def merge_edges(segments, rng, angle=30.0, tolerance=0.05):
    """Greedy concatenation adapted from InstinctLab b6ec4a4 (CC BY-NC 4.0).

    Grow each chain at both ends, then fit the longest acceptable suffix.
    A seeded permutation avoids repeatedly sampling a large set of vertices.
    """
    vertices, indices = np.unique(segments.reshape(-1, 3), axis=0, return_inverse=True)
    adjacent = [set() for _ in vertices]
    for a, b in indices.reshape(-1, 2).tolist():
        if a != b:
            adjacent[a].add(b)
            adjacent[b].add(a)
    cosine = np.cos(np.deg2rad(angle))
    result = []

    def consume(a, b):
        adjacent[a].remove(b)
        adjacent[b].remove(a)

    def extend(previous, tip):
        direction = vertices[tip] - vertices[previous]
        norm = np.linalg.norm(direction)
        for nxt in adjacent[tip]:
            step = vertices[nxt] - vertices[tip]
            if direction @ step > cosine * norm * np.linalg.norm(step):
                consume(tip, nxt)
                return nxt
        return None

    for start in rng.permutation(len(vertices)).tolist():
        while adjacent[start]:
            end = next(iter(adjacent[start]))
            consume(start, end)
            chain = [start, end]
            while True:
                left = extend(chain[1], chain[0])
                right = extend(chain[-2], chain[-1])
                if left is None and right is None:
                    break
                if left is not None:
                    chain.insert(0, left)
                if right is not None:
                    chain.append(right)
            while len(chain) >= 2:
                end = vertices[chain[-1]]
                for i in range(len(chain) - 1):
                    a = vertices[chain[i]]
                    if i == len(chain) - 2:
                        break
                    axis = end - a
                    length = np.linalg.norm(axis)
                    if length > 0:
                        deviation = np.cross(vertices[chain[i + 1 : -1]] - a, axis)
                        if np.linalg.norm(deviation, axis=1).max() < tolerance * length:
                            break
                result.append((a, end))
                chain = chain[: i + 1]
    return np.asarray(result, dtype=np.float32).reshape(-1, 2, 3)


@wp.kernel
def _depth(
    tree: wp.uint64,
    starts: wp.array(dtype=wp.vec3),
    ends: wp.array(dtype=wp.vec3),
    radius: float,
    points: wp.array(dtype=wp.vec3),
    depths: wp.array(dtype=float),
):
    i = wp.tid()
    p = points[i]
    query = wp.bvh_query_aabb(tree, p, p)
    edge = int(0)
    best = float(0.0)
    while wp.bvh_query_next(query, edge):
        v = ends[edge] - starts[edge]
        offset = p - starts[edge]
        t = wp.dot(offset, v) / wp.dot(v, v)
        if t >= 0.0 and t <= 1.0:
            best = wp.max(best, radius - wp.length(offset - t * v))
    depths[i] = best


class EdgeCylinders:
    """Query maximum penetration per point without creating any PhysX prim."""

    def __init__(self, segments, radius, device):
        self.radius = radius
        self.segments = torch.as_tensor(segments, dtype=torch.float32, device=device)
        if len(segments):
            self.starts, self.ends = [
                wp.from_torch(x.contiguous(), dtype=wp.vec3)
                for x in self.segments.unbind(1)
            ]
            lo = wp.from_torch(self.segments.amin(1) - radius, dtype=wp.vec3)
            hi = wp.from_torch(self.segments.amax(1) + radius, dtype=wp.vec3)
            self.tree = wp.Bvh(lo, hi)

    def depth(self, points):
        if not len(self.segments):
            return points.new_zeros(points.shape[:-1])
        output = points.new_empty(points.shape[:-1])
        wp.launch(
            _depth,
            dim=output.numel(),
            inputs=[
                self.tree.id,
                self.starts,
                self.ends,
                self.radius,
                wp.from_torch(points.reshape(-1, 3).contiguous(), dtype=wp.vec3),
            ],
            outputs=[wp.from_torch(output.view(-1))],
            device=str(points.device),
            stream=wp.stream_from_torch(torch.cuda.current_stream(points.device))
            if points.is_cuda
            else None,
        )
        return output
