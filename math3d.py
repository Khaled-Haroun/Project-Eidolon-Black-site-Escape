"""
3D Vector, PyGLM Transformation Matrices, Screen Projection, & Ray-AABB Utilities
Aligned with CS352 Labs 06-08 (using PyGLM `glm.mat4`, `glm.translate`, `glm.rotate`, `glm.scale`).
"""

import math
import glm
import numpy as np


def normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        return np.zeros_like(v)
    return v / norm


def forward_from_angles(yaw_rad: float, pitch_rad: float = 0.0) -> np.ndarray:
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([sy * cp, sp, -cy * cp], dtype=np.float32)


def right_from_yaw(yaw_rad: float) -> np.ndarray:
    return np.array([math.cos(yaw_rad), 0.0, math.sin(yaw_rad)], dtype=np.float32)


def model_trs(pos, rot_y: float = 0.0, scale=(1.0, 1.0, 1.0), rot_x: float = 0.0, rot_z: float = 0.0) -> glm.mat4:
    """
    Build a 4x4 Model matrix using PyGLM (CS352 Lab 06 & Lab 07):
    Translate -> Rotate Y -> Rotate X -> Rotate Z -> Scale.
    """
    m = glm.translate(glm.mat4(1.0), glm.vec3(float(pos[0]), float(pos[1]), float(pos[2])))
    if abs(rot_y) > 1e-6:
        m = glm.rotate(m, float(rot_y), glm.vec3(0.0, 1.0, 0.0))
    if abs(rot_x) > 1e-6:
        m = glm.rotate(m, float(rot_x), glm.vec3(1.0, 0.0, 0.0))
    if abs(rot_z) > 1e-6:
        m = glm.rotate(m, float(rot_z), glm.vec3(0.0, 0.0, 1.0))
    m = glm.scale(m, glm.vec3(float(scale[0]), float(scale[1]), float(scale[2])))
    return m


def project_to_screen(world_pos: np.ndarray, vp_matrix: glm.mat4, width: int, height: int):
    """
    Project a 3D world point through PyGLM `projection * view` to 2D screen coordinates
    (CS352 Lab 01 & Lab 07 coordinate pipeline: World -> Clip -> NDC -> Viewport).
    """
    clip = vp_matrix * glm.vec4(float(world_pos[0]), float(world_pos[1]), float(world_pos[2]), 1.0)
    w = float(clip.w)
    if abs(w) < 1e-5:
        return width * 0.5, height * 0.5, False
    in_front = w > 0.0
    inv_w = 1.0 / abs(w)
    ndc_x = float(clip.x) * inv_w
    ndc_y = float(clip.y) * inv_w
    if not in_front:
        ndc_x = -ndc_x
        ndc_y = -ndc_y
    sx = (ndc_x * 0.5 + 0.5) * width
    sy = (1.0 - (ndc_y * 0.5 + 0.5)) * height
    return sx, sy, in_front


class AABB:
    """Axis-Aligned Bounding Box used for architecture, parkour surfaces, and occlusion."""
    __slots__ = (
        "min_pt",
        "max_pt",
        "color",
        "mat_type",
        "climbable",
        "wallrun",
        "solid",
        "occludes_sight",
        "hazard",
        "tag",
    )

    def __init__(
        self,
        min_pt,
        max_pt,
        color=(0.35, 0.38, 0.43),
        mat_type: int = 0,
        climbable: bool = True,
        wallrun: bool = True,
        solid: bool = True,
        occludes_sight: bool = True,
        hazard: bool = False,
        tag: str = "",
    ):
        self.min_pt = np.array(min_pt, dtype=np.float32)
        self.max_pt = np.array(max_pt, dtype=np.float32)
        self.color = tuple(float(c) for c in color)
        self.mat_type = int(mat_type)
        self.climbable = bool(climbable)
        self.wallrun = bool(wallrun)
        self.solid = bool(solid)
        self.occludes_sight = bool(occludes_sight)
        self.hazard = bool(hazard)
        self.tag = tag

    @property
    def center(self) -> np.ndarray:
        return (self.min_pt + self.max_pt) * 0.5

    @property
    def size(self) -> np.ndarray:
        return self.max_pt - self.min_pt

    def intersects_aabb(self, b_min: np.ndarray, b_max: np.ndarray) -> bool:
        return (
            self.min_pt[0] < b_max[0]
            and self.max_pt[0] > b_min[0]
            and self.min_pt[1] < b_max[1]
            and self.max_pt[1] > b_min[1]
            and self.min_pt[2] < b_max[2]
            and self.max_pt[2] > b_min[2]
        )


def ray_intersects_aabb(origin: np.ndarray, direction: np.ndarray, b_min: np.ndarray, b_max: np.ndarray, max_dist: float) -> float:
    """Slab test for ray [origin + t * direction] for t in [0, max_dist]."""
    tmin = 0.0
    tmax = max_dist

    for i in range(3):
        d = float(direction[i])
        o = float(origin[i])
        mn = float(b_min[i])
        mx = float(b_max[i])
        if abs(d) < 1e-8:
            if o < mn or o > mx:
                return -1.0
        else:
            inv_d = 1.0 / d
            t1 = (mn - o) * inv_d
            t2 = (mx - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return -1.0

    return tmin if tmin <= max_dist else -1.0


def line_of_sight_clear(p1: np.ndarray, p2: np.ndarray, occluders) -> bool:
    """Return True if nothing in `occluders` blocks the segment p1 -> p2."""
    diff = p2 - p1
    dist = float(np.linalg.norm(diff))
    if dist < 1e-4:
        return True
    direction = diff / dist
    check_dist = max(0.0, dist - 0.06)
    for box in occluders:
        if not box.occludes_sight:
            continue
        hit_t = ray_intersects_aabb(p1, direction, box.min_pt, box.max_pt, check_dist)
        if hit_t >= 0.0:
            return False
    return True
