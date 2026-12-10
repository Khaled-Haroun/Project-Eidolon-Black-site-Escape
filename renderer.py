"""
OpenGL 3.3 Core Profile 3D Renderer & Pillow Sci-Fi HUD Overlay
Aligned with CS352 (ComputerGraphics-Course):
  - External .vs / .fs shaders compiled via glutils.Shader (Lab 04)
  - Indexed VAO + VBO + EBO rendering with glDrawElements & wireframe mode (Lab 03)
  - Multi-unit 2D textures (diffuse + specular + overlay) with mipmaps & filtering (Lab 05)
  - PyGLM model / view / projection 4x4 matrices & perspective/ortho toggle (Lab 06 & Lab 07)
  - PyGLM Euler Camera with scroll-wheel tactical zoom (Lab 08 / glutils.py)
  - Multi-material Wavefront .OBJ + .MTL 3D model rendering (resources/models/)
"""

import ctypes
import math
import os
import OpenGL
OpenGL.ERROR_CHECKING = False
import glm
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from glutils import (
    RESOURCES_DIR,
    SHADERS_DIR,
    Camera,
    IndexedMesh,
    ObjModel,
    Shader,
    load_texture,
    set_texture_filtering,
    texture_path,
)
from math3d import (
    AABB,
    forward_from_angles,
    model_trs,
    normalize,
    project_to_screen,
)
from resources.make_resources import ensure_resources


def _append_indexed_box(verts_out: list, indices_out: list, min_pt, max_pt, color, mat_type: float, world_uv: bool = True):
    """
    Append 24 unique corner vertices (4 per face * 6 faces) and 36 EBO triangle indices
    for an AABB. Layout per vertex (12 floats):
      [px, py, pz,  nx, ny, nz,  u, v,  r, g, b,  mat]
    """
    x0, y0, z0 = float(min_pt[0]), float(min_pt[1]), float(min_pt[2])
    x1, y1, z1 = float(max_pt[0]), float(max_pt[1]), float(max_pt[2])
    r, g, b = float(color[0]), float(color[1]), float(color[2])
    m = float(mat_type)

    dx = max(0.25, x1 - x0)
    dy = max(0.25, y1 - y0)
    dz = max(0.25, z1 - z0)
    uv_scale = 0.35

    faces = [
        # +Z front
        ((0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], dx, dy),
        # -Z back
        ((0, 0, -1), [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], dx, dy),
        # -X left
        ((-1, 0, 0), [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], dz, dy),
        # +X right
        ((1, 0, 0), [(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], dz, dy),
        # +Y top
        ((0, 1, 0), [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], dx, dz),
        # -Y bottom
        ((0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], dx, dz),
    ]

    use_world_space_uv = world_uv and (int(round(m)) != 2)
    for (nx, ny, nz), corners, span_u, span_v in faces:
        base_idx = len(verts_out) // 12
        if use_world_space_uv:
            for px, py, pz in corners:
                if nz != 0:
                    u, v = px * uv_scale, py * uv_scale
                elif nx != 0:
                    u, v = pz * uv_scale, py * uv_scale
                else:
                    u, v = px * uv_scale, pz * uv_scale
                verts_out.extend([px, py, pz, nx, ny, nz, u, v, r, g, b, m])
        else:
            u1 = span_u * uv_scale if world_uv else 1.0
            v1 = span_v * uv_scale if world_uv else 1.0
            uvs = [(0.0, 0.0), (u1, 0.0), (u1, v1), (0.0, v1)]
            for (px, py, pz), (u, v) in zip(corners, uvs):
                verts_out.extend([px, py, pz, nx, ny, nz, u, v, r, g, b, m])
        indices_out.extend([base_idx, base_idx + 1, base_idx + 2, base_idx, base_idx + 2, base_idx + 3])


def _make_indexed_cone(segments: int = 18) -> IndexedMesh:
    """Indexed EBO spotlight cone with apex at (0,0,0) extending along -Z to z=-1."""
    verts = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 5.0]  # 0: apex
    for i in range(segments + 1):
        ang = (2.0 * math.pi * i) / segments
        cx, cy = math.cos(ang), math.sin(ang)
        n = normalize(np.array([cx, cy, 0.5], dtype=np.float32))
        verts.extend([cx, cy, -1.0, float(n[0]), float(n[1]), float(n[2]), i / segments, 0.0, 1.0, 1.0, 1.0, 5.0])

    indices = []
    for i in range(segments):
        indices.extend([0, i + 1, i + 2])
    return IndexedMesh(np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32))


def _make_indexed_ring(segments: int = 28, inner_ratio: float = 0.82) -> IndexedMesh:
    """Indexed EBO flat ring on XZ plane for beacons, halos, and acoustic sound ripples."""
    verts = []
    indices = []
    for i in range(segments + 1):
        ang = (2.0 * math.pi * i) / segments
        c, s = math.cos(ang), math.sin(ang)
        u = i / segments
        # Inner vertex (2*i), Outer vertex (2*i + 1)
        verts.extend([c * inner_ratio, 0.0, s * inner_ratio, 0.0, 1.0, 0.0, u, 0.0, 1.0, 1.0, 1.0, 4.0])
        verts.extend([c, 0.0, s, 0.0, 1.0, 0.0, u, 1.0, 1.0, 1.0, 1.0, 4.0])

    for i in range(segments):
        i0 = 2 * i
        o0 = 2 * i + 1
        i1 = 2 * (i + 1)
        o1 = 2 * (i + 1) + 1
        indices.extend([i0, o0, o1, i0, o1, i1])
    return IndexedMesh(np.array(verts, dtype=np.float32), np.array(indices, dtype=np.uint32))


def _load_font(size: int, bold: bool = False):
    win_fonts = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in win_fonts:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


class GameRenderer:
    """Manages OpenGL 3.3 world rendering, EBO meshes, textures, OBJ models, and HUD."""

    def __init__(self, width: int, height: int):
        self.width = max(1, width)
        self.height = max(1, height)

        # Ensure procedural textures & Wavefront OBJ/MTL assets exist (Lab 05 / make_resources.py)
        ensure_resources()

        # Load & link external GLSL shaders via Shader class (Lab 04)
        self.world_shader = Shader(
            os.path.join(SHADERS_DIR, "world.vs"),
            os.path.join(SHADERS_DIR, "world.fs"),
        )
        self.ui_shader = Shader(
            os.path.join(SHADERS_DIR, "hud.vs"),
            os.path.join(SHADERS_DIR, "hud.fs"),
        )

        # Bind sampler uniform units once (Lab 05: texture1=0, texture2=1, texture3=2)
        self.world_shader.use()
        self.world_shader.set_int("texture1", 0)
        self.world_shader.set_int("texture2", 1)
        self.world_shader.set_int("texture3", 2)

        self.ui_shader.use()
        self.ui_shader.set_int("texture1", 0)

        # Load mipmapped 2D textures (Lab 05)
        self.tex_panel_diff = load_texture(texture_path("panel_diffuse.png"))
        self.tex_panel_spec = load_texture(texture_path("panel_specular.png"))
        self.tex_crate_diff = load_texture(texture_path("crate_diffuse.png"))
        self.tex_crate_spec = load_texture(texture_path("crate_specular.png"))
        self.tex_chevron = load_texture(texture_path("chevron_overlay.png"))

        # Load multi-material Wavefront .OBJ + .MTL 3D model (Holographic Eidolon Core!)
        obj_file = os.path.join(RESOURCES_DIR, "models", "eidolon_core", "eidolon_core.obj")
        self.eidolon_obj = ObjModel(obj_file)

        self.all_3d_textures = [
            self.tex_panel_diff,
            self.tex_panel_spec,
            self.tex_crate_diff,
            self.tex_crate_spec,
            self.tex_chevron,
        ] + self.eidolon_obj.textures

        # PyGLM Euler Camera with scroll-wheel zoom (Lab 07 & Lab 08)
        self.camera = Camera()

        # Interactive CS352 lab & gameplay visual modes
        self.wireframe_mode = False       # Lab 03: glPolygonMode(GL_LINE / GL_FILL)
        self.nearest_filtering = False    # Lab 05: GL_NEAREST vs GL_LINEAR_MIPMAP_LINEAR
        self.show_guard_cones = True      # [V] Toggle Guard POV Cones ON / OFF
        self.ui_mode = 1                  # [1] 1 = Full UI, 2 = Minimal UI, 3 = No UI

        # Reusable indexed EBO dynamic primitives
        self.unit_cubes: dict[tuple, IndexedMesh] = {}
        self.cone_mesh = _make_indexed_cone(18)
        self.ring_mesh = _make_indexed_ring(28)

        self.static_opaque_mesh: IndexedMesh | None = None
        self.static_glass_boxes: list[AABB] = []

        # Setup Indexed EBO 2D HUD Quad + Texture
        self.hud_w = 1280
        self.hud_h = 720
        self._hud_frame_counter = 0
        self._last_hud_signature = None
        self._init_ui_quad()

        self.fonts = {
            "xs": _load_font(13, False),
            "sm": _load_font(15, False),
            "sm_b": _load_font(15, True),
            "md": _load_font(19, True),
            "lg": _load_font(26, True),
            "xl": _load_font(38, True),
            "xxl": _load_font(52, True),
        }

        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)

    def toggle_wireframe(self) -> bool:
        self.wireframe_mode = not self.wireframe_mode
        return self.wireframe_mode

    def toggle_filtering(self) -> bool:
        self.nearest_filtering = not self.nearest_filtering
        set_texture_filtering(self.all_3d_textures, self.nearest_filtering)
        return self.nearest_filtering

    def toggle_guard_cones(self) -> bool:
        self.show_guard_cones = not self.show_guard_cones
        return self.show_guard_cones

    def cycle_ui_mode(self) -> int:
        self.ui_mode = (self.ui_mode % 3) + 1
        return self.ui_mode

    def get_pause_sensitivity_bar_rect(self) -> tuple[int, int, int, int]:
        """Return HUD-space bounding rect (x0, y0, x1, y1) of the pause menu camera sensitivity track."""
        cx, cy = self.hud_w // 2, self.hud_h // 2
        return (cx - 270, cy + 158, cx + 270, cy + 176)

    def _get_colored_cube(self, color_key, mat_type: int = 0) -> IndexedMesh:
        key = (round(color_key[0], 2), round(color_key[1], 2), round(color_key[2], 2), int(mat_type))
        mesh = self.unit_cubes.get(key)
        if mesh is None:
            v_out, i_out = [], []
            _append_indexed_box(
                v_out, i_out,
                (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5),
                key[:3], float(mat_type),
                world_uv=False,
            )
            mesh = IndexedMesh(np.array(v_out, dtype=np.float32), np.array(i_out, dtype=np.uint32))
            self.unit_cubes[key] = mesh
        return mesh

    def _init_ui_quad(self):
        """Build 4-vertex + 6-index EBO fullscreen rectangle (exact Lab 03 hello_rectangle pattern!)."""
        vertices = np.array([
            # pos.x, pos.y,  u, v (top-down PIL image mapped cleanly)
             1.0,  1.0,      1.0, 0.0,   # 0: top right
             1.0, -1.0,      1.0, 1.0,   # 1: bottom right
            -1.0, -1.0,      0.0, 1.0,   # 2: bottom left
            -1.0,  1.0,      0.0, 0.0,   # 3: top left
        ], dtype=np.float32)
        indices = np.array([0, 1, 3, 1, 2, 3], dtype=np.uint32)

        self.ui_vao = GL.glGenVertexArrays(1)
        self.ui_vbo, self.ui_ebo = GL.glGenBuffers(2)

        GL.glBindVertexArray(self.ui_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.ui_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW)

        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ui_ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW)

        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(8))
        GL.glEnableVertexAttribArray(1)
        GL.glBindVertexArray(0)

        self.ui_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.ui_tex)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        empty = np.zeros((self.hud_h, self.hud_w, 4), dtype=np.uint8)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, self.hud_w, self.hud_h, 0,
            GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, empty
        )

    def resize(self, width: int, height: int):
        self.width = max(1, width)
        self.height = max(1, height)
        GL.glViewport(0, 0, self.width, self.height)

    def build_level_meshes(self, static_boxes: list[AABB]):
        """Batch all static opaque architecture into one fast Indexed EBO mesh."""
        if self.static_opaque_mesh is not None:
            self.static_opaque_mesh.destroy()
        v_floats = []
        idx_list = []
        self.static_glass_boxes = []

        for box in static_boxes:
            if box.mat_type == 5:
                self.static_glass_boxes.append(box)
                continue

            height_span = float(box.max_pt[1] - box.min_pt[1])
            width_x = float(box.max_pt[0] - box.min_pt[0])
            width_z = float(box.max_pt[2] - box.min_pt[2])
            has_grip_cap = (
                box.climbable
                and box.solid
                and 0.65 <= height_span <= 4.5
                and width_x >= 0.5
                and width_z >= 0.5
                and box.mat_type not in (3, 4, 6)
            )
            if has_grip_cap:
                # Split cleanly into non-overlapping body [min_y .. max_y-0.10] + grip cap [max_y-0.10 .. max_y]
                cap_split_y = float(box.max_pt[1]) - 0.10
                body_max = (box.max_pt[0], cap_split_y, box.max_pt[2])
                cap_min = (box.min_pt[0], cap_split_y, box.min_pt[2])
                _append_indexed_box(v_floats, idx_list, box.min_pt, body_max, box.color, float(box.mat_type), world_uv=True)
                _append_indexed_box(v_floats, idx_list, cap_min, box.max_pt, (0.95, 0.72, 0.15), 3.0, world_uv=True)
            else:
                _append_indexed_box(v_floats, idx_list, box.min_pt, box.max_pt, box.color, float(box.mat_type), world_uv=True)

        v_arr = np.array(v_floats, dtype=np.float32) if v_floats else np.zeros(0, dtype=np.float32)
        i_arr = np.array(idx_list, dtype=np.uint32) if idx_list else np.zeros(0, dtype=np.uint32)
        self.static_opaque_mesh = IndexedMesh(v_arr, i_arr)

    def _bind_panel_textures(self):
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_panel_diff)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_panel_spec)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_chevron)

    def _bind_crate_textures(self):
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_crate_diff)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_crate_spec)

    def _draw_box(self, pos, scale, color, mat_type: int = 0, rot_y: float = 0.0, rot_x: float = 0.0, rot_z: float = 0.0, alpha: float = 1.0):
        cube = self._get_colored_cube(color, mat_type)
        m = model_trs(pos, rot_y=rot_y, scale=scale, rot_x=rot_x, rot_z=rot_z)
        self.world_shader.set_mat4("model", m)
        self.world_shader.set_float("uAlpha", alpha)
        cube.draw()

    def render_world(self, level, player, guards, game_time: float, show_viewmodel: bool = True, snipers=None) -> glm.mat4:
        """Render the 3D scene using PyGLM MVP matrices, EBOs, multi-textures, and OBJ models."""
        snipers = snipers or []
        GL.glViewport(0, 0, self.width, self.height)
        GL.glClearColor(0.03, 0.04, 0.065, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        # Lab 03 Wireframe inspection toggle
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE if self.wireframe_mode else GL.GL_FILL)

        eye = player.get_camera_eye()
        self.camera.sync_from_player(eye, player.yaw, player.pitch, player.camera_roll)
        view = self.camera.get_view_matrix()
        projection = self.camera.get_projection_matrix(
            player.current_fov,
            self.width / max(self.height, 1),
        )
        vp = projection * view

        self.world_shader.use()
        self.world_shader.set_mat4("view", view)
        self.world_shader.set_mat4("projection", projection)
        self.world_shader.set_vec3("uCamPos", self.camera.position)
        self.world_shader.set_float("uTime", game_time)

        in_stage4 = (-197.0 <= float(player.pos[2]) <= -152.0)
        any_alert = (
            any(g.state == "ALERT" for g in guards)
            or (in_stage4 and any(s.state == "LOCKED" for s in snipers))
            or level.lockdown_active
        )
        pulse = (0.5 + 0.5 * math.sin(game_time * 6.5)) * (0.85 if any_alert else 0.0)
        self.world_shader.set_float("uAlertPulse", pulse)

        # Upload 10 closest facility point lights
        lights = sorted(
            level.point_lights,
            key=lambda lt: float(np.sum((lt["pos"] - player.pos) ** 2)),
        )[:10]
        n_pt = len(lights)
        self.world_shader.set_int("uNumPointLights", n_pt)
        if n_pt > 0:
            pt_pos = np.zeros((16, 4), dtype=np.float32)
            pt_col = np.zeros((16, 3), dtype=np.float32)
            for idx, lt in enumerate(lights):
                pt_pos[idx, 0:3] = lt["pos"]
                pt_pos[idx, 3] = lt["radius"]
                pt_col[idx] = lt["color"]
            GL.glUniform4fv(self.world_shader._loc("uPointPosRad"), n_pt, pt_pos[:n_pt])
            GL.glUniform3fv(self.world_shader._loc("uPointColor"), n_pt, pt_col[:n_pt])

        # Upload up to 5 closest guard tactical spotlights ONLY when Guard POV Cones are enabled [V]
        active_guards = [g for g in guards if g.state != "STUNNED"]
        active_guards.sort(key=lambda g: float(np.sum((g.pos - player.pos) ** 2)))
        active_guards = active_guards[:5]
        n_sp = len(active_guards) if self.show_guard_cones else 0
        self.world_shader.set_int("uNumSpotLights", n_sp)
        if n_sp > 0:
            sp_pos = np.zeros((8, 4), dtype=np.float32)
            sp_dir = np.zeros((8, 4), dtype=np.float32)
            sp_col = np.zeros((8, 3), dtype=np.float32)
            for idx, g in enumerate(active_guards):
                beam_origin, beam_dir, beam_col = g.get_flashlight_params()
                sp_pos[idx, 0:3] = beam_origin
                sp_pos[idx, 3] = min(g.vision_range, 13.5)
                sp_dir[idx, 0:3] = beam_dir
                sp_dir[idx, 3] = math.cos(math.radians(29.0))
                sp_col[idx] = beam_col
            GL.glUniform4fv(self.world_shader._loc("uSpotPosRange"), n_sp, sp_pos[:n_sp])
            GL.glUniform4fv(self.world_shader._loc("uSpotDirCos"), n_sp, sp_dir[:n_sp])
            GL.glUniform3fv(self.world_shader._loc("uSpotColor"), n_sp, sp_col[:n_sp])

        # 1. Draw static opaque world architecture (bound with panel diffuse, specular, & chevron overlay!)
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_CULL_FACE)
        self._bind_panel_textures()
        self.world_shader.set_mat4("model", glm.mat4(1.0))
        self.world_shader.set_float("uAlpha", 1.0)
        if self.static_opaque_mesh is not None:
            self.static_opaque_mesh.draw()

        # 2. Draw retracting hydraulic bulkhead gates + non-overlapping doorframe header status lights!
        self._bind_crate_textures()
        for door in level.doors:
            vb = door.visual_bounds()
            if vb is not None:
                vmin, vmax = vb
                self._draw_box((vmin + vmax) * 0.5, vmax - vmin, door.color, mat_type=0)

            # Stationary doorframe header status bezel mounted proud (+0.03m) of lintel wall (zero Z-fighting!)
            hdr_col = (0.12, 0.95, 0.48) if not door.locked else (0.95, 0.18, 0.22)
            c_mid = (door.closed_min + door.closed_max) * 0.5
            w_span = float(door.closed_max[0] - door.closed_min[0])
            hdr_z_thickness = 0.58 if door.id != "cell_door" else 0.38
            hdr_pos = (float(c_mid[0]), float(door.closed_max[1]) + 0.14, float(c_mid[2]))
            self._draw_box(hdr_pos, (min(w_span * 0.62, 1.35), 0.12, hdr_z_thickness), hdr_col, mat_type=4)

        # 2b. Draw Stage 5 Kinematic Moving Platforms, non-overlapping glow trim, & guide tracks
        self._bind_panel_textures()
        for mp in getattr(level, "moving_platforms", ()):
            cur_min = mp.start_min + mp.offset
            cur_max = mp.start_max + mp.offset
            mc = (cur_min + cur_max) * 0.5
            msz = cur_max - cur_min
            sx, sy, sz_len = float(msz[0]), float(msz[1]), float(msz[2])

            # Main moving deck
            self._draw_box(mc, msz, mp.color, mat_type=1)

            # Flush non-overlapping perimeter glow trim & underside thruster pad
            trim_y = float(cur_max[1]) - 0.11
            self._draw_box((float(cur_min[0]) - 0.032, trim_y, float(mc[2])), (0.06, 0.14, max(0.2, sz_len - 0.02)), mp.accent_color, mat_type=4)
            self._draw_box((float(cur_max[0]) + 0.032, trim_y, float(mc[2])), (0.06, 0.14, max(0.2, sz_len - 0.02)), mp.accent_color, mat_type=4)
            self._draw_box((float(mc[0]), trim_y, float(cur_min[2]) - 0.032), (max(0.2, sx - 0.02), 0.14, 0.06), mp.accent_color, mat_type=4)
            self._draw_box((float(mc[0]), trim_y, float(cur_max[2]) + 0.032), (max(0.2, sx - 0.02), 0.14, 0.06), mp.accent_color, mat_type=4)
            self._draw_box((float(mc[0]), float(cur_min[1]) - 0.055, float(mc[2])), (sx * 0.52, 0.10, sz_len * 0.52), mp.accent_color, mat_type=4)

            # Static guide track & glowing endpoint bumpers
            c0, c1 = mp.track_endpoints()
            dx, dy, dz = float(c1[0] - c0[0]), float(c1[1] - c0[1]), float(c1[2] - c0[2])
            horiz = math.hypot(dx, dz)
            if horiz < 0.05:
                y_bot = float(mp.start_min[1]) - 0.10
                y_top = float(mp.start_max[1] + mp.travel_offset[1]) + 0.12
                y_mid = 0.5 * (y_bot + y_top)
                rail_h = max(0.3, y_top - y_bot)
                rail_z = float(mp.start_max[2]) + 0.24
                for rx in (float(c0[0]) - 0.95, float(c0[0]) + 0.95):
                    self._draw_box((rx, y_mid, rail_z), (0.12, rail_h, 0.12), (0.14, 0.18, 0.24), mat_type=0)
                    self._draw_box((rx, y_bot + 0.07, rail_z), (0.20, 0.14, 0.20), mp.accent_color, mat_type=4)
                    self._draw_box((rx, y_top - 0.07, rail_z), (0.20, 0.14, 0.20), mp.accent_color, mat_type=4)
            else:
                rail_drop = sy * 0.5 + 0.19
                p0 = np.array([float(c0[0]), float(c0[1]) - rail_drop, float(c0[2])], dtype=np.float32)
                p1 = np.array([float(c1[0]), float(c1[1]) - rail_drop, float(c1[2])], dtype=np.float32)
                mid = (p0 + p1) * 0.5
                dist = max(0.1, float(np.linalg.norm(p1 - p0)))
                ry = math.atan2(-dz, dx)
                rz = math.atan2(dy, horiz)
                self._draw_box(mid, (dist, 0.12, 0.14), (0.14, 0.18, 0.24), mat_type=0, rot_y=ry, rot_z=rz)
                self._draw_box(p0, (0.22, 0.22, 0.26), mp.accent_color, mat_type=4)
                self._draw_box(p1, (0.22, 0.22, 0.26), mp.accent_color, mat_type=4)

        # 3. Draw dropped magnetic keycard & Cipher's note
        if not level.keycard_collected:
            kp = level.keycard_pos
            bob = 0.06 * math.sin(game_time * 3.8)
            self._draw_box(
                (kp[0], kp[1] + 0.16 + bob, kp[2]),
                (0.28, 0.03, 0.18),
                (1.0, 0.82, 0.18),
                mat_type=4,
                rot_y=game_time * 2.2,
                rot_z=0.35,
            )
            self._draw_box(
                (kp[0] - 0.28, kp[1] + 0.02, kp[2] + 0.12),
                (0.24, 0.02, 0.30),
                (0.25, 0.88, 1.0),
                mat_type=4,
                rot_y=0.4,
            )

        # 4. Draw story data terminals + Spinning Wavefront .OBJ Eidolon Holo-Cores!
        for term in level.terminals:
            tp = term["pos"]
            tyaw = term.get("yaw", 0.0)
            hacked = term["read"]
            self._bind_crate_textures()
            self._draw_box((tp[0], tp[1] + 0.52, tp[2]), (0.85, 1.04, 0.58), (0.28, 0.33, 0.42), mat_type=0, rot_y=tyaw)
            scr_col = (0.14, 0.95, 0.55) if hacked else (0.12, 0.82, 1.0)
            self._draw_box(
                (tp[0], tp[1] + 1.26, tp[2]),
                (0.76, 0.46, 0.08),
                scr_col,
                mat_type=4,
                rot_y=tyaw,
                rot_x=-0.22,
            )
            # Render loaded Wavefront .OBJ + .MTL Holographic Eidolon Torus & Emitter atop each terminal!
            core_model = model_trs(
                (tp[0], tp[1] + 1.65 + 0.05 * math.sin(game_time * 2.5), tp[2]),
                rot_y=game_time * 1.4,
                rot_x=0.35 * math.sin(game_time * 0.9),
                scale=(0.85, 0.85, 0.85),
            )
            self.world_shader.set_mat4("model", core_model)
            self.world_shader.set_float("uAlpha", 1.0)
            self.eidolon_obj.draw(self.tex_crate_diff, self.tex_crate_spec)

        # 5. Draw Surface Extraction Beacon + Giant .OBJ Eidolon Core
        self._bind_panel_textures()
        ep = level.extraction_pos
        beacon_col = (0.15, 1.0, 0.58) if level.all_terminals_read() else (0.95, 0.55, 0.12)
        for ring_i in range(3):
            ry = ep[1] + 0.05 + ((game_time * 0.9 + ring_i * 0.85) % 2.4)
            rscale = 2.1 - 0.25 * ring_i
            m_ring = model_trs((ep[0], ry, ep[2]), rot_y=game_time, scale=(rscale, 1.0, rscale))
            self.world_shader.set_mat4("model", m_ring)
            self.ring_mesh.draw()
        self._draw_box((ep[0], ep[1] + 2.8, ep[2]), (0.28, 5.6, 0.28), beacon_col, mat_type=4)

        ext_core_m = model_trs(
            (ep[0], ep[1] + 2.2, ep[2]),
            rot_y=-game_time * 1.8,
            scale=(2.6, 2.6, 2.6),
        )
        self.world_shader.set_mat4("model", ext_core_m)
        self.eidolon_obj.draw(self.tex_crate_diff, self.tex_crate_spec)

        # 6. Draw articulated 3D Guards & Stage 4 Overwatch Snipers
        self._bind_panel_textures()
        for g in guards:
            self._render_guard(g, game_time)
        for s in snipers:
            self._render_sniper(s, game_time)

        # 7. Draw thrown distraction bolts & stun / rail-sniper projectiles
        for bolt in level.distraction_bolts:
            self._draw_box(bolt["pos"], (0.11, 0.11, 0.18), (0.25, 0.92, 1.0), mat_type=4, rot_y=game_time * 8.0)

        for proj_b in level.enemy_projectiles:
            if proj_b.get("kind") == "sniper":
                self._draw_box(proj_b["pos"], (0.09, 0.09, 0.92), (1.0, 0.42, 0.12), mat_type=4, rot_y=-proj_b["yaw"])
            else:
                self._draw_box(proj_b["pos"], (0.14, 0.14, 0.34), (1.0, 0.18, 0.22), mat_type=4, rot_y=-proj_b["yaw"])

        # 8. First-Person Kinetic Runner Gloves
        if show_viewmodel:
            self._render_first_person_hands(player, eye, game_time)

        # 9. Translucent pass: Containment glass, sound ripples, & volumetric flashlight cones
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glDisable(GL.GL_CULL_FACE)

        for box in self.static_glass_boxes:
            self._draw_box(box.center, box.size, box.color, mat_type=5, alpha=0.34)

        if not level.keycard_collected:
            kp = level.keycard_pos
            s = 0.55 + 0.12 * math.sin(game_time * 4.0)
            m_ring = model_trs((kp[0], kp[1] + 0.03, kp[2]), scale=(s, 1.0, s))
            self.world_shader.set_mat4("model", m_ring)
            self.world_shader.set_float("uAlpha", 0.78)
            self.ring_mesh.draw()

        for rip in level.sound_ripples:
            prog = 1.0 - (rip["ttl"] / rip["max_ttl"])
            rad = rip["max_radius"] * (0.15 + 0.85 * prog)
            m_ring = model_trs((rip["pos"][0], rip["pos"][1] + 0.04, rip["pos"][2]), scale=(rad, 1.0, rad))
            self.world_shader.set_mat4("model", m_ring)
            self.world_shader.set_float("uAlpha", max(0.05, (1.0 - prog) * 0.65))
            self.ring_mesh.draw()

        if self.show_guard_cones:
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
            for g in active_guards:
                beam_origin, _, _ = g.get_flashlight_params()
                cone_len = min(g.vision_range * 0.68, 11.5)
                cone_rad = cone_len * math.tan(math.radians(23.0))
                m_cone = model_trs(
                    beam_origin,
                    rot_y=-g.look_yaw,
                    rot_x=g.look_pitch,
                    scale=(cone_rad, cone_rad, cone_len),
                )
                self.world_shader.set_mat4("model", m_cone)
                alpha_cone = 0.12 if g.state == "ALERT" else (0.09 if g.state in ("SEARCHING", "SUSPICIOUS") else 0.065)
                self.world_shader.set_float("uAlpha", alpha_cone)
                self.cone_mesh.draw()

        # Render Stage 4 Overwatch Sniper 3D Laser Sightlines (strictly while player is in Stage 4)
        if snipers and in_stage4:
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
            for s in snipers:
                locked = (s.state == "LOCKED")
                beam_col = (1.0, 0.12, 0.16) if locked else (1.0, 0.30, 0.14)
                beam_alpha = 0.72 if locked else 0.38
                thick = 0.040 if locked else 0.026
                mid = (s.laser_start + s.laser_end) * 0.5
                self._draw_box(
                    mid,
                    (thick, thick, max(0.2, s.laser_len)),
                    beam_col,
                    mat_type=4,
                    rot_y=-s.look_yaw,
                    rot_x=s.look_pitch,
                    alpha=beam_alpha,
                )
                self._draw_box(
                    s.laser_end,
                    (0.11, 0.11, 0.11),
                    beam_col,
                    mat_type=4,
                    alpha=min(0.92, beam_alpha + 0.25),
                )

        # Restore fill mode before 2D HUD pass!
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_CULL_FACE)

        return vp

    def _render_guard(self, g, game_time: float):
        pos = g.pos
        ry = -g.body_yaw
        head_ry = -g.look_yaw

        if g.state == "STUNNED":
            self._draw_box((pos[0], pos[1] + 0.22, pos[2]), (0.58, 0.34, 1.45), (0.20, 0.23, 0.30), mat_type=0, rot_y=ry)
            self._draw_box((pos[0], pos[1] + 0.42, pos[2]), (0.28, 0.12, 0.28), (0.20, 0.55, 0.95), mat_type=4, rot_y=ry)
            return

        visor_map = {
            "PATROL": (0.15, 0.88, 1.0),
            "LOOKOUT": (0.22, 0.95, 0.85),
            "SUSPICIOUS": (1.0, 0.82, 0.12),
            "SEARCHING": (1.0, 0.46, 0.08),
            "ALERT": (1.0, 0.12, 0.16),
        }
        visor_col = visor_map.get(g.state, (0.2, 0.9, 1.0))
        armor_dark = (0.18, 0.21, 0.27)
        armor_plate = (0.28, 0.32, 0.40)

        fwd = forward_from_angles(g.body_yaw, 0.0)
        right = np.array([math.cos(g.body_yaw), 0.0, math.sin(g.body_yaw)], dtype=np.float32)
        swing = math.sin(g.walk_phase) * 0.46 * g.anim_blend
        bob_walk = abs(math.cos(g.walk_phase)) * 0.035 * g.anim_blend
        breath = math.sin(game_time * 2.4 + g.id) * 0.012
        crouch_drop = g.crouch_lean * 0.14
        torso_lean = -0.16 * g.crouch_lean - 0.06 * g.anim_blend

        # Articulated thighs/legs with natural stride
        for side, s_mult in ((-0.15, 1.0), (0.15, -1.0)):
            leg_pos = pos + right * side + np.array([0.0, 0.43 - crouch_drop * 0.35, 0.0], dtype=np.float32) + fwd * (swing * s_mult * 0.20)
            self._draw_box(leg_pos, (0.18, 0.84 - crouch_drop * 0.25, 0.21), armor_dark, mat_type=0, rot_y=ry, rot_x=swing * s_mult)

        # Torso + shoulder pauldrons with breathing & combat lean
        torso_pos = pos + np.array([0.0, 1.13 - crouch_drop + bob_walk + breath, 0.0], dtype=np.float32)
        self._draw_box(torso_pos, (0.48, 0.62, 0.29), armor_plate, mat_type=0, rot_y=ry, rot_x=torso_lean)
        for p_side in (-0.29, 0.29):
            sh_pos = torso_pos + right * p_side + np.array([0.0, 0.22, 0.0], dtype=np.float32)
            self._draw_box(sh_pos, (0.15, 0.16, 0.24), armor_dark, mat_type=0, rot_y=ry)

        chest_pos = torso_pos + fwd * 0.155
        self._draw_box(chest_pos, (0.20, 0.12, 0.04), visor_col, mat_type=4, rot_y=ry)

        # Left support arm swings naturally during patrol, braces rifle when raised!
        l_arm_pitch = (-swing * 0.65) * (1.0 - g.rifle_raise) + 0.62 * g.rifle_raise
        l_arm_pos = torso_pos - right * 0.30 + fwd * (0.08 + 0.14 * g.rifle_raise) + np.array([0.0, 0.02, 0.0], dtype=np.float32)
        self._draw_box(l_arm_pos, (0.13, 0.48, 0.16), armor_dark, mat_type=0, rot_y=ry, rot_x=l_arm_pitch)

        r_arm_pitch = 0.28 + 0.44 * g.rifle_raise
        r_arm_pos = torso_pos + right * 0.28 + fwd * 0.16 + np.array([0.0, 0.02, 0.0], dtype=np.float32)
        self._draw_box(r_arm_pos, (0.13, 0.48, 0.16), armor_dark, mat_type=0, rot_y=head_ry, rot_x=r_arm_pitch)

        # Tactical Stun Carbine + physical glowing Weapon Flashlight Lens at cone origin!
        head_fwd = forward_from_angles(g.look_yaw, g.look_pitch)
        rifle_pos = pos + right * 0.18 + head_fwd * 0.36 + np.array([0.0, 1.20 - crouch_drop + bob_walk, 0.0], dtype=np.float32)
        self._draw_box(rifle_pos, (0.09, 0.12, 0.56), (0.11, 0.13, 0.17), mat_type=0, rot_y=head_ry, rot_x=g.look_pitch)
        if self.show_guard_cones:
            emitter_pos, _, beam_col = g.get_flashlight_params()
            self._draw_box(emitter_pos, (0.06, 0.06, 0.06), beam_col, mat_type=4, rot_y=head_ry, rot_x=g.look_pitch)

        head_pos = pos + np.array([0.0, 1.61 - crouch_drop + bob_walk + breath, 0.0], dtype=np.float32)
        self._draw_box(head_pos, (0.29, 0.29, 0.31), armor_plate, mat_type=0, rot_y=head_ry, rot_x=g.look_pitch * 0.5)
        visor_pos = head_pos + forward_from_angles(g.look_yaw, g.look_pitch * 0.5) * 0.155 + np.array([0.0, 0.02, 0.0], dtype=np.float32)
        self._draw_box(visor_pos, (0.25, 0.08, 0.05), visor_col, mat_type=4, rot_y=head_ry, rot_x=g.look_pitch * 0.5)

    def _render_sniper(self, s, game_time: float):
        """Render Stage 4 Overwatch Marksman with crimson cloak, scope optic, & long-barrel rail rifle."""
        pos = s.pos
        ry = -s.body_yaw
        head_ry = -s.look_yaw
        locked = (s.state == "LOCKED")
        visor_col = (1.0, 0.12, 0.16) if locked else (1.0, 0.45, 0.14)
        cloak_dark = (0.14, 0.15, 0.20)
        armor_crimson = (0.34, 0.18, 0.22)
        breath = math.sin(game_time * 2.0 + s.id) * 0.010

        fwd = forward_from_angles(s.body_yaw, 0.0)
        right = np.array([math.cos(s.body_yaw), 0.0, math.sin(s.body_yaw)], dtype=np.float32)

        # Braced wide marksman stance legs
        for side in (-0.17, 0.17):
            leg_pos = pos + right * side + np.array([0.0, 0.42, 0.0], dtype=np.float32)
            self._draw_box(leg_pos, (0.19, 0.82, 0.22), cloak_dark, mat_type=0, rot_y=ry)

        # Torso + sniper cloak mantle & crimson shoulder pauldrons
        torso_pos = pos + np.array([0.0, 1.11 + breath, 0.0], dtype=np.float32)
        self._draw_box(torso_pos, (0.48, 0.60, 0.30), armor_crimson, mat_type=0, rot_y=ry, rot_x=-0.10)
        for p_side in (-0.30, 0.30):
            sh_pos = torso_pos + right * p_side + np.array([0.0, 0.21, 0.0], dtype=np.float32)
            self._draw_box(sh_pos, (0.17, 0.17, 0.26), cloak_dark, mat_type=0, rot_y=ry)

        # Both arms bracing the long-barrel rail sniper rifle
        aim_fwd = forward_from_angles(s.look_yaw, s.look_pitch)
        l_arm_pos = torso_pos - right * 0.22 + aim_fwd * 0.28 + np.array([0.0, 0.08, 0.0], dtype=np.float32)
        r_arm_pos = torso_pos + right * 0.24 + aim_fwd * 0.18 + np.array([0.0, 0.06, 0.0], dtype=np.float32)
        self._draw_box(l_arm_pos, (0.13, 0.46, 0.16), cloak_dark, mat_type=0, rot_y=head_ry, rot_x=0.72)
        self._draw_box(r_arm_pos, (0.13, 0.46, 0.16), cloak_dark, mat_type=0, rot_y=head_ry, rot_x=0.68)

        # Long-barrel Overwatch Rail-Sniper Rifle + illuminated Precision Scope Optic
        rifle_pos = pos + right * 0.16 + aim_fwd * 0.54 + np.array([0.0, 1.32 + breath, 0.0], dtype=np.float32)
        self._draw_box(rifle_pos, (0.08, 0.11, 1.06), (0.09, 0.11, 0.15), mat_type=0, rot_y=head_ry, rot_x=s.look_pitch)
        scope_pos = rifle_pos + np.array([0.0, 0.09, 0.0], dtype=np.float32) - aim_fwd * 0.12
        self._draw_box(scope_pos, (0.06, 0.06, 0.30), (0.18, 0.20, 0.26), mat_type=0, rot_y=head_ry, rot_x=s.look_pitch)
        glint_pos = s.get_muzzle_pos()
        self._draw_box(glint_pos, (0.07, 0.07, 0.07), visor_col, mat_type=4, rot_y=head_ry, rot_x=s.look_pitch)

        # Marksman hood + single high-power cybernetic sniper optic lens
        head_pos = pos + np.array([0.0, 1.56 + breath, 0.0], dtype=np.float32)
        self._draw_box(head_pos, (0.30, 0.29, 0.32), cloak_dark, mat_type=0, rot_y=head_ry, rot_x=s.look_pitch * 0.5)
        optic_pos = head_pos + forward_from_angles(s.look_yaw, s.look_pitch * 0.5) * 0.16 + right * 0.06 + np.array([0.0, 0.02, 0.0], dtype=np.float32)
        self._draw_box(optic_pos, (0.12, 0.10, 0.06), visor_col, mat_type=4, rot_y=head_ry, rot_x=s.look_pitch * 0.5)

    def _render_first_person_hands(self, player, eye: np.ndarray, game_time: float):
        fwd = forward_from_angles(player.yaw, player.pitch)
        right = np.array([math.cos(player.yaw), 0.0, math.sin(player.yaw)], dtype=np.float32)
        up = normalize(np.cross(right, fwd))
        ry = -player.yaw

        glove_col = (0.16, 0.20, 0.26)
        trim_col = (0.12, 0.88, 1.0)

        if player.is_mantling:
            prog = player.mantle_timer / max(player.mantle_duration, 0.01)
            lift = math.sin(prog * math.pi) * 0.14
            for s in (-0.22, 0.22):
                hp = eye + fwd * 0.42 + right * s - up * (0.22 - lift)
                self._draw_box(hp, (0.11, 0.08, 0.28), glove_col, mat_type=0, rot_y=ry)
                self._draw_box(hp + up * 0.045, (0.08, 0.02, 0.12), trim_col, mat_type=4, rot_y=ry)
        elif player.is_wall_running:
            side = -0.32 if player.wall_side < 0 else 0.32
            jit = 0.015 * math.sin(game_time * 24.0)
            hp = eye + fwd * 0.44 + right * side - up * (0.16 + jit)
            self._draw_box(hp, (0.10, 0.09, 0.28), glove_col, mat_type=0, rot_y=ry)
            self._draw_box(hp + up * 0.05, (0.08, 0.02, 0.14), trim_col, mat_type=4, rot_y=ry)
        elif player.is_sliding:
            hp = eye + fwd * 0.46 - right * 0.24 - up * 0.24
            self._draw_box(hp, (0.10, 0.08, 0.28), glove_col, mat_type=0, rot_y=ry)
        elif player.is_sprinting and player.on_ground:
            bob_l = math.sin(player.bob_phase) * 0.06
            bob_r = -bob_l
            for s, b in ((-0.28, bob_l), (0.28, bob_r)):
                hp = eye + fwd * (0.38 + b * 0.5) + right * s - up * (0.28 - abs(b) * 0.4)
                self._draw_box(hp, (0.09, 0.08, 0.24), glove_col, mat_type=0, rot_y=ry)

    def render_hud(self, hud_state: dict, force_refresh: bool = False):
        """Render crisp sci-fi HUD onto an EBO quad using glDrawElements."""
        mode = hud_state["mode"]
        player = hud_state["player"]
        level = hud_state["level"]
        guards = hud_state["guards"]
        vp = hud_state["vp"]
        game_time = hud_state["time"]

        # Mode 3 ([1] key): Completely hide all gameplay UI during PLAYING mode!
        if mode == "PLAYING" and self.ui_mode == 3:
            return

        self._hud_frame_counter += 1
        modal_sig = (
            mode,
            self.ui_mode,
            self.show_guard_cones,
            player.sprint_toggle_mode,
            round(player.camera_sensitivity, 3),
            bool(hud_state.get("dragging_sens", False)),
            hud_state.get("music_on", True),
            id(hud_state.get("active_terminal")),
            hud_state.get("death_reason", ""),
            self.wireframe_mode,
            self.nearest_filtering,
        )
        need_upload = force_refresh or (modal_sig != self._last_hud_signature)
        if not need_upload and mode == "PLAYING":
            need_upload = (self._hud_frame_counter % 2 == 0)

        if need_upload:
            self._last_hud_signature = modal_sig
            img = Image.new("RGBA", (self.hud_w, self.hud_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            if player.health < 100.0:
                dmg_alpha = int(min(135, (100.0 - player.health) * 2.0))
                draw.rectangle([0, 0, self.hud_w, 16], fill=(235, 35, 45, dmg_alpha))
                draw.rectangle([0, self.hud_h - 16, self.hud_w, self.hud_h], fill=(235, 35, 45, dmg_alpha))
                draw.rectangle([0, 0, 16, self.hud_h], fill=(235, 35, 45, dmg_alpha))
                draw.rectangle([self.hud_w - 16, 0, self.hud_w, self.hud_h], fill=(235, 35, 45, dmg_alpha))
            elif player.visibility < 0.55 and mode == "PLAYING":
                draw.rectangle([0, 0, self.hud_w, 8], fill=(18, 160, 210, 55))
                draw.rectangle([0, self.hud_h - 8, self.hud_w, self.hud_h], fill=(18, 160, 210, 55))

            if mode == "PLAYING":
                self._draw_playing_hud(draw, hud_state, player, level, guards, vp, game_time)
            elif mode == "TERMINAL":
                self._draw_playing_hud(draw, hud_state, player, level, guards, vp, game_time)
                self._draw_terminal_modal(draw, hud_state["active_terminal"])
            elif mode == "TITLE":
                self._draw_title_modal(draw)
            elif mode == "PAUSED":
                self._draw_pause_modal(draw, hud_state)
            elif mode == "CAUGHT":
                self._draw_caught_modal(draw, hud_state)
            elif mode == "VICTORY":
                self._draw_victory_modal(draw, hud_state)

            raw = img.tobytes()
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.ui_tex)
            GL.glTexSubImage2D(
                GL.GL_TEXTURE_2D, 0, 0, 0, self.hud_w, self.hud_h,
                GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw
            )

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

        self.ui_shader.use()
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.ui_tex)
        GL.glBindVertexArray(self.ui_vao)
        GL.glDrawElements(GL.GL_TRIANGLES, 6, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)

        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_CULL_FACE)

    def _draw_playing_hud(self, draw: ImageDraw.ImageDraw, hud_state, player, level, guards, vp, game_time: float):
        cx, cy = self.hud_w // 2, self.hud_h // 2

        # Tactical Recon Zoom scope brackets when scrolled in (Camera.zoom_offset < -2)
        if self.camera.zoom_offset < -2.0:
            z_pct = int(round(75.0 / max(30.0, 75.0 + self.camera.zoom_offset) * 10) / 10.0 * 10) / 10.0
            draw.rounded_rectangle([cx - 190, cy - 125, cx + 190, cy + 125], radius=14, outline=(75, 235, 255, 130), width=2)
            draw.text((cx + 125, cy + 98), f"ZOOM {z_pct:.1f}x", font=self.fonts["xs"], fill=(95, 240, 255, 225))

        spread = int(4 + min(12.0, player.horizontal_speed() * 0.9))
        ret_col = (50, 235, 255, 220) if (player.is_wall_running or player.can_ledge_hint) else (225, 240, 255, 195)
        draw.line([(cx - spread - 6, cy), (cx - spread, cy)], fill=ret_col, width=2)
        draw.line([(cx + spread, cy), (cx + spread + 6, cy)], fill=ret_col, width=2)
        draw.line([(cx, cy - spread - 6), (cx, cy - spread)], fill=ret_col, width=2)
        draw.line([(cx, cy + spread), (cx, cy + spread + 6)], fill=ret_col, width=2)
        draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=ret_col)

        hspeed = player.horizontal_speed()
        if hspeed > 8.2:
            intensity = int(min(115, (hspeed - 8.2) * 26))
            for i in range(12):
                ang = (i / 12.0) * math.tau + (game_time * 0.4)
                r0 = 330 + (i % 3) * 35
                r1 = 560
                x0, y0 = cx + math.cos(ang) * r0 * 1.35, cy + math.sin(ang) * r0 * 0.85
                x1, y1 = cx + math.cos(ang) * r1 * 1.35, cy + math.sin(ang) * r1 * 0.85
                draw.line([(x0, y0), (x1, y1)], fill=(90, 235, 255, intensity), width=2)

        # Top-Left Mission Objective & Investigation Progress Panel
        draw.rounded_rectangle([20, 18, 444, 112], radius=8, fill=(10, 16, 26, 195), outline=(45, 195, 235, 160), width=2)
        zone_name = level.get_zone_name(player.pos)
        draw.text((34, 26), f"SECTOR // {zone_name}", font=self.fonts["xs"], fill=(90, 215, 255, 240))
        obj_title, obj_target = level.get_current_objective()
        draw.text((34, 46), f"{obj_title}", font=self.fonts["sm_b"], fill=(240, 248, 255, 255))

        read_cnt = sum(1 for t in level.terminals if t["read"])
        key_txt = "KEYCARD: ACQUIRED" if level.keycard_collected else "KEYCARD: MISSING"
        key_col = (70, 240, 145, 245) if level.keycard_collected else (255, 195, 65, 245)
        draw.text((34, 76), f"DOSSIERS: {read_cnt}/3", font=self.fonts["xs"], fill=(195, 220, 245, 235))
        draw.text((195, 76), key_txt, font=self.fonts["xs"], fill=key_col)

        # Top-Right CS352 Render Telemetry Pill (Shown in UI Mode 1 only; hidden in Mode 2!)
        if self.ui_mode == 1:
            filt_lbl = "NEAREST" if self.nearest_filtering else "MIPMAP"
            wf_lbl = "WIRE" if self.wireframe_mode else "FILL"
            draw.rounded_rectangle([self.hud_w - 232, 18, self.hud_w - 20, 54], radius=7, fill=(10, 16, 26, 185), outline=(55, 165, 205, 140), width=1)
            draw.text((self.hud_w - 216, 29), f"[F1]{wf_lbl}  [F2]{filt_lbl}", font=self.fonts["xs"], fill=(150, 220, 245, 225))

        # 3D Projected Objective Waypoint Marker
        if hud_state.get("show_waypoint", True) and obj_target is not None:
            wx, wy, in_front = project_to_screen(obj_target, vp, self.hud_w, self.hud_h)
            dist = float(np.linalg.norm(obj_target - player.pos))
            margin = 55
            if not in_front:
                wx = self.hud_w - margin if wx > cx else margin
                wy = min(max(wy, margin), self.hud_h - margin)
            else:
                wx = min(max(wx, margin), self.hud_w - margin)
                wy = min(max(wy, margin), self.hud_h - margin)

            d_sz = 9
            pts = [(wx, wy - d_sz), (wx + d_sz, wy), (wx, wy + d_sz), (wx - d_sz, wy)]
            draw.polygon(pts, fill=(40, 230, 255, 190), outline=(255, 255, 255, 230))
            draw.text((wx - 18, wy + 13), f"{dist:.0f}m", font=self.fonts["xs"], fill=(140, 240, 255, 235))

        # Guard 3D World Overhead Icons, Discoverable Takedown Prompts, & Directional Radar Arcs
        global_state = "CLEAR"
        for g in guards:
            if g.state == "STUNNED":
                continue
            if g.state == "ALERT":
                global_state = "ALERT"
            elif g.state == "SEARCHING" and global_state != "ALERT":
                global_state = "SEARCHING"
            elif g.state == "SUSPICIOUS" and global_state == "CLEAR":
                global_state = "SUSPICIOUS"

            dist_g = float(np.linalg.norm(g.pos - player.pos))
            head_top = g.pos + np.array([0.0, 2.12, 0.0], dtype=np.float32)
            gx, gy, g_front = project_to_screen(head_top, vp, self.hud_w, self.hud_h)

            if g_front and 30 <= gx <= self.hud_w - 30 and 30 <= gy <= self.hud_h - 30:
                if g.can_be_taken_down(player):
                    badge, bcol, hw = "[F] SILENT TAKEDOWN", (75, 255, 175, 250), 86
                    draw.rounded_rectangle([gx - hw, gy - 14, gx + hw, gy + 12], radius=5, fill=(8, 28, 24, 225), outline=bcol, width=2)
                    draw.text((gx - hw + 10, gy - 9), badge, font=self.fonts["xs"], fill=bcol)
                elif g.can_show_takedown_hint(player):
                    badge, bcol, hw = "SNEAK BEHIND -> [F] TAKEDOWN", (95, 225, 255, 215), 112
                    draw.rounded_rectangle([gx - hw, gy - 14, gx + hw, gy + 12], radius=5, fill=(10, 18, 28, 190), outline=bcol, width=1)
                    draw.text((gx - hw + 10, gy - 9), badge, font=self.fonts["xs"], fill=bcol)
                elif (g.suspicion > 0.08 or g.state in ("SUSPICIOUS", "SEARCHING", "ALERT")) and dist_g < 36.0:
                    if g.state == "ALERT":
                        badge, bcol = "!! HOSTILE !!", (255, 55, 65, 245)
                    elif g.state == "SEARCHING":
                        badge, bcol = "? SEARCHING", (255, 145, 35, 240)
                    else:
                        pct = int(g.suspicion * 100)
                        badge, bcol = f"? {pct}%", (255, 215, 45, 235)
                    draw.rounded_rectangle([gx - 48, gy - 14, gx + 48, gy + 12], radius=5, fill=(12, 16, 24, 195), outline=bcol, width=2)
                    draw.text((gx - 40, gy - 9), badge, font=self.fonts["xs"], fill=bcol)

            if (g.suspicion > 0.08 or g.state in ("SUSPICIOUS", "SEARCHING", "ALERT")) and dist_g < 36.0:
                to_g = g.pos - player.pos
                ang_world = math.atan2(float(to_g[0]), float(-to_g[2]))
                rel_ang = ang_world - player.yaw
                ix = cx + math.sin(rel_ang) * 115
                iy = cy - math.cos(rel_ang) * 115
                icol = (255, 55, 65, 225) if g.state == "ALERT" else (255, 195, 40, int(100 + 140 * g.suspicion))
                draw.ellipse([ix - 6, iy - 6, ix + 6, iy + 6], fill=icol)

        # Stage 4 Sniper Overwatch HUD Lock-On Badges & Directional Radar Indicators
        in_stage4_hud = (-197.0 <= float(player.pos[2]) <= -152.0)
        for s in (hud_state.get("snipers", []) if in_stage4_hud else []):
            dist_s = float(np.linalg.norm(s.pos - player.pos))
            if dist_s > 48.0:
                continue
            if s.state == "LOCKED":
                global_state = "SNIPER"
                head_top = s.pos + np.array([0.0, 2.08, 0.0], dtype=np.float32)
                sx, sy, s_front = project_to_screen(head_top, vp, self.hud_w, self.hud_h)
                if s_front and 30 <= sx <= self.hud_w - 30 and 30 <= sy <= self.hud_h - 30:
                    badge, bcol = "!! SNIPER SIGHT !!", (255, 50, 60, 250)
                    draw.rounded_rectangle([sx - 64, sy - 14, sx + 64, sy + 12], radius=5, fill=(24, 10, 14, 215), outline=bcol, width=2)
                    draw.text((sx - 54, sy - 9), badge, font=self.fonts["xs"], fill=bcol)

                to_s = s.pos - player.pos
                ang_world = math.atan2(float(to_s[0]), float(-to_s[2]))
                rel_ang = ang_world - player.yaw
                ix = cx + math.sin(rel_ang) * 115
                iy = cy - math.cos(rel_ang) * 115
                draw.polygon([(ix, iy - 8), (ix + 7, iy + 6), (ix - 7, iy + 6)], fill=(255, 45, 55, 240))

        # Top-Middle Stealth Banner (Shown in UI Mode 1 only; hidden in Mode 2!)
        if self.ui_mode == 1:
            banner_styles = {
                "CLEAR": ("STEALTH: UNDETECTED", (45, 225, 165, 220)),
                "SUSPICIOUS": ("CAUTION: GUARD INVESTIGATING", (255, 210, 50, 240)),
                "SEARCHING": ("EVASION: SQUAD SEARCHING SECTOR", (255, 140, 35, 245)),
                "ALERT": ("COMBAT ALERT: BREAK LINE OF SIGHT!", (255, 55, 65, 255)),
                "SNIPER": ("SNIPER LOCK: HIDE BEHIND COVER WALLS!", (255, 48, 58, 255)),
            }
            b_txt, b_col = banner_styles[global_state]
            draw.rounded_rectangle([cx - 175, 18, cx + 175, 54], radius=7, fill=(10, 15, 24, 200), outline=b_col, width=2)
            draw.text((cx - 156, 27), b_txt, font=self.fonts["sm_b"], fill=b_col)

        # Bottom-Left Stealth & Shield Panel (Visible in Mode 1 & Mode 2)
        draw.rounded_rectangle([22, self.hud_h - 122, 345, self.hud_h - 20], radius=8, fill=(10, 16, 26, 195), outline=(50, 140, 185, 150), width=2)

        draw.text((36, self.hud_h - 110), "SUIT SHIELD", font=self.fonts["xs"], fill=(180, 215, 240, 230))
        hp_w = int(165 * max(0.0, min(1.0, player.health / 100.0)))
        hp_col = (55, 230, 155, 235) if player.health > 45 else (255, 70, 75, 245)
        draw.rectangle([138, self.hud_h - 108, 303, self.hud_h - 95], fill=(28, 38, 52, 220))
        if hp_w > 0:
            draw.rectangle([138, self.hud_h - 108, 138 + hp_w, self.hud_h - 95], fill=hp_col)

        draw.text((36, self.hud_h - 84), "VISIBILITY", font=self.fonts["xs"], fill=(180, 215, 240, 230))
        vis_w = int(165 * max(0.0, min(1.0, player.visibility)))
        vis_col = (55, 215, 255, 235) if player.visibility < 0.55 else (255, 205, 65, 235)
        draw.rectangle([138, self.hud_h - 82, 303, self.hud_h - 69], fill=(28, 38, 52, 220))
        if vis_w > 0:
            draw.rectangle([138, self.hud_h - 82, 138 + vis_w, self.hud_h - 69], fill=vis_col)

        bolt_ready = player.decoy_cooldown <= 0.0
        bolt_str = "[Q] DECOY: READY" if bolt_ready else f"[Q] DECOY: {player.decoy_cooldown:.1f}s"
        bolt_col = (85, 240, 255, 240) if bolt_ready else (140, 160, 180, 200)
        draw.text((36, self.hud_h - 52), f"{bolt_str}  |  [F] TAKEDOWN", font=self.fonts["xs"], fill=bolt_col)

        # Lower-Right Parkour Kinetic Telemetry (Shown in UI Mode 1 only; hidden in Mode 2!)
        if self.ui_mode == 1:
            draw.rounded_rectangle([self.hud_w - 348, self.hud_h - 122, self.hud_w - 20, self.hud_h - 20], radius=8, fill=(10, 16, 26, 195), outline=(50, 195, 235, 155), width=2)
            parkour_state = player.get_parkour_badge()
            badge_col = (60, 245, 255, 255) if parkour_state in ("WALL RUN", "CROUCH SLIDE", "LEDGE CLIMB") else (225, 240, 255, 240)
            draw.text((self.hud_w - 332, self.hud_h - 110), f"STATE // {parkour_state}", font=self.fonts["sm_b"], fill=badge_col)
            sp_lbl = ("TOGGLE:ON" if player.sprint_latched else "TOGGLE:OFF") if player.sprint_toggle_mode else "HOLD"
            draw.text((self.hud_w - 332, self.hud_h - 80), f"SPEED: {hspeed:4.1f} m/s  |  [T] SPRINT: {sp_lbl}", font=self.fonts["xs"], fill=(170, 225, 245, 235))
            cone_lbl = "ON" if self.show_guard_cones else "OFF"
            draw.text((self.hud_w - 332, self.hud_h - 54), f"[1] UI MODE {self.ui_mode}  |  [V] CONES: {cone_lbl}", font=self.fonts["xs"], fill=(135, 175, 205, 215))

        prompt = hud_state.get("context_prompt", "")
        if prompt:
            draw.rounded_rectangle([cx - 235, cy + 70, cx + 235, cy + 108], radius=7, fill=(8, 22, 34, 225), outline=(75, 240, 255, 230), width=2)
            draw.text((cx - 218, cy + 80), prompt, font=self.fonts["sm_b"], fill=(240, 252, 255, 255))

        toast = hud_state.get("toast_text", "")
        if toast:
            draw.rounded_rectangle([460, 64, self.hud_w - 22, 112], radius=7, fill=(12, 24, 38, 225), outline=(85, 235, 190, 220), width=2)
            draw.text((476, 79), toast[:88], font=self.fonts["sm"], fill=(215, 250, 240, 255))

    def _draw_terminal_modal(self, draw: ImageDraw.ImageDraw, term: dict):
        draw.rectangle([0, 0, self.hud_w, self.hud_h], fill=(4, 10, 18, 205))
        x0, y0, x1, y1 = 190, 95, self.hud_w - 190, self.hud_h - 95
        draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(10, 20, 32, 248), outline=(55, 225, 255, 245), width=3)
        draw.rectangle([x0 + 3, y0 + 56, x1 - 3, y0 + 58], fill=(55, 225, 255, 180))

        draw.text((x0 + 28, y0 + 18), f"VANGUARD HELIX ARCHIVE // {term['code']}", font=self.fonts["md"], fill=(75, 235, 255, 255))
        draw.text((x0 + 28, y0 + 76), term["title"], font=self.fonts["lg"], fill=(255, 215, 85, 255))

        y_cur = y0 + 124
        for line in term["lines"]:
            col = (120, 245, 180, 255) if line.startswith(">>") else (218, 234, 248, 250)
            draw.text((x0 + 32, y_cur), line, font=self.fonts["sm"], fill=col)
            y_cur += 27

        draw.rounded_rectangle([x0 + 28, y1 - 62, x1 - 28, y1 - 20], radius=7, fill=(18, 46, 62, 240), outline=(80, 245, 175, 230), width=2)
        draw.text(
            (x0 + 48, y1 - 49),
            f"OVERRIDE UNLOCKED: {term['unlock_msg']}   |   Press [E] or [ESC] to Close",
            font=self.fonts["sm_b"],
            fill=(130, 255, 195, 255),
        )

    def _draw_title_modal(self, draw: ImageDraw.ImageDraw):
        draw.rectangle([0, 0, self.hud_w, self.hud_h], fill=(5, 9, 16, 200))
        x0, y0, x1, y1 = 155, 62, self.hud_w - 155, self.hud_h - 62
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(10, 18, 30, 242), outline=(55, 220, 255, 235), width=3)

        draw.text((x0 + 38, y0 + 26), "PROJECT EIDOLON // BLACKSITE ESCAPE", font=self.fonts["xl"], fill=(70, 235, 255, 255))
        draw.text((x0 + 40, y0 + 76), "SUB-LEVEL 4 CONTAINMENT CELL B-07  —  VANGUARD HELIX SYNDICATE", font=self.fonts["sm_b"], fill=(255, 205, 85, 245))

        story = [
            "You wake on cold steel inside a subterranean Vanguard Helix containment cell.",
            "Someone slipped a magnetic maintenance keycard and an encrypted note through your door slot.",
            "Escape your cell, hack all 3 Classified Dossiers to uncover WHY they kidnapped you,",
            "outsmart Helix security patrols, and parkour up the Ascension Shaft to freedom.",
        ]
        yy = y0 + 116
        for s in story:
            draw.text((x0 + 40, yy), s, font=self.fonts["sm"], fill=(215, 232, 248, 245))
            yy += 24

        draw.rectangle([x0 + 38, yy + 8, x1 - 38, yy + 10], fill=(55, 160, 200, 140))
        controls = [
            ("W A S D + Mouse / Scroll", "Move, Look & Tactical Recon Zoom (FOV)"),
            ("LEFT SHIFT  |  [T]", "Sprint (Toggle)  |  [T] Switch Toggle-Shift <-> Hold-Shift"),
            ("SPACE  |  CTRL or C", "Jump, Climb & Wall-Run  |  Crouch & Crouch-Slide"),
            ("E  /  Q  /  F", "Interact [E]  |  Decoy Bolt [Q]  |  Silent Takedown [F]"),
            ("[1]  /  [V]  /  [M]", "Cycle 3 UI Modes [1] | Guard POV Cones [V] | Music [M]"),
            ("F1  /  F2", "Toggle Wireframe (EBO) [F1]  |  Filter NEAREST / MIPMAP [F2]"),
            ("TAB  /  R  /  ESC", "Toggle Waypoint [TAB]  |  Checkpoint [R]  |  Pause [ESC]"),
        ]
        yy += 22
        for k, desc in controls:
            draw.text((x0 + 42, yy), k, font=self.fonts["sm_b"], fill=(95, 235, 255, 250))
            draw.text((x0 + 305, yy), desc, font=self.fonts["sm"], fill=(225, 238, 250, 240))
            yy += 27

        draw.rounded_rectangle([x0 + 210, y1 - 64, x1 - 210, y1 - 18], radius=8, fill=(22, 85, 115, 245), outline=(95, 245, 255, 255), width=2)
        draw.text((x0 + 328, y1 - 50), "CLICK OR PRESS [E] TO BEGIN", font=self.fonts["md"], fill=(255, 255, 255, 255))

    def _draw_pause_modal(self, draw: ImageDraw.ImageDraw, hud_state: dict):
        draw.rectangle([0, 0, self.hud_w, self.hud_h], fill=(4, 8, 15, 190))
        cx, cy = self.hud_w // 2, self.hud_h // 2
        draw.rounded_rectangle([cx - 330, cy - 238, cx + 330, cy + 238], radius=12, fill=(12, 20, 32, 245), outline=(65, 220, 255, 235), width=3)
        draw.text((cx - 95, cy - 214), "GAME PAUSED", font=self.fonts["lg"], fill=(85, 235, 255, 255))
        player = hud_state["player"]
        sp_mode = "TOGGLE SHIFT" if player.sprint_toggle_mode else "HOLD SHIFT"
        cone_mode = "ON" if self.show_guard_cones else "OFF"
        mus_mode = "ON" if hud_state.get("music_on", True) else "OFF"
        lines = [
            "[ESC / E]      Resume Escape",
            f"[1]            UI Layout Mode: MODE {self.ui_mode} / 3",
            f"[T]            Sprint Input: {sp_mode}",
            f"[V]            Guard Vision POV Cones: {cone_mode}",
            f"[M]            Gameplay Music: {mus_mode}",
            "[R]            Respawn at Latest Sector Checkpoint",
            "[F1 / F2]      Toggle Wireframe / Texture Filter",
            "[F10 / X]      Restart Full Mission [F10]  |  Quit [X]",
        ]
        yy = cy - 160
        for ln in lines:
            draw.text((cx - 270, yy), ln, font=self.fonts["sm_b"], fill=(225, 240, 252, 245))
            yy += 33

        # Divider above interactive Camera Sensitivity bar
        draw.line([(cx - 270, cy + 112), (cx + 270, cy + 112)], fill=(55, 165, 205, 140), width=1)
        draw.text((cx - 270, cy + 124), "CAMERA SENSITIVITY", font=self.fonts["sm_b"], fill=(195, 232, 252, 245))
        sens_txt = f"{int(round(player.camera_sensitivity * 100))}%  ({player.camera_sensitivity:.2f}x)"
        draw.text((cx + 128, cy + 124), sens_txt, font=self.fonts["sm_b"], fill=(85, 240, 255, 255))

        x0, y0, x1, y1 = self.get_pause_sensitivity_bar_rect()
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 32, 46, 235), outline=(65, 185, 225, 195), width=2)

        t_def = (player.DEFAULT_SENSITIVITY - player.MIN_SENSITIVITY) / (player.MAX_SENSITIVITY - player.MIN_SENSITIVITY)
        def_x = int(x0 + t_def * (x1 - x0))
        draw.line([(def_x, y0 - 3), (def_x, y1 + 3)], fill=(140, 205, 235, 150), width=2)

        t = max(0.0, min(1.0, (player.camera_sensitivity - player.MIN_SENSITIVITY) / (player.MAX_SENSITIVITY - player.MIN_SENSITIVITY)))
        knob_x = int(x0 + t * (x1 - x0))
        if knob_x > x0 + 4:
            draw.rounded_rectangle([x0 + 2, y0 + 2, min(x1 - 2, knob_x), y1 - 2], radius=6, fill=(45, 215, 245, 230))

        dragging = bool(hud_state.get("dragging_sens", False))
        knob_y = (y0 + y1) // 2
        kr = 13 if dragging else 11
        outline_col = (255, 255, 255, 255) if dragging else (175, 248, 255, 245)
        draw.ellipse([knob_x - kr, knob_y - kr, knob_x + kr, knob_y + kr], fill=(75, 240, 255, 255), outline=outline_col, width=2)

        draw.text((cx - 196, cy + 194), "Click / drag bar or press [LEFT / RIGHT] to adjust", font=self.fonts["xs"], fill=(155, 205, 230, 220))

    def _draw_caught_modal(self, draw: ImageDraw.ImageDraw, hud_state: dict):
        draw.rectangle([0, 0, self.hud_w, self.hud_h], fill=(35, 6, 10, 210))
        cx, cy = self.hud_w // 2, self.hud_h // 2
        draw.rounded_rectangle([cx - 290, cy - 125, cx + 290, cy + 125], radius=12, fill=(22, 10, 14, 245), outline=(255, 65, 75, 245), width=3)
        reason = hud_state.get("death_reason", "NEURAL STUN OVERLOAD — CAPTURED BY HELIX SECURITY")
        draw.text((cx - 245, cy - 82), "CONTAINMENT BREACH TERMINATED", font=self.fonts["lg"], fill=(255, 80, 90, 255))
        draw.text((cx - 245, cy - 28), reason, font=self.fonts["sm"], fill=(245, 215, 220, 245))
        draw.text((cx - 245, cy + 38), "Press [E] or [R] to Reload Sector Checkpoint", font=self.fonts["sm_b"], fill=(110, 240, 255, 255))

    def _draw_victory_modal(self, draw: ImageDraw.ImageDraw, hud_state: dict):
        draw.rectangle([0, 0, self.hud_w, self.hud_h], fill=(4, 16, 18, 215))
        x0, y0, x1, y1 = 205, 88, self.hud_w - 205, self.hud_h - 88
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(10, 24, 30, 248), outline=(70, 250, 175, 250), width=3)

        draw.text((x0 + 42, y0 + 30), "EXTRACTION COMPLETE // BLACKSITE ESCAPED!", font=self.fonts["lg"], fill=(85, 255, 185, 255))
        draw.text((x0 + 42, y0 + 74), "TRUTH UNCOVERED: PROJECT EIDOLON EXPOSED", font=self.fonts["md"], fill=(255, 215, 90, 250))

        summary = [
            "Aboard Dr. Elena Vance's stealth VTOL, you transmit all 3 Project Eidolon dossiers worldwide.",
            "Vanguard Helix kidnapped you for your zero-latency Phase-Kinesthetic nervous system—never",
            "realizing you wiped your own memory to infiltrate Sub-Level 4 and destroy their program.",
        ]
        yy = y0 + 118
        for s in summary:
            draw.text((x0 + 42, yy), s, font=self.fonts["sm"], fill=(215, 238, 245, 245))
            yy += 26

        stats = hud_state.get("stats", {})
        elapsed = stats.get("elapsed", 0.0)
        alerts = stats.get("alerts_triggered", 0)
        takedowns = stats.get("takedowns", 0)
        if alerts == 0:
            rank, rcol = "GHOST OPERATIVE (S+)", (85, 255, 200, 255)
        elif alerts <= 2:
            rank, rcol = "SHADOW RUNNER (A)", (95, 225, 255, 255)
        else:
            rank, rcol = "BLACKSITE SURVIVOR (B)", (255, 210, 85, 255)

        yy += 24
        draw.text((x0 + 42, yy), f"ESCAPE TIME:          {int(elapsed // 60):02d}:{elapsed % 60:05.2f}", font=self.fonts["md"], fill=(235, 248, 255, 255))
        draw.text((x0 + 42, yy + 36), f"DOSSIERS RECOVERED:   3 / 3", font=self.fonts["md"], fill=(235, 248, 255, 255))
        draw.text((x0 + 42, yy + 72), f"ALERTS TRIGGERED:     {alerts}    |    TAKEDOWNS: {takedowns}", font=self.fonts["md"], fill=(235, 248, 255, 255))
        draw.text((x0 + 42, yy + 114), f"INFILTRATION RATING:  {rank}", font=self.fonts["lg"], fill=rcol)

        draw.text((x0 + 42, y1 - 52), "Press [E] or [ESC] to Close   |   Press [R] or [F10] to Play Again", font=self.fonts["sm_b"], fill=(140, 235, 255, 250))
