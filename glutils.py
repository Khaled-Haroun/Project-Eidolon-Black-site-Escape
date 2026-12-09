"""
glutils.py - Reusable Modern OpenGL 3.3 Core utilities aligned with CS352 (ComputerGraphics-Course).

Implements the exact building blocks from Labs 02-08 & resources:
  - create_window(...)  : GLFW + OpenGL 3.3 Core context & viewport callback (Lab 02)
  - IndexedMesh         : VAO + VBO + EBO with glDrawElements indexed rendering (Lab 03)
  - Shader              : Reads .vs/.fs files, compiles/links with glCreateShader/glLinkProgram,
                          and sets uniforms including glm.value_ptr mat4s (Lab 04 & Lab 06)
  - load_texture(...)   : Pillow vertical flip, wrapping, filtering & glGenerateMipmap (Lab 05)
  - Camera              : Euler-angle camera using PyGLM (glm.lookAt, glm.perspective,
                          and mouse scroll-wheel FOV zoom) (Lab 07 & Lab 08)
  - ObjModel            : Wavefront .obj + .mtl multi-material indexed mesh loader
"""

import ctypes
import math
import os
import glfw
import glm
import numpy as np
from OpenGL import GL
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESOURCES_DIR = os.path.join(BASE_DIR, "resources")
SHADERS_DIR = os.path.join(BASE_DIR, "shaders")


# ===========================================================================
# Window Creation (Lab 02)
# ===========================================================================
def create_window(width=1280, height=720, title="Project Eidolon: Blacksite Escape", visible=True, samples=4):
    """Initialise GLFW and open a window with an OpenGL 3.3 Core Profile context."""
    if not glfw.init():
        raise RuntimeError("Failed to initialise GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    if samples > 0:
        glfw.window_hint(glfw.SAMPLES, samples)
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)

    window = glfw.create_window(width, height, title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create the GLFW window")

    glfw.make_context_current(window)
    w, h = glfw.get_framebuffer_size(window)
    GL.glViewport(0, 0, w, h)
    return window


# ===========================================================================
# Shader Class reading external .vs / .fs files (Lab 04 & Lab 06)
# ===========================================================================
class Shader:
    """Reads a vertex + fragment shader from files, compiles and links them."""

    def __init__(self, vertex_path: str, fragment_path: str):
        with open(vertex_path, "r", encoding="utf-8") as f:
            vertex_code = f.read()
        with open(fragment_path, "r", encoding="utf-8") as f:
            fragment_code = f.read()

        vertex = self._compile(vertex_code, GL.GL_VERTEX_SHADER, vertex_path)
        fragment = self._compile(fragment_code, GL.GL_FRAGMENT_SHADER, fragment_path)

        self.ID = GL.glCreateProgram()
        GL.glAttachShader(self.ID, vertex)
        GL.glAttachShader(self.ID, fragment)
        GL.glLinkProgram(self.ID)
        if not GL.glGetProgramiv(self.ID, GL.GL_LINK_STATUS):
            info = GL.glGetProgramInfoLog(self.ID)
            msg = info.decode("utf-8", errors="replace") if isinstance(info, bytes) else str(info)
            raise RuntimeError("Shader link error:\n" + msg)

        GL.glDeleteShader(vertex)
        GL.glDeleteShader(fragment)
        self._loc_cache: dict[str, int] = {}

    @staticmethod
    def _compile(source: str, kind, name: str):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            info = GL.glGetShaderInfoLog(shader)
            msg = info.decode("utf-8", errors="replace") if isinstance(info, bytes) else str(info)
            raise RuntimeError(f"Shader compile error in {name}:\n" + msg)
        return shader

    def use(self):
        GL.glUseProgram(self.ID)

    def _loc(self, name: str) -> int:
        loc = self._loc_cache.get(name)
        if loc is None:
            loc = GL.glGetUniformLocation(self.ID, name)
            self._loc_cache[name] = loc
        return loc

    def set_bool(self, name: str, value: bool):
        GL.glUniform1i(self._loc(name), int(value))

    def set_int(self, name: str, value: int):
        GL.glUniform1i(self._loc(name), int(value))

    def set_float(self, name: str, value: float):
        GL.glUniform1f(self._loc(name), float(value))

    def set_vec3(self, name: str, x, y=None, z=None):
        if y is None:
            if isinstance(x, glm.vec3):
                x, y, z = x.x, x.y, x.z
            else:
                x, y, z = float(x[0]), float(x[1]), float(x[2])
        GL.glUniform3f(self._loc(name), float(x), float(y), float(z))

    def set_mat4(self, name: str, matrix: glm.mat4):
        GL.glUniformMatrix4fv(self._loc(name), 1, GL.GL_FALSE, glm.value_ptr(matrix))


# ===========================================================================
# Textures with Mipmaps, Wrapping & Filtering (Lab 05)
# ===========================================================================
def load_texture(path: str, flip: bool = True, wrap_mode=GL.GL_REPEAT) -> int:
    """Load an image file into an OpenGL 2D texture with mipmaps and return its ID."""
    image = Image.open(path)
    if flip:
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
    if image.mode == "RGBA":
        fmt = GL.GL_RGBA
    else:
        image = image.convert("RGB")
        fmt = GL.GL_RGB
    data = np.array(image, dtype=np.uint8)

    texture = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, wrap_mode)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, wrap_mode)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(
        GL.GL_TEXTURE_2D, 0, fmt, image.width, image.height, 0,
        fmt, GL.GL_UNSIGNED_BYTE, data
    )
    GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
    return texture


def set_texture_filtering(texture_ids: list[int], nearest: bool):
    """Toggle Lab 05 NEAREST vs LINEAR_MIPMAP_LINEAR filtering across 3D textures."""
    for tid in texture_ids:
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        if nearest:
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        else:
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)


def texture_path(name: str) -> str:
    return os.path.join(RESOURCES_DIR, "textures", name)


# ===========================================================================
# Indexed VAO + VBO + EBO Mesh Buffer (Lab 03: glDrawElements)
# ===========================================================================
class IndexedMesh:
    """
    Stores vertex attributes in a VBO and triangle indices in an EBO inside a VAO.
    Default 3D layout (12 floats / 48 bytes per vertex):
      location 0: aPos      (vec3)
      location 1: aNormal   (vec3)
      location 2: aTexCoord (vec2)
      location 3: aColor    (vec3)
      location 4: aMatType  (float)
    """

    def __init__(self, vertices: np.ndarray, indices: np.ndarray):
        self.index_count = int(len(indices))
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)

        GL.glBindVertexArray(self.vao)

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL.GL_STATIC_DRAW)

        # Bind EBO while VAO is active so the VAO remembers its index buffer (Lab 03!)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW)

        stride = 12 * 4
        # 0: aPos (vec3)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        # 1: aNormal (vec3)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        GL.glEnableVertexAttribArray(1)
        # 2: aTexCoord (vec2)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        GL.glEnableVertexAttribArray(2)
        # 3: aColor (vec3)
        GL.glVertexAttribPointer(3, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(8 * 4))
        GL.glEnableVertexAttribArray(3)
        # 4: aMatType (float)
        GL.glVertexAttribPointer(4, 1, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(11 * 4))
        GL.glEnableVertexAttribArray(4)

        GL.glBindVertexArray(0)

    def draw(self):
        if self.index_count > 0:
            GL.glBindVertexArray(self.vao)
            GL.glDrawElements(GL.GL_TRIANGLES, self.index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))

    def destroy(self):
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteBuffers(2, [self.vbo, self.ebo])


# ===========================================================================
# Wavefront .OBJ + .MTL Multi-Material Model Loader (resources/models/)
# ===========================================================================
class ObjModel:
    """Loads a Wavefront .obj and its .mtl textures into indexed EBO submeshes."""

    def __init__(self, obj_path: str):
        self.submeshes: list[dict] = []
        self.textures: list[int] = []
        self._load(obj_path)

    def _load_mtl(self, mtl_path: str) -> dict:
        materials = {}
        if not os.path.exists(mtl_path):
            return materials
        base_dir = os.path.dirname(mtl_path)
        cur = None
        with open(mtl_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                cmd = parts[0]
                if cmd == "newmtl":
                    cur = parts[1]
                    materials[cur] = {"kd": (1.0, 1.0, 1.0), "diffuse_tex": None, "spec_tex": None}
                elif cur is not None:
                    if cmd == "Kd" and len(parts) >= 4:
                        materials[cur]["kd"] = (float(parts[1]), float(parts[2]), float(parts[3]))
                    elif cmd == "map_Kd":
                        tpath = os.path.normpath(os.path.join(base_dir, " ".join(parts[1:])))
                        if os.path.exists(tpath):
                            tid = load_texture(tpath)
                            materials[cur]["diffuse_tex"] = tid
                            self.textures.append(tid)
                    elif cmd == "map_Ks":
                        tpath = os.path.normpath(os.path.join(base_dir, " ".join(parts[1:])))
                        if os.path.exists(tpath):
                            tid = load_texture(tpath)
                            materials[cur]["spec_tex"] = tid
                            self.textures.append(tid)
        return materials

    def _load(self, obj_path: str):
        base_dir = os.path.dirname(obj_path)
        positions = []
        texcoords = []
        normals = []
        materials = {}

        groups: dict[str, list] = {}
        cur_mtl = "default"

        with open(obj_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                cmd = parts[0]
                if cmd == "mtllib":
                    mtl_file = os.path.join(base_dir, " ".join(parts[1:]))
                    materials.update(self._load_mtl(mtl_file))
                elif cmd == "usemtl":
                    cur_mtl = parts[1]
                    groups.setdefault(cur_mtl, [])
                elif cmd == "v":
                    positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif cmd == "vt":
                    texcoords.append((float(parts[1]), float(parts[2])))
                elif cmd == "vn":
                    normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif cmd == "f":
                    groups.setdefault(cur_mtl, [])
                    face_verts = []
                    for tok in parts[1:]:
                        vals = tok.split("/")
                        vi = int(vals[0]) - 1
                        ti = int(vals[1]) - 1 if len(vals) > 1 and vals[1] else -1
                        ni = int(vals[2]) - 1 if len(vals) > 2 and vals[2] else -1
                        face_verts.append((vi, ti, ni))
                    # Fan-triangulate N-gons / quads into triangles
                    for k in range(1, len(face_verts) - 1):
                        groups[cur_mtl].append((face_verts[0], face_verts[k], face_verts[k + 1]))

        for mtl_name, tris in groups.items():
            if not tris:
                continue
            mat_info = materials.get(mtl_name, {"kd": (0.8, 0.9, 1.0), "diffuse_tex": None, "spec_tex": None})
            kd = mat_info["kd"]
            vert_map: dict[tuple, int] = {}
            v_floats = []
            idx_list = []

            for tri in tris:
                for key in tri:
                    v_idx = vert_map.get(key)
                    if v_idx is None:
                        vi, ti, ni = key
                        px, py, pz = positions[vi]
                        ux, uy = texcoords[ti] if 0 <= ti < len(texcoords) else (0.0, 0.0)
                        nx, ny, nz = normals[ni] if 0 <= ni < len(normals) else (0.0, 1.0, 0.0)
                        v_idx = len(vert_map)
                        vert_map[key] = v_idx
                        # MatType 7.0 = Textured OBJ mesh with diffuse + specular maps
                        v_floats.extend([px, py, pz, nx, ny, nz, ux, uy, kd[0], kd[1], kd[2], 7.0])
                    idx_list.append(v_idx)

            mesh = IndexedMesh(np.array(v_floats, dtype=np.float32), np.array(idx_list, dtype=np.uint32))
            self.submeshes.append({
                "mesh": mesh,
                "diffuse_tex": mat_info["diffuse_tex"],
                "spec_tex": mat_info["spec_tex"],
            })

    def draw(self, default_diffuse: int, default_spec: int):
        for sub in self.submeshes:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, sub["diffuse_tex"] or default_diffuse)
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, sub["spec_tex"] or default_spec)
            sub["mesh"].draw()


# ===========================================================================
# PyGLM Camera Class (Lab 07 & Lab 08: glm.lookAt, glm.perspective, zoom)
# ===========================================================================
class Camera:
    """
    Euler-angle 3D camera using PyGLM, matching glutils.Camera from CS352
    with support for parkour wall-run camera roll and tactical scroll-wheel zoom.
    """

    def __init__(self, position=glm.vec3(0.0, 1.6, 3.0), yaw_rad: float = 0.0, pitch_rad: float = 0.0):
        self.position = glm.vec3(position)
        self.world_up = glm.vec3(0.0, 1.0, 0.0)
        self.yaw_rad = float(yaw_rad)
        self.pitch_rad = float(pitch_rad)
        self.roll_rad = 0.0
        self.zoom_offset = 0.0  # Negative = zoomed in via mouse wheel!

        self.front = glm.vec3(0.0, 0.0, -1.0)
        self.right = glm.vec3(1.0, 0.0, 0.0)
        self.up = glm.vec3(0.0, 1.0, 0.0)
        self.update_vectors()

    def sync_from_player(self, eye_np: np.ndarray, yaw_rad: float, pitch_rad: float, roll_rad: float):
        self.position = glm.vec3(float(eye_np[0]), float(eye_np[1]), float(eye_np[2]))
        self.yaw_rad = float(yaw_rad)
        self.pitch_rad = float(pitch_rad)
        self.roll_rad = float(roll_rad)
        self.update_vectors()

    def process_mouse_scroll(self, y_offset: float):
        """Mouse scroll tactical recon zoom (clamped between -38 deg zoom-in and 0 deg)."""
        self.zoom_offset = max(-38.0, min(0.0, self.zoom_offset - float(y_offset) * 4.0))

    def update_vectors(self):
        cy, sy = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        cp, sp = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        front = glm.vec3(sy * cp, sp, -cy * cp)
        self.front = glm.normalize(front)
        self.right = glm.normalize(glm.cross(self.front, self.world_up))
        base_up = glm.normalize(glm.cross(self.right, self.front))

        if abs(self.roll_rad) > 1e-5:
            cr, sr = math.cos(self.roll_rad), math.sin(self.roll_rad)
            self.up = glm.normalize(base_up * cr - self.right * sr)
        else:
            self.up = base_up

    def get_view_matrix(self) -> glm.mat4:
        return glm.lookAt(self.position, self.position + self.front, self.up)

    def get_projection_matrix(self, base_fov_deg: float, aspect: float) -> glm.mat4:
        aspect = max(aspect, 1e-4)
        eff_fov = max(30.0, min(95.0, base_fov_deg + self.zoom_offset))
        return glm.perspective(glm.radians(eff_fov), aspect, 0.08, 135.0)
