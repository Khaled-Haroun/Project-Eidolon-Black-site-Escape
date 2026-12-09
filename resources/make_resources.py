"""
resources/make_resources.py - Procedural Texture & Wavefront OBJ/MTL Generator
Aligned with CS352 (ComputerGraphics-Course/resources/make_resources.py).

Generates:
  - resources/textures/panel_diffuse.png & panel_specular.png
  - resources/textures/crate_diffuse.png & crate_specular.png
  - resources/textures/chevron_overlay.png
  - resources/models/eidolon_core/eidolon_core.obj, eidolon_core.mtl,
    core_diffuse.png, & core_specular.png
"""

import math
import os
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "textures")
MODEL_DIR = os.path.join(HERE, "models", "eidolon_core")


def make_panel_textures():
    """Brushed titanium/obsidian architectural panel + matching specular map."""
    s = 512
    rng = np.random.default_rng(11)
    y = np.arange(s)[:, None]
    x = np.arange(s)[None, :]

    # Brushed metallic micro-grain
    streak = 0.5 + 0.5 * np.sin(x * 0.25 + 1.8 * np.sin(y * 0.04))
    noise = rng.normal(0.0, 0.035, (s, s))
    shade = 0.82 + 0.14 * streak + noise

    # Sub-panel seams at 0, 256
    seam = (x % 256 < 5) | (y % 256 < 5) | (x % 256 > 251) | (y % 256 > 251)
    bevel = ((x % 256 >= 5) & (x % 256 < 16)) | ((y % 256 >= 5) & (y % 256 < 16))
    shade[seam] *= 0.42
    shade[bevel] *= 1.14

    # Neutral high-contrast grayscale/cool-tint so vertex material colors tint cleanly!
    base = (215, 224, 235)
    img = np.stack([base[0] * shade, base[1] * shade, base[2] * shade], axis=-1)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)

    # Corner rivets on each 256x256 sub-panel
    for ox in (0, 256):
        for oy in (0, 256):
            for rx, ry in [(22, 22), (234, 22), (22, 234), (234, 234)]:
                cx, cy = ox + rx, oy + ry
                d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(135, 145, 160))
    pil.save(os.path.join(TEX_DIR, "panel_diffuse.png"))

    # Specular map: bevels & metal rims shine brightly; seams are dark; interior is semi-matte
    spec = np.full((s, s), 65.0, dtype=np.float32)
    spec[bevel] = 225.0
    spec[seam] = 15.0
    spec += rng.normal(0.0, 12.0, (s, s))
    Image.fromarray(np.clip(spec, 0, 255).astype(np.uint8)).convert("RGB").save(
        os.path.join(TEX_DIR, "panel_specular.png")
    )


def make_crate_textures():
    """Armored Vanguard Helix tactical crate with steel border, brace & specular map."""
    s = 512
    rng = np.random.default_rng(23)
    y = np.arange(s)[:, None]
    x = np.arange(s)[None, :]

    ribs = 0.5 + 0.5 * np.sin(y * (2.0 * math.pi / 32.0))
    noise = rng.normal(0.0, 0.04, (s, s))
    shade = 0.72 + 0.20 * ribs + noise

    img = np.stack([185 * shade, 198 * shade, 215 * shade], axis=-1)
    border = 46
    mask = np.zeros((s, s), dtype=bool)
    mask[:border] = mask[-border:] = mask[:, :border] = mask[:, -border:] = True
    steel = 210 + rng.normal(0.0, 10.0, (s, s))
    for c in range(3):
        img[..., c][mask] = steel[mask]

    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    d.line([(border, s - border), (s - border, border)], fill=(150, 162, 178), width=32)
    d.rectangle([border, border, s - border, s - border], outline=(90, 100, 115), width=6)
    for cx, cy in [(23, 23), (s - 23, 23), (23, s - 23), (s - 23, s - 23)]:
        d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(95, 102, 112))
    pil.save(os.path.join(TEX_DIR, "crate_diffuse.png"))

    spec = np.full((s, s), 45.0, dtype=np.float32)
    spec[mask] = 220.0 + rng.normal(0.0, 18.0, (s, s))[mask]
    Image.fromarray(np.clip(spec, 0, 255).astype(np.uint8)).convert("RGB").save(
        os.path.join(TEX_DIR, "crate_specular.png")
    )


def make_chevron_overlay():
    """Glowing kinetic chevron & tech circuit overlay texture (Texture Unit 2)."""
    s = 256
    u = np.linspace(0.0, 1.0, s, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, s, endpoint=False)[:, None]

    chev = np.mod(u * 3.0 - np.abs(v - 0.5) * 2.2, 1.0)
    band = ((chev > 0.58) & (chev < 0.84)).astype(np.float32)
    edge = ((v < 0.08) | (v > 0.92)).astype(np.float32)
    intensity = np.clip(band * 0.88 + edge * 0.65, 0.0, 1.0)

    rgba = np.zeros((s, s, 4), dtype=np.uint8)
    rgba[..., 0] = (25 + 35 * intensity).astype(np.uint8)
    rgba[..., 1] = (225 * intensity).astype(np.uint8)
    rgba[..., 2] = (255 * intensity).astype(np.uint8)
    rgba[..., 3] = (255 * intensity).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(TEX_DIR, "chevron_overlay.png"))


def make_eidolon_core_model():
    """
    Generate a multi-material Wavefront .OBJ + .MTL 3D model:
    1) Floating Cybernetic Eidolon Torus Ring (with striped diffuse + specular maps)
    2) Octagonal / Cube Holo-Projector Emitter Core
    """
    s = 256
    u = np.linspace(0.0, 1.0, s)[None, :]
    v = np.linspace(0.0, 1.0, s)[:, None]
    stripes = (np.floor(u * 16.0) + np.floor(v * 4.0)) % 2.0
    diffuse = np.stack([
        30.0 + 90.0 * stripes,
        175.0 + 75.0 * stripes,
        220.0 + 35.0 * stripes + 0.0 * v,
    ], axis=-1)
    Image.fromarray(np.clip(diffuse, 0, 255).astype(np.uint8)).save(
        os.path.join(MODEL_DIR, "core_diffuse.png")
    )
    spec = np.repeat((60.0 + 195.0 * stripes)[..., None], 3, axis=-1)
    Image.fromarray(np.clip(spec, 0, 255).astype(np.uint8)).save(
        os.path.join(MODEL_DIR, "core_specular.png")
    )

    verts, texs, norms = [], [], []

    # Object 1: Holographic Torus Ring
    R, r_tube, nu, nv = 0.34, 0.085, 32, 16
    first = len(verts)
    for i in range(nu + 1):
        for j in range(nv + 1):
            a = 2.0 * math.pi * i / nu
            b = 2.0 * math.pi * j / nv
            nx = math.cos(b) * math.cos(a)
            ny = math.sin(b)
            nz = math.cos(b) * math.sin(a)
            verts.append((R * math.cos(a) + r_tube * nx, 0.36 + r_tube * ny, R * math.sin(a) + r_tube * nz))
            norms.append((nx, ny, nz))
            texs.append((i / nu, j / nv))

    torus_faces = []
    for i in range(nu):
        for j in range(nv):
            a = first + i * (nv + 1) + j + 1
            b = a + nv + 1
            torus_faces.append((a, a + 1, b + 1, b))

    # Object 2: Armored Emitter Base Cube
    h = 0.14
    sides = [
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
        ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    ]
    base_faces = []
    for n, tu, tv in sides:
        face = []
        for su, sv in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            verts.append(tuple(h * (n[k] + su * tu[k] + sv * tv[k]) for k in range(3)))
            norms.append(n)
            texs.append(((su + 1) * 0.5, (sv + 1) * 0.5))
            face.append(len(verts))
        base_faces.append(tuple(face))

    lines = ["# Generated by make_resources.py (CS352 OBJ/MTL pipeline)", "mtllib eidolon_core.mtl"]
    lines += [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts]
    lines += [f"vt {s_u:.5f} {t_v:.5f}" for s_u, t_v in texs]
    lines += [f"vn {nx:.5f} {ny:.5f} {nz:.5f}" for nx, ny, nz in norms]
    lines += ["o EidolonTorus", "usemtl eidolon_torus"]
    lines += ["f " + " ".join(f"{k}/{k}/{k}" for k in fc) for fc in torus_faces]
    lines += ["o EmitterCrate", "usemtl emitter_crate"]
    lines += ["f " + " ".join(f"{k}/{k}/{k}" for k in fc) for fc in base_faces]

    with open(os.path.join(MODEL_DIR, "eidolon_core.obj"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    with open(os.path.join(MODEL_DIR, "eidolon_core.mtl"), "w", encoding="utf-8") as f:
        f.write(
            "newmtl eidolon_torus\n"
            "Kd 1.0 1.0 1.0\n"
            "Ks 1.0 1.0 1.0\n"
            "Ns 64\n"
            "map_Kd core_diffuse.png\n"
            "map_Ks core_specular.png\n\n"
            "newmtl emitter_crate\n"
            "Kd 0.85 0.92 1.0\n"
            "Ks 1.0 1.0 1.0\n"
            "Ns 32\n"
            "map_Kd ../../textures/crate_diffuse.png\n"
            "map_Ks ../../textures/crate_specular.png\n"
        )


def ensure_resources():
    os.makedirs(TEX_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    required = [
        os.path.join(TEX_DIR, "panel_diffuse.png"),
        os.path.join(TEX_DIR, "panel_specular.png"),
        os.path.join(TEX_DIR, "crate_diffuse.png"),
        os.path.join(TEX_DIR, "crate_specular.png"),
        os.path.join(TEX_DIR, "chevron_overlay.png"),
        os.path.join(MODEL_DIR, "eidolon_core.obj"),
    ]
    if all(os.path.exists(p) for p in required):
        return
    make_panel_textures()
    make_crate_textures()
    make_chevron_overlay()
    make_eidolon_core_model()


if __name__ == "__main__":
    os.makedirs(TEX_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    make_panel_textures()
    make_crate_textures()
    make_chevron_overlay()
    make_eidolon_core_model()
    print("Generated textures and OBJ/MTL models in:", HERE)
