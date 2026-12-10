# Project Eidolon: Blacksite Escape

A 3D first-person **Parkour & Stealth Escape Game** built from scratch in Python using **PyOpenGL (OpenGL 3.3 Core)**, **GLFW**, **PyGLM**, **NumPy**, and **Pillow**.

You wake up inside **Containment Cell B-07** in Sub-Level 4 of **Blacksite Aegis-9**, an underground research facility run by **Vanguard Helix**. Someone slipped a magnetic keycard and an encrypted note beneath your cell door. Escape your cell, hack three classified dossiers to uncover why you were abducted, evade coordinated patrols and lethal sniper sightlines, and parkour up the 30-meter Ascension Tower to reach your extraction VTOL.

<p align="center">
  <img src="assets/clips/03_cryo_chasm_parkour.gif" alt="Cryo-Coolant Chasm Wall-Run and Cryo-Pipe Crouch-Slide" width="760"/>
</p>

---

## Gameplay Showcase

| Cell Escape & Blast Shutter Slide | Stealth & Silent Neural Takedown |
| :---: | :---: |
| ![Cell Escape](assets/clips/01_cell_escape.gif) | ![Silent Takedown](assets/clips/02_stealth_takedown.gif) |
| Pick up CIPHER's dropped keycard, unlock Containment Cell B-07, and slide under the jammed blast shutter. | Stick to shadows, sneak up behind patrolling Helix sentinels, and execute `[F]` Silent Neural Takedowns. |

| Stage 4: Sniper Overwatch Chasm | Stage 5: Ascension Tower & Extraction |
| :---: | :---: |
| ![Sniper Overwatch Chasm](assets/clips/04_sniper_overwatch.gif) | ![Ascension Parkour Tower](assets/clips/05_tower_summit_escape.gif) |
| Cross the 30%-expanded acid chasm by hugging the 3 cover walls while sweeping red rail-sniper lasers track the open gaps. | Chain wall-runs, high-ledge mantles, and wall-jumps up the 3x-height vertical shaft to the summit VTOL helipad. |

---

## Key Features

### Kinetic First-Person Parkour
- **Sprinting & Air Control**: Hold-to-sprint or Toggle-to-sprint (switch anytime with `[T]`), dynamic sprint speed-lines, and subtle FOV kick.
- **Half-Ledge Vaulting & High-Ledge Mantling**: Press `[SPACE]` (or hold forward/jump mid-air) to vault low cover or climb high ledges with 3-ray angled corner-grab whiskers and a vertical wall-scramble boot kick-up for tall tower edges.
- **Wall-Running & Camera-Steered Wall-Jumping**: Sprint/jump alongside cyan-chevron wall panels to run horizontally with an upward climb arc and camera tilt, then chain wall-jumps cleanly in the direction you aim.
- **Crouch-Sliding & Slide-Jumping**: Press `[Ctrl]` or `[C]` while sprinting to launch into a high-speed slide under low blast shutters and cryo-pipes, or jump mid-slide to carry horizontal momentum across wide gaps.

### Tactical Stealth, Squad AI & Overwatch Snipers
- **Light/Shadow Visibility & Raycast Sightlines**: Guard vision cones compute 3D line-of-sight occlusion behind crates, pillars, and walls, plus dynamic shadow/illumination visibility feedback.
- **Guard Behavior**: Guards patrol clear perimeter aisles, hold saccadic lookouts (glancing up at elevated catwalks), react with a brief human startle before investigating sounds (`SUSPICIOUS`), split into searchers + chokepoint lookouts (`SEARCHING`), strafe tactically (`ALERT`), and issue **one-shot cross-sector squad calls** when lured through unlocked bulkheads.
- **Decoys & Takedowns**: Toss metallic **Decoy Bolts (`[Q]` / `[G]`)** to bounce and emit acoustic ripples that lure guards away from terminals, or sneak behind unalerted guards for **`[F]` Silent Neural Takedowns**.
- **Stage 4 Rail-Snipers**: Positioned on elevated opposite ledges behind waist-high railings with open doorway frames behind them—sweeping red laser sights across the chasm gaps and firing high-velocity rounds with movement-dependent ballistic spread.

### Procedural Audio, Soundtrack & Customizable HUD
- **Concurrent Procedural Audio Engine**: 19 synthesized WAV cues (footsteps, wall-run hum, slide whoosh, clinking decoys, sniper lock/crack, damage impact, game-over, victory) mixed alongside a 36-second C-Phrygian dark stealth ambient score via Win32 `waveOutOpen`. Drop any `.wav` file at `resources/custom_music.wav` to replace the background track automatically.
- **3 Live HUD Modes (`[1]`)**: Toggle between Full Telemetry HUD, Streamlined HUD (no top-middle/top-right/lower-right panels), and Zero HUD for pure immersion.
- **Tactical Controls**: Toggle Guard POV flashlights/cones with `[V]`, mute music with `[M]`, and zoom in using the mouse scroll wheel.

---

## Facility Progression

1. **Zone 1 — Containment Block B-07**: Recover CIPHER's keycard, unlock your cell, slip past or neutralize the patrol, and hack **Dossier 01**.
2. **Zone 2 — Cryo-Coolant Chasm**: Wall-run across the glowing coolant abyss and crouch-slide beneath the cryo-steam pipe.
3. **Zone 3 — Biokinetics Research Atrium**: Navigate a multi-route stealth chamber (low maintenance vents, raised catwalks, or ground cover) guarded by a 3-unit squad to hack **Dossier 02**.
4. **Zone 4 — Command Overwatch Vault**: Infiltrate the elite guard chamber to hack **Dossier 03** and trigger the Master Hangar Override.
5. **Stage 4 — Sniper Overwatch Chasm**: Time your sprints between 3 solid cover walls separated by exposed gaps above an acid pit while 3 Overwatch Rail-Snipers scan from across the chasm.
6. **Stage 5 — The Ascension Parkour Tower**: Ascend a 31.4-meter vertical shaft (3x the height of Stage 4) combining staggered vaults, continuous chevron wall-runs, a skybridge cryo-duct slide, **5 timed moving platforms & hydraulic lifts**, and a final summit extraction ferry to the VTOL beacon.

---

## Setup & Installation

### Prerequisites
- **Python 3.10+** (tested on Python 3.11 – 3.14)
- **GPU & drivers supporting OpenGL 3.3 Core Profile**
- **Windows 10 / 11 recommended** (uses `winsound` + Win32 `waveOut` for concurrent music and SFX; other platforms still run the full 3D game cleanly with audio disabled if `winsound` is unavailable)

### Step-by-Step Setup

1. **Clone the repository**
   ```powershell
   git clone https://github.com/Khaled-Haroun/Project-Eidolon-Black-site-Escape.git
   cd Project-Eidolon-Black-site-Escape
   ```

2. **Create and activate a virtual environment** *(recommended)*
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   *(On Command Prompt / CMD, run `.venv\Scripts\activate.bat` instead.)*

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Launch the game**
   ```powershell
   python main.py
   ```

> **First Launch Note:** Procedural textures and `.obj`/`.mtl` meshes are included under `resources/` (and regenerated automatically if missing via `resources/make_resources.py`). Sound effects and the dark stealth soundtrack are synthesized on first launch into `sfx_cache/`. To use your own background music track, place any 8-bit/16-bit WAV file at `resources/custom_music.wav`.

---

## Controls

| Input | Action |
| :--- | :--- |
| **W A S D** | Move |
| **Mouse** *(or Arrow Keys)* | Look around |
| **Mouse Scroll Wheel** | **Tactical Recon Zoom** *(FOV zoom)* |
| **Left Shift** | **Sprint** *(Toggle by default — stays active across crouching, jumping & falling until toggled again; press **T** for Hold Shift)* |
| **T** | Switch Sprint Input (**Toggle Shift** <-> **Hold Shift**) |
| **Space** | **Jump** / **Climb Half-Ledge & High Ledge** / **Wall-Run & Wall-Jump** |
| **Left Ctrl** or **C** | **Silent Crouch** *(stealth)* / **Crouch-Slide** *(while sprinting)* |
| **E** | **Interact** *(Pick up Keycard, Open Doors, Hack Dossiers 1–3)* |
| **Q** *(or **G**)* | **Throw Metallic Decoy Bolt** *(lures guards toward impact sound)* |
| **F** | **Silent Neural Takedown** *(sneak behind an unalerted guard within 2.65 m)* |
| **1** *(above Q)* | **Cycle 3 UI Modes** *(Full UI / Streamlined UI / No HUD)* |
| **V** | **Toggle Guard Vision POV Cones** *(ON / OFF)* |
| **M** | **Toggle Gameplay Music** *(ON / OFF)* |
| **F1 / F2** | Toggle **Wireframe (`EBO`)** / **Texture Filter (`GL_NEAREST` <-> `GL_LINEAR_MIPMAP_LINEAR`)** |
| **Tab / R / F10 / Esc** | Toggle Objective Waypoint / Checkpoint Respawn / Full Restart / Pause *(includes Camera Sensitivity slider)* |

---

## Technical Architecture (OpenGL 3.3 Core)

- **Rendering Pipeline ([glutils.py](glutils.py), [renderer.py](renderer.py), [shaders/](shaders/))**:
  - GLFW 3.3 Core windowing with framebuffer resize, cursor lock, and scroll zoom callbacks.
  - Indexed `VAO + VBO + EBO` (`glDrawElements`) batched static geometry, dynamic entities, and 2D Pillow HUD quad (`[F1]` live wireframe inspection).
  - External `#version 330 core` GLSL shaders (`world.vs`, `world.fs`, `hud.vs`, `hud.fs`) supporting `PyGLM` MVP matrices (`glm.translate`, `glm.rotate`, `glm.scale`, `glm.lookAt`, `glm.perspective`), 10 proximity point lights, 5 guard spotlights, and 3 multi-texture units (`GL_TEXTURE0` diffuse, `GL_TEXTURE1` specular, `GL_TEXTURE2` chevron overlay with `mix()`).
  - Multi-material Wavefront `.obj` + `.mtl` model loading (`resources/models/eidolon_core/`) for terminal holograms and the extraction beacon core.
- **Physics & Collision ([player.py](player.py), [math3d.py](math3d.py))**:
  - Sub-stepped (`<= 0.10 m/step`) minimum-penetration 3D AABB collision solver with skin buffer and overhead-only uncrouch detection so walls never clip or trap stance.

### Repository Structure
```text
Project-Eidolon-Black-site-Escape/
├── main.py                     # Game loop, GLFW input handling, & state machine
├── glutils.py                  # OpenGL 3.3 window, Shader, Texture, EBO Mesh, OBJ loader, Camera
├── renderer.py                 # 3D world lighting/entity renderer & Pillow HUD compositor
├── level.py                    # 6-stage facility geometry, dossiers, doors, & checkpoints
├── player.py                   # Parkour physics, sub-stepped AABB collision, & stealth visibility
├── guards.py                   # Tactical Guard AI, one-shot cross-sector comms, & Overwatch Sniper
├── math3d.py                   # PyGLM transforms, screen projection, & ray-AABB occlusion
├── audio.py                    # Procedural SFX synthesizer & concurrent Win32 waveOut music
├── requirements.txt            # Python package dependencies
├── shaders/                    # External GLSL 3.3 vertex & fragment shaders
├── resources/                  # Procedural PBR-lite textures, Eidolon .obj/.mtl, & generator script
├── assets/clips/               # Gameplay showcase GIFs
└── LICENSE                     # Proprietary license (All Rights Reserved)
```

---

## License

Copyright (c) 2026 Khaled Haroun — **All Rights Reserved**.  
See [LICENSE](LICENSE) for full terms. Unauthorized copying, modification, redistribution, or re-uploading any part of this repository to other repositories is strictly prohibited without prior written permission.
