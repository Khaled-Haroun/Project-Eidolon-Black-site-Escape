"""
6-Zone Blacksite Facility Architecture, Story Dossiers, Hydraulic Doors,
Guard Patrol Routes, Overwatch Snipers, Vertical Parkour Tower, & Projectiles
for Project Eidolon: Blacksite Escape.
"""

import math
import numpy as np
from math3d import AABB
from guards import Guard, Sniper


class HydraulicDoor:
    """Sliding bulkhead security door."""

    def __init__(
        self,
        door_id: str,
        closed_min,
        closed_max,
        slide_offset=(0.0, 2.85, 0.0),
        locked: bool = True,
        requires: str = "",
        color=(0.22, 0.26, 0.33),
    ):
        self.id = door_id
        self.closed_min = np.array(closed_min, dtype=np.float32)
        self.closed_max = np.array(closed_max, dtype=np.float32)
        self.slide_offset = np.array(slide_offset, dtype=np.float32)
        self.locked = locked
        self.is_open = not locked
        self.open_progress = 1.0 if self.is_open else 0.0
        self.requires = requires
        self.color = color

    def unlock_and_open(self, audio=None):
        was_open = self.is_open
        self.locked = False
        self.is_open = True
        if not was_open and audio:
            audio.play("door")

    def update(self, dt: float):
        target = 1.0 if self.is_open else 0.0
        if self.open_progress < target:
            self.open_progress = min(1.0, self.open_progress + dt * 2.2)
        elif self.open_progress > target:
            self.open_progress = max(0.0, self.open_progress - dt * 2.2)

    def current_aabb(self) -> AABB:
        """Collision AABB of the sliding hydraulic gate."""
        off = self.slide_offset * self.open_progress
        is_blocking = self.open_progress < 0.88
        return AABB(
            self.closed_min + off,
            self.closed_max + off,
            color=self.color,
            mat_type=0,
            climbable=False,
            wallrun=False,
            solid=True,
            occludes_sight=is_blocking,
            tag=f"door:{self.id}",
        )

    def visual_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Retracting bulkhead visual bounds: as the gate slides upward into its ceiling housing,
        clamp its top at the doorway soffit (closed_max[1]) so it incorporates cleanly into
        the overhead wall with ZERO Z-fighting!
        """
        cur_min = self.closed_min + self.slide_offset * self.open_progress
        cur_max = self.closed_max.copy()
        if float(cur_max[1] - cur_min[1]) <= 0.03:
            return None
        return cur_min, cur_max


class MovingPlatform:
    """Smoothstep ping-pong kinematic platform for Stage 5 Ascension Tower."""

    def __init__(
        self,
        platform_id: str,
        start_min,
        start_max,
        travel_offset,
        period: float = 5.0,
        phase: float = 0.0,
        pause_ratio: float = 0.14,
        color=(0.24, 0.30, 0.38),
        accent_color=(0.15, 0.92, 1.0),
    ):
        self.id = platform_id
        self.start_min = np.array(start_min, dtype=np.float32)
        self.start_max = np.array(start_max, dtype=np.float32)
        self.travel_offset = np.array(travel_offset, dtype=np.float32)
        self.period = max(1.0, float(period))
        self.phase = float(phase) % 1.0
        self.pause_ratio = max(0.0, min(0.35, float(pause_ratio)))
        self.color = tuple(float(c) for c in color)
        self.accent_color = tuple(float(c) for c in accent_color)

        self.elapsed = self.phase * self.period
        self.offset = self.travel_offset * self._eval_u(self.elapsed)
        self.prev_offset = self.offset.copy()
        self.delta = np.zeros(3, dtype=np.float32)
        self.vel = np.zeros(3, dtype=np.float32)

    def _eval_u(self, t: float) -> float:
        """Ping-pong curve 0 -> 1 -> 0 over `period` with endpoint dwell and smoothstep easing."""
        cyc = (t / self.period) % 1.0
        half = 0.5
        if cyc < half:
            local = cyc / half
        else:
            local = (1.0 - cyc) / half
        p = self.pause_ratio
        if local <= p:
            return 0.0
        if local >= 1.0 - p:
            return 1.0
        r = (local - p) / max(1.0 - 2.0 * p, 1e-4)
        return float(r * r * (3.0 - 2.0 * r))

    def update(self, dt: float):
        self.prev_offset = self.offset.copy()
        self.elapsed += dt
        self.offset = self.travel_offset * self._eval_u(self.elapsed)
        self.delta = self.offset - self.prev_offset
        self.vel = self.delta / max(dt, 1e-5)

    def current_aabb(self) -> AABB:
        return AABB(
            self.start_min + self.offset,
            self.start_max + self.offset,
            color=self.color,
            mat_type=1,
            climbable=True,
            wallrun=False,
            solid=True,
            occludes_sight=True,
            tag=f"mplat:{self.id}",
        )

    def prev_aabb_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.start_min + self.prev_offset, self.start_max + self.prev_offset

    def track_endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        c0 = (self.start_min + self.start_max) * 0.5
        c1 = c0 + self.travel_offset
        return c0, c1


class BlacksiteLevel:
    """Constructs and updates the entire 5-Zone Aegis-9 Blacksite."""

    def __init__(self):
        self.static_boxes: list[AABB] = []
        self.doors: list[HydraulicDoor] = []
        self.moving_platforms: list[MovingPlatform] = []
        self._kinematics_advanced_this_step = False
        self.point_lights: list[dict] = []
        self.terminals: list[dict] = []
        self.checkpoints: list[dict] = []

        self.player_spawn = np.array([0.0, 0.05, 4.2], dtype=np.float32)
        self.player_spawn_yaw = 0.0
        self.active_checkpoint_idx = 0

        self.keycard_pos = np.array([0.38, 0.02, 0.88], dtype=np.float32)
        self.keycard_collected = False
        self.extraction_pos = np.array([-6.0, 26.80, -210.0], dtype=np.float32)
        self.lockdown_active = False
        self.radio_callout = ""
        self.zone1_stealth_tip_shown = False
        self.last_damage_kind = ""

        # Dynamic world entities
        self.distraction_bolts: list[dict] = []
        self.sound_ripples: list[dict] = []
        self.enemy_projectiles: list[dict] = []

        self._build_world()

    def _box(self, mn, mx, color=(0.30, 0.34, 0.40), mat_type=0, climbable=True, wallrun=True, solid=True, occludes=True, hazard=False, tag=""):
        b = AABB(mn, mx, color=color, mat_type=mat_type, climbable=climbable, wallrun=wallrun, solid=solid, occludes_sight=occludes, hazard=hazard, tag=tag)
        self.static_boxes.append(b)
        return b

    def _light(self, pos, radius: float, color):
        self.point_lights.append({
            "pos": np.array(pos, dtype=np.float32),
            "radius": float(radius),
            "color": np.array(color, dtype=np.float32),
        })

    def _partition_z_with_door(self, z_center: float, thickness: float, x_min: float, x_max: float, y_min: float, y_max: float, door_x0: float, door_x1: float, door_y1: float, color=(0.25, 0.29, 0.36)):
        """Build a solid Z-wall spanning [x_min..x_max, y_min..y_max] with a clean doorway opening."""
        z0, z1 = z_center - thickness * 0.5, z_center + thickness * 0.5
        if door_x0 > x_min:
            self._box((x_min, y_min, z0), (door_x0, y_max, z1), color=color, climbable=False, wallrun=True)
        if x_max > door_x1:
            self._box((door_x1, y_min, z0), (x_max, y_max, z1), color=color, climbable=False, wallrun=True)
        if y_max > door_y1:
            self._box((door_x0, door_y1, z0), (door_x1, y_max, z1), color=color, climbable=False, wallrun=False)

    def _wall_with_embedded_panels(
        self,
        axis: str,
        fixed_min: float,
        fixed_max: float,
        u_min: float,
        u_max: float,
        y_min: float,
        y_max: float,
        panels: list[tuple[float, float, float, float]],
        wall_color,
        wall_wallrun: bool = False,
        panel_color=(0.14, 0.24, 0.34),
    ):
        """
        Build a solid wall with rectangular cutouts filled flush by non-overlapping
        chevron wall-run panels (mat_type=2), eliminating any protruding seam or Z-fighting.
        """
        u_cuts = sorted({float(u_min), float(u_max)} | {float(v) for p in panels for v in (p[0], p[2])})
        y_cuts = sorted({float(y_min), float(y_max)} | {float(v) for p in panels for v in (p[1], p[3])})

        for i in range(len(u_cuts) - 1):
            u0, u1 = u_cuts[i], u_cuts[i + 1]
            if u1 - u0 < 1e-4:
                continue
            um = 0.5 * (u0 + u1)
            for j in range(len(y_cuts) - 1):
                y0, y1 = y_cuts[j], y_cuts[j + 1]
                if y1 - y0 < 1e-4:
                    continue
                ym = 0.5 * (y0 + y1)
                is_panel = any(pu0 <= um <= pu1 and py0 <= ym <= py1 for pu0, py0, pu1, py1 in panels)
                if axis == "x":
                    mn, mx = (fixed_min, y0, u0), (fixed_max, y1, u1)
                else:
                    mn, mx = (u0, y0, fixed_min), (u1, y1, fixed_max)

                if is_panel:
                    self._box(mn, mx, color=panel_color, mat_type=2, climbable=False, wallrun=True)
                else:
                    self._box(mn, mx, color=wall_color, mat_type=0, climbable=False, wallrun=wall_wallrun)

    def _build_world(self):
        wall_col = (0.24, 0.28, 0.35)
        dark_wall = (0.17, 0.20, 0.26)
        floor_col = (0.20, 0.23, 0.29)
        cover_col = (0.30, 0.35, 0.43)
        catwalk_col = (0.26, 0.31, 0.38)

        # Checkpoints along all stages (including Stage 4 Sniper Overwatch & Stage 5 Ascension Tower!)
        self.checkpoints = [
            {"pos": np.array([0.0, 0.05, 4.2], dtype=np.float32), "yaw": 0.0, "name": "Containment Cell B-07"},
            {"pos": np.array([0.0, 0.05, -31.8], dtype=np.float32), "yaw": 0.0, "name": "Cryo-Coolant Chasm"},
            {"pos": np.array([0.0, 1.25, -76.5], dtype=np.float32), "yaw": 0.0, "name": "Biokinetics Atrium"},
            {"pos": np.array([0.0, 1.25, -119.5], dtype=np.float32), "yaw": 0.0, "name": "Command Overwatch Vault"},
            {"pos": np.array([-13.8, 1.25, -154.0], dtype=np.float32), "yaw": 0.0, "name": "Sniper Overwatch Chasm"},
            {"pos": np.array([-14.0, 1.25, -199.5], dtype=np.float32), "yaw": math.radians(90.0), "name": "Ascension Tower Base"},
            {"pos": np.array([-15.2, 13.05, -200.5], dtype=np.float32), "yaw": math.radians(90.0), "name": "Ascension Tower Mid-Deck"},
        ]

        # ==================================================================
        # ZONE 1: CONTAINMENT BLOCK B-07 (z = +6.0 down to z = -30.0)
        # ==================================================================
        # Floor & Ceiling (non-overlapping flush architectural slabs — zero Z-fighting!)
        self._box((-9.0, -4.5, -30.0), (9.0, 0.0, 6.0), color=floor_col, mat_type=1, climbable=False, wallrun=False)
        self._box((-9.0, 6.2, -30.0), (9.0, 7.5, 6.0), color=dark_wall, mat_type=0, climbable=False, wallrun=False)
        # Outer East/West/South walls
        self._box((-11.0, -4.5, -30.25), (-9.0, 7.5, 8.0), color=wall_col, climbable=False, wallrun=True)
        self._box((9.0, -4.5, -30.25), (11.0, 7.5, 8.0), color=wall_col, climbable=False, wallrun=True)
        self._box((-9.0, -4.5, 6.0), (9.0, 7.5, 8.0), color=wall_col, climbable=False, wallrun=False)

        # Containment Cell B-07 enclosure (x in [-3.4, +3.4], z in [0.05, 6.0])
        self._box((-3.6, 0.0, 0.05), (-3.2, 3.8, 6.0), color=dark_wall, climbable=False, wallrun=False)
        self._box((3.2, 0.0, 0.05), (3.6, 3.8, 6.0), color=dark_wall, climbable=False, wallrun=False)
        self._box((-3.6, 3.8, 0.05), (3.6, 4.2, 6.0), color=dark_wall, climbable=False, wallrun=False)
        # Cell bunk & cryo restraint frame
        self._box((-3.1, 0.0, 2.5), (-1.8, 0.55, 5.1), color=(0.28, 0.32, 0.38), climbable=True, wallrun=False)
        # Cell front wall with translucent reinforced glass windows + central locked door
        self._box((-3.2, 2.75, 0.05), (3.2, 3.8, 0.35), color=dark_wall, climbable=False, wallrun=False)
        self._box((-3.2, 0.0, 0.05), (-1.05, 0.85, 0.35), color=dark_wall, climbable=False, wallrun=False)
        self._box((1.05, 0.0, 0.05), (3.2, 0.85, 0.35), color=dark_wall, climbable=False, wallrun=False)
        # Translucent containment windows
        self._box((-3.15, 0.85, 0.14), (-1.05, 2.75, 0.26), color=(0.15, 0.72, 0.95), mat_type=5, climbable=False, wallrun=False, occludes=False)
        self._box((1.05, 0.85, 0.14), (3.15, 2.75, 0.26), color=(0.15, 0.72, 0.95), mat_type=5, climbable=False, wallrun=False, occludes=False)

        self.doors.append(HydraulicDoor(
            "cell_door",
            (-1.03, 0.0, 0.12),
            (1.03, 2.75, 0.28),
            slide_offset=(0.0, 2.70, 0.0),
            locked=True,
            requires="Cell Keycard",
        ))

        # Jammed Blast Shutter at z = -5.5:
        # Upper shutter body starts at y = 1.24; solid glowing amber lip sits cleanly underneath at [1.12 .. 1.24] (zero Z-fighting!)
        self._box((-8.98, 1.24, -5.8), (4.2, 6.18, -5.2), color=(0.28, 0.24, 0.24), climbable=False, wallrun=False)
        self._box((-8.98, 1.12, -5.76), (4.2, 1.24, -5.24), color=(1.0, 0.65, 0.12), mat_type=4, climbable=False, wallrun=False, solid=True, occludes=True)
        # Right-side Half-Ledge Vault Crates & Elevated Catwalk (non-overlapping X bounds!)
        self._box((4.4, 0.0, -6.2), (6.18, 1.05, -4.4), color=cover_col, climbable=True, wallrun=False)
        self._box((6.2, 0.0, -8.5), (8.96, 2.05, -5.5), color=catwalk_col, climbable=True, wallrun=False)
        self._box((6.2, 1.80, -23.5), (8.96, 2.05, -8.5), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)

        # Zone 1 Stealth Cover Crates & Pillars
        self._box((-4.8, 0.0, -12.5), (-1.5, 1.18, -11.2), color=cover_col, climbable=True, wallrun=False)
        self._box((1.2, 0.0, -16.8), (4.4, 1.18, -15.5), color=cover_col, climbable=True, wallrun=False)
        self._box((-5.2, 0.0, -21.5), (-1.8, 1.18, -20.1), color=cover_col, climbable=True, wallrun=False)
        self._box((-0.7, 0.0, -17.5), (0.7, 6.18, -16.1), color=dark_wall, climbable=False, wallrun=True)

        # Zone 1 Lights
        self._light((0.0, 3.5, 3.2), 8.5, (0.35, 0.82, 1.0))
        self._light((0.35, 1.2, 0.9), 4.0, (1.0, 0.80, 0.25))
        self._light((0.0, 5.2, -3.0), 11.0, (0.95, 0.62, 0.24))
        self._light((-3.5, 5.4, -15.0), 13.0, (0.35, 0.72, 0.95))
        self._light((-6.5, 4.2, -26.5), 10.0, (0.20, 0.95, 0.75))

        # Partition to Zone 2 at z = -30.0 (spans full [-10.6..10.6, -8.5..12.2] so zero void gaps from either side!)
        self._partition_z_with_door(-30.0, 0.5, -10.6, 10.6, 0.0, 12.2, -2.0, 2.0, 3.1, color=wall_col)
        self._box((-10.6, -8.5, -30.25), (10.6, 0.0, -29.75), color=dark_wall, climbable=False, wallrun=False)
        self.doors.append(HydraulicDoor(
            "door_zone2",
            (-1.98, 0.0, -30.14),
            (1.98, 3.1, -29.86),
            slide_offset=(0.0, 3.05, 0.0),
            locked=True,
            requires="Terminal 1 Override",
        ))

        # ==================================================================
        # ZONE 2: CRYO-COOLANT CHASM & PARKOUR CONDUIT (z = -30.0 to -78.0)
        # ==================================================================
        self._box((-10.0, -8.5, -78.0), (10.0, -7.2, -30.0), color=(0.05, 0.75, 0.70), mat_type=6, climbable=False, wallrun=False, solid=True, occludes=False, hazard=True, tag="coolant")
        self._box((-10.6, -8.5, -78.0), (-10.0, 11.5, -30.0), color=dark_wall, climbable=False, wallrun=False)
        self._box((10.0, -8.5, -78.0), (10.6, 11.5, -30.0), color=dark_wall, climbable=False, wallrun=False)
        self._box((-10.6, 11.5, -78.0), (10.6, 12.2, -30.0), color=dark_wall, climbable=False, wallrun=False)

        # Entry deck (flush with z = -30.0)
        self._box((-4.5, -7.15, -36.2), (4.5, 0.0, -30.0), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # Stepping safety box + Platform A
        self._box((-4.2, -7.15, -39.0), (-2.2, 0.35, -37.2), color=catwalk_col, climbable=True, wallrun=False)
        self._box((-5.0, -7.15, -45.5), (3.2, 0.85, -40.0), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # West Chevron WALL-RUN PANEL spanning z in [-57.5, -44.2] at x in [-5.85, -5.02]
        self._box((-5.85, -1.0, -57.5), (-5.02, 5.4, -44.2), color=(0.14, 0.24, 0.34), mat_type=2, climbable=False, wallrun=True)

        # Platform B + Steam-Pipe Slide Bridge
        self._box((-5.0, -7.15, -61.0), (3.0, 1.0, -55.5), color=floor_col, mat_type=1, climbable=True, wallrun=False)
        self._box((-3.0, -7.15, -70.5), (3.0, 1.0, -61.0), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)
        # Low overhead Cryo Steam Pipe across bridge:
        # Upper pipe body starts at y = 2.24; glowing cyan slide-marker bar sits cleanly below it at [2.12 .. 2.24] (ZERO Z-fighting!)
        self._box((-9.98, 2.24, -66.6), (9.98, 4.4, -64.8), color=(0.28, 0.33, 0.40), climbable=False, wallrun=False)
        self._box((-3.0, 2.12, -66.54), (3.0, 2.24, -64.86), color=(0.12, 0.90, 1.0), mat_type=4, climbable=False, wallrun=False, solid=True, occludes=True)

        # Landing Balcony into Zone 3 (flush with z = -78.0)
        self._box((-6.5, -7.15, -78.0), (6.5, 1.2, -74.2), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        self._light((0.0, 4.5, -34.0), 14.0, (0.25, 0.85, 1.0))
        self._light((-3.5, 4.2, -50.5), 16.0, (0.15, 0.95, 1.0))
        self._light((0.0, 4.8, -66.0), 15.0, (1.0, 0.72, 0.25))
        # Partition to Zone 3 at z = -78.0: spans FULL [-14.0..14.0] width of Biokinetics Atrium + lower chasm wall!
        self._partition_z_with_door(-78.0, 0.5, -14.0, 14.0, 1.2, 11.5, -3.2, 3.2, 4.8, color=wall_col)
        self._box((-10.6, -8.5, -78.25), (10.6, 1.2, -77.75), color=dark_wall, climbable=False, wallrun=False)

        # ==================================================================
        # ZONE 3: BIOKINETICS RESEARCH ATRIUM (z = -78.0 to -118.0, floor y = 1.2)
        # ==================================================================
        self._box((-14.0, -4.0, -118.0), (14.0, 1.2, -78.0), color=floor_col, mat_type=1, climbable=False, wallrun=False)
        self._box((-14.0, 9.5, -118.0), (14.0, 11.0, -78.0), color=dark_wall, climbable=False, wallrun=False)
        self._box((-16.0, -4.0, -118.25), (-14.0, 11.0, -77.75), color=wall_col, climbable=False, wallrun=True)
        # East Wall of Biokinetics Atrium with the East Wall-Run Chevron Panel embedded completely flush
        self._wall_with_embedded_panels(
            "x", 14.0, 16.0, -118.25, -77.75, -4.0, 11.0,
            panels=[(-104.5, 3.6, -94.5, 7.6)],
            wall_color=wall_col,
            wall_wallrun=True,
        )

        # Central Raised Lookout Dais
        self._box((-2.8, 1.2, -98.0), (2.8, 2.35, -92.0), color=catwalk_col, climbable=True, wallrun=False)
        self._box((-1.4, 1.2, -99.2), (1.4, 1.78, -98.0), color=catwalk_col, climbable=True, wallrun=False)

        # Floor Stealth Lab Benches & Cryo Pods
        for bx, bz in [(-8.2, -85.0), (-8.2, -93.0), (-8.2, -101.0), (5.2, -86.0), (5.2, -94.0), (5.2, -102.0)]:
            self._box((bx, 1.2, bz - 1.2), (bx + 3.0, 2.42, bz + 1.2), color=cover_col, climbable=True, wallrun=False)

        # West Low Maintenance Vent Tunnel
        self._box((-13.98, 2.35, -106.5), (-11.3, 5.2, -83.5), color=dark_wall, climbable=True, wallrun=False)
        self._box((-11.8, 1.2, -104.5), (-11.3, 2.35, -85.5), color=dark_wall, climbable=False, wallrun=False)

        # East High Parkour Route (catwalks flush with embedded East Chevron wall-run panel!)
        self._box((9.8, 1.2, -82.2), (12.2, 2.30, -80.2), color=cover_col, climbable=True, wallrun=False)
        self._box((11.2, 1.2, -85.2), (13.8, 3.35, -82.4), color=cover_col, climbable=True, wallrun=False)
        self._box((10.8, 3.95, -94.5), (13.98, 4.25, -85.2), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)
        self._box((9.5, 3.95, -110.5), (13.98, 4.25, -104.5), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)

        # Terminal 2 Armored Observation Alcove (connected solid front wall shielding Dossier 2/3, entered from open rear)
        self._box((-3.4, 1.2, -115.6), (-3.0, 4.4, -110.5), color=dark_wall, climbable=False, wallrun=False)
        self._box((3.0, 1.2, -115.6), (3.4, 4.4, -110.5), color=dark_wall, climbable=False, wallrun=False)
        self._box((-3.0, 1.2, -110.9), (3.0, 4.4, -110.5), color=dark_wall, climbable=False, wallrun=True)

        self._light((-11.5, 4.6, -81.5), 12.0, (0.25, 0.78, 0.95))
        self._light((-7.0, 7.5, -88.0), 16.0, (0.28, 0.85, 0.95))
        self._light((7.0, 7.5, -96.0), 16.0, (0.28, 0.85, 0.95))
        self._light((0.0, 5.2, -113.0), 12.0, (0.20, 1.0, 0.72))

        self._partition_z_with_door(-118.0, 0.5, -14.0, 14.0, 1.2, 10.5, -2.2, 2.2, 4.3, color=wall_col)
        self.doors.append(HydraulicDoor(
            "door_zone4",
            (-2.18, 1.2, -118.14),
            (2.18, 4.3, -117.86),
            slide_offset=(0.0, 3.05, 0.0),
            locked=True,
            requires="Terminal 2 Override",
        ))

        # ==================================================================
        # ZONE 4: HIGH-SECURITY COMMAND VAULT (z = -118.0 to -152.0, floor y = 1.2)
        # ==================================================================
        self._box((-13.0, -4.0, -152.0), (13.0, 1.2, -118.0), color=floor_col, mat_type=1, climbable=False, wallrun=False)
        self._box((-13.0, 9.0, -152.0), (13.0, 10.5, -118.0), color=dark_wall, climbable=False, wallrun=False)
        self._box((-15.0, -4.0, -152.25), (-13.0, 10.5, -118.25), color=wall_col, climbable=False, wallrun=True)
        self._box((13.0, -4.0, -152.25), (15.0, 10.5, -118.25), color=wall_col, climbable=False, wallrun=True)

        # Obsidian Pillars & Tactical Holotables
        for px, pz in [(-5.5, -126.0), (5.5, -126.0), (-5.5, -137.0), (5.5, -137.0)]:
            self._box((px - 0.9, 1.2, pz - 0.9), (px + 0.9, 8.98, pz + 0.9), color=dark_wall, climbable=False, wallrun=True)
        for hx, hz in [(-9.5, -131.5), (0.0, -130.5), (9.5, -131.5), (-4.2, -141.5), (4.2, -141.5)]:
            self._box((hx - 1.7, 1.2, hz - 0.9), (hx + 1.7, 2.38, hz + 0.9), color=cover_col, climbable=True, wallrun=False)

        # Raised Director Vault Platform
        self._box((-3.8, 1.2, -149.2), (3.8, 2.35, -144.8), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)
        self._box((-5.2, 1.2, -147.8), (-3.8, 1.78, -146.0), color=catwalk_col, climbable=True, wallrun=False)

        self._light((0.0, 7.2, -125.0), 16.0, (0.95, 0.55, 0.25))
        self._light((-7.0, 7.0, -138.0), 15.0, (0.35, 0.78, 1.0))
        self._light((7.0, 7.0, -138.0), 15.0, (0.35, 0.78, 1.0))
        self._light((0.0, 5.5, -147.0), 13.0, (1.0, 0.82, 0.28))

        # Partition to Stage 4 (Sniper Overwatch Chasm) at z = -152.0: spans full [-17.0..17.0, -8.5..12.6]
        self._partition_z_with_door(-152.0, 0.5, -17.0, 17.0, 1.2, 12.6, -2.4, 2.4, 4.5, color=wall_col)
        self._box((-17.0, -8.5, -152.25), (17.0, 1.2, -151.75), color=dark_wall, climbable=False, wallrun=False)
        self.doors.append(HydraulicDoor(
            "door_zone5",
            (-2.38, 1.2, -152.14),
            (2.38, 4.5, -151.86),
            slide_offset=(0.0, 3.25, 0.0),
            locked=True,
            requires="Master Hangar Override (Terminal 3)",
        ))

        # ==================================================================
        # STAGE 4 (ZONE 5): SNIPER OVERWATCH CHASM (z = -152.0 to -197.0)
        # 30% larger footprint than Stage 3 (45m long x 34m wide, 10.0m interior height y=1.2..11.2)
        # ==================================================================
        # Ceiling & West Outer Wall
        self._box((-17.0, 11.2, -196.75), (17.0, 12.6, -152.25), color=dark_wall, climbable=False, wallrun=False)
        self._box((-19.0, -8.5, -196.75), (-17.0, 12.6, -152.25), color=wall_col, climbable=False, wallrun=False)

        # Entry Safe Vestibule (z = -152.25 to -156.2) + Blast Shield protecting doorway & routing to West walkway
        self._box((-17.0, -8.5, -156.2), (3.4, 1.2, -152.25), color=floor_col, mat_type=1, climbable=False, wallrun=False)
        self._box((-10.95, 1.2, -156.2), (3.4, 7.4, -155.6), color=dark_wall, climbable=False, wallrun=False)
        self._box((2.8, 1.2, -155.6), (3.4, 7.4, -152.25), color=dark_wall, climbable=False, wallrun=False)

        # Player West Walkway (x = -17.0 to -11.0, y = 1.2, z = -156.2 to -196.75)
        self._box((-17.0, -8.5, -196.75), (-11.0, 1.2, -156.2), color=floor_col, mat_type=1, climbable=False, wallrun=False)

        # THE 3 SOLID COVER WALLS WITH OPEN GAPS BETWEEN EACH OTHER along the chasm edge (x = -11.65 .. -10.95)
        # - Gap 1 (Entry Crossing): z = -156.2 to -160.2 (4.0m open gap)
        # - Cover Wall 1:           z = -160.2 to -169.2 (9.0m solid cover wall)
        # - Gap 2 (Mid Crossing 1): z = -169.2 to -174.6 (5.4m open gap)
        # - Cover Wall 2:           z = -174.6 to -183.6 (9.0m solid cover wall)
        # - Gap 3 (Mid Crossing 2): z = -183.6 to -189.0 (5.4m open gap)
        # - Cover Wall 3:           z = -189.0 to -196.75 (7.75m solid cover wall shielding exit to Stage 5)
        cover_wall_spans = [
            (-169.2, -160.2, True, True),
            (-183.6, -174.6, True, True),
            (-196.75, -189.0, False, True),
        ]
        for wz0, wz1, flange_north, flange_south in cover_wall_spans:
            self._box((-11.65, 1.2, wz0), (-10.95, 7.2, wz1), color=wall_col, climbable=False, wallrun=True)
            # Subtle inward side-buttresses so hugging behind any of the 3 walls blocks diagonal crossfire too
            if flange_south:
                self._box((-12.85, 1.2, wz1 - 0.55), (-11.65, 7.2, wz1), color=dark_wall, climbable=False, wallrun=False)
            if flange_north:
                self._box((-12.85, 1.2, wz0), (-11.65, 7.2, wz0 + 0.55), color=dark_wall, climbable=False, wallrun=False)

        # Beyond the 3 walls: NO FLOOR — same subterranean Cryo-Coolant Acid Pit from Zone 2!
        self._box((3.4, -8.5, -156.2), (17.0, -7.2, -152.25), color=(0.05, 0.75, 0.70), mat_type=6, climbable=False, wallrun=False, solid=True, occludes=False, hazard=True, tag="coolant")
        self._box((-11.0, -8.5, -196.75), (17.0, -7.2, -156.2), color=(0.05, 0.75, 0.70), mat_type=6, climbable=False, wallrun=False, solid=True, occludes=False, hazard=True, tag="coolant")

        # Far East Wall WITH 3 RECESSED DOORWAY OPENINGS directly behind the 3 Sniper Ledges!
        sniper_z_centers = (-163.5, -176.5, -189.5)
        door_half_w = 1.15
        # Lower East wall below sniper ledges (y = -8.5 .. 2.80) & Upper East wall above doorways (y = 5.35 .. 12.6)
        self._box((17.0, -8.5, -196.75), (19.0, 2.80, -152.25), color=wall_col, climbable=False, wallrun=False)
        self._box((17.0, 5.35, -196.75), (19.0, 12.6, -152.25), color=wall_col, climbable=False, wallrun=False)

        # Middle East wall band (y = 2.80 .. 5.35) split cleanly around the 3 sniper doorway openings
        east_wall_z_segs = [
            (sniper_z_centers[0] + door_half_w, -152.25),
            (sniper_z_centers[1] + door_half_w, sniper_z_centers[0] - door_half_w),
            (sniper_z_centers[2] + door_half_w, sniper_z_centers[1] - door_half_w),
            (-196.75, sniper_z_centers[2] - door_half_w),
        ]
        for ez0, ez1 in east_wall_z_segs:
            self._box((17.0, 2.80, ez0), (19.0, 5.35, ez1), color=wall_col, climbable=False, wallrun=False)

        # Build the 3 Elevated Sniper Overwatch Ledges + Waist-High Railings + Recessed Door Openings Behind Them!
        rail_col = (0.34, 0.39, 0.48)
        for zc in sniper_z_centers:
            # Cantilevered Sniper Ledge across the acid abyss (top surface y = 2.80)
            self._box((12.50, 2.25, zc - 3.80), (17.0, 2.80, zc + 3.80), color=catwalk_col, mat_type=1, climbable=False, wallrun=False)

            # Waist-high Railing (0.94m tall: y = 2.80 .. 3.74 — genuine railing height, well below y=4.14..4.34 sniper rifle/eyes!)
            self._box((12.50, 3.62, zc - 3.80), (12.64, 3.74, zc + 3.80), color=rail_col, climbable=False, wallrun=False, occludes=False)
            self._box((12.52, 3.20, zc - 3.66), (12.62, 3.28, zc + 3.66), color=rail_col, climbable=False, wallrun=False, occludes=False)
            for pz in (zc - 3.72, zc - 1.25, zc + 1.25, zc + 3.72):
                self._box((12.50, 2.80, pz - 0.07), (12.64, 3.62, pz + 0.07), color=dark_wall, climbable=False, wallrun=False, occludes=False)
            # Side railings on North/South edges of the sniper ledge
            for sz_min, sz_max in ((zc - 3.80, zc - 3.66), (zc + 3.66, zc + 3.80)):
                self._box((12.64, 3.62, sz_min), (16.98, 3.74, sz_max), color=rail_col, climbable=False, wallrun=False, occludes=False)
                self._box((16.82, 2.80, sz_min), (16.98, 3.62, sz_max), color=dark_wall, climbable=False, wallrun=False, occludes=False)

            # Open Doorway Recess directly behind each sniper (x = 17.0 .. 19.3, y = 2.80 .. 5.35)
            self._box((17.0, 2.25, zc - door_half_w), (19.35, 2.80, zc + door_half_w), color=dark_wall, climbable=False, wallrun=False)
            self._box((19.0, 2.80, zc - door_half_w), (19.35, 5.35, zc + door_half_w), color=(0.06, 0.07, 0.10), climbable=False, wallrun=False)
            self._box((17.0, 5.35, zc - door_half_w), (19.35, 5.60, zc + door_half_w), color=dark_wall, climbable=False, wallrun=False)
            # Proud doorframe header light above the open sniper doorway
            self._box((16.86, 5.44, zc - 0.85), (17.0, 5.58, zc + 0.85), color=(1.0, 0.36, 0.16), mat_type=4, climbable=False, wallrun=False)

        # Stage 4 Atmospheric Lighting (corridor lights + bright warm floodlights over all 3 sniper ledges/doors + acid glow)
        self._light((-14.0, 6.8, -162.0), 17.0, (0.28, 0.82, 1.0))
        self._light((-14.0, 6.8, -179.0), 17.0, (0.28, 0.82, 1.0))
        self._light((-14.0, 6.5, -193.0), 14.0, (0.20, 1.0, 0.68))
        for zc in sniper_z_centers:
            self._light((14.8, 4.9, zc), 17.0, (1.0, 0.72, 0.46))
        self._light((2.0, -3.5, -175.0), 24.0, (0.10, 0.92, 0.82))

        # Partition to Stage 5 (Ascension Parkour Tower) at z = -197.0 (lower doorway + upper wall with Leg 5 panel embedded flush!)
        self._partition_z_with_door(-197.0, 0.5, -19.0, 19.0, 1.2, 4.5, -15.8, -12.2, 4.5, color=wall_col)
        self._wall_with_embedded_panels(
            "z", -197.25, -196.75, -19.0, 19.0, 4.5, 33.8,
            panels=[(-6.8, 13.8, 0.5, 20.4)],
            wall_color=wall_col,
            wall_wallrun=False,
        )
        self._box((-19.0, -8.5, -197.25), (19.0, 1.2, -196.75), color=dark_wall, climbable=False, wallrun=False)
        self.doors.append(HydraulicDoor(
            "door_zone6",
            (-15.78, 1.2, -197.14),
            (-12.22, 4.5, -196.86),
            slide_offset=(0.0, 3.25, 0.0),
            locked=False,
            requires="",
        ))

        # ==================================================================
        # STAGE 5 (ZONE 6): THE ASCENSION PARKOUR TOWER (z = -197.25 to -223.0)
        # 3x the height of Stage 4 (~31.4m vertical shaft: y = 1.2 base up to y = 32.6 roof!)
        # ==================================================================
        self._box((-19.0, -4.0, -223.0), (7.0, 1.2, -197.25), color=floor_col, mat_type=1, climbable=False, wallrun=False)
        self._box((-19.0, 32.6, -223.0), (7.0, 33.8, -197.25), color=dark_wall, climbable=False, wallrun=False)
        # Outer West & East Tower Walls with all 4 Chevron Wall-Run Panels embedded completely flush (zero Z-fighting!)
        self._wall_with_embedded_panels(
            "x", -21.0, -19.0, -223.5, -197.25, -4.0, 33.8,
            panels=[(-215.2, 9.4, -203.8, 16.0), (-215.2, 23.2, -203.8, 29.8)],
            wall_color=wall_col,
            wall_wallrun=False,
        )
        self._wall_with_embedded_panels(
            "x", 7.0, 9.0, -223.5, -197.25, -4.0, 33.8,
            panels=[(-215.2, 4.6, -203.8, 11.2), (-215.2, 17.0, -203.8, 23.8)],
            wall_color=wall_col,
            wall_wallrun=False,
        )
        self._box((-21.0, -4.0, -225.0), (9.0, 33.8, -223.0), color=wall_col, climbable=False, wallrun=False)

        # Central Structural Reactor Column supporting the Summit VTOL Helipad
        self._box((-7.2, 1.2, -211.2), (-4.8, 25.90, -208.8), color=dark_wall, climbable=False, wallrun=True)

        # LEG 1 (South Wall Vault Staircase, West -> East: y = 1.2 -> 5.40)
        self._box((-10.6, 1.2, -202.8), (-7.2, 2.45, -198.2), color=cover_col, climbable=True, wallrun=False)
        self._box((-5.8, 1.2, -202.8), (-1.8, 3.95, -198.2), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)
        self._box((-0.2, 4.85, -204.2), (6.95, 5.40, -197.3), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 2 (Lower East Embedded Chevron Wall-Run, South -> North: y = 5.40 -> 8.10)
        self._box((3.2, 6.25, -212.2), (6.98, 6.75, -208.8), color=catwalk_col, climbable=True, wallrun=False)
        self._box((0.5, 7.55, -222.9), (6.95, 8.10, -215.2), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 3 (North Skybridge Crouch-Slide Under Cryo-Duct + Horizontal/Rising Shuttle: y = 8.10 -> 10.10)
        self._box((-8.8, 7.55, -221.8), (0.5, 8.10, -217.2), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)
        # Overhead Cryo-Duct (upper duct y=9.36..12.2 + non-overlapping cyan slide-marker lip y=9.24..9.36 -> 1.14m crouch-slide gap!)
        self._box((-6.2, 9.36, -222.95), (-4.4, 12.2, -217.0), color=(0.28, 0.33, 0.40), climbable=False, wallrun=False)
        self._box((-6.14, 9.24, -221.8), (-4.46, 9.36, -217.2), color=(0.12, 0.90, 1.0), mat_type=4, climbable=False, wallrun=False, solid=True, occludes=True)
        self.moving_platforms.append(MovingPlatform(
            "leg3_shuttle",
            (-11.6, 7.65, -221.6), (-9.0, 8.15, -217.4),
            travel_offset=(-2.4, 1.20, 0.0),
            period=5.4,
            phase=0.0,
            accent_color=(0.15, 0.92, 1.0),
        ))
        self._box((-18.95, 9.55, -222.9), (-14.2, 10.10, -215.0), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 4 (Lower West Embedded Chevron Wall-Run, North -> South: y = 10.10 -> 13.00 Mid-Tower Checkpoint Deck)
        self._box((-18.98, 11.05, -211.8), (-15.2, 11.55, -208.4), color=catwalk_col, climbable=True, wallrun=False)
        self._box((-18.95, 12.45, -204.2), (-11.8, 13.00, -197.3), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 5 (Mid-South Hydraulic Elevator Lift + Embedded Chevron Wall-Run Crossover, West -> East: y = 13.00 -> 17.80)
        self.moving_platforms.append(MovingPlatform(
            "leg5_lift",
            (-10.4, 12.50, -202.8), (-7.0, 13.02, -198.4),
            travel_offset=(0.0, 2.20, 0.0),
            period=5.6,
            phase=0.25,
            accent_color=(1.0, 0.72, 0.18),
        ))
        self._box((-4.6, 15.65, -202.8), (-1.2, 16.20, -199.4), color=catwalk_col, climbable=True, wallrun=False)
        self._box((0.5, 17.25, -204.2), (6.95, 17.80, -197.3), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 6 (Upper East Embedded Chevron Wall-Run, South -> North: y = 17.80 -> 20.70)
        self._box((3.2, 18.75, -211.8), (6.98, 19.25, -208.4), color=catwalk_col, climbable=True, wallrun=False)
        self._box((0.2, 20.15, -222.9), (6.95, 20.70, -215.2), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 7 (Upper North Twin Counter-Timed Moving Shuttles, East -> West: y = 20.70 -> 24.00)
        self.moving_platforms.append(MovingPlatform(
            "leg7_east",
            (-5.2, 21.45, -222.0), (-1.6, 21.97, -218.4),
            travel_offset=(0.0, 0.0, 3.20),
            period=5.2,
            phase=0.0,
            accent_color=(0.15, 0.92, 1.0),
        ))
        self.moving_platforms.append(MovingPlatform(
            "leg7_west",
            (-10.2, 22.10, -218.8), (-6.8, 22.62, -215.2),
            travel_offset=(0.0, 0.85, -3.20),
            period=5.2,
            phase=0.35,
            accent_color=(0.20, 1.0, 0.68),
        ))
        self._box((-18.95, 23.45, -222.9), (-11.6, 24.00, -215.0), color=floor_col, mat_type=1, climbable=True, wallrun=False)

        # LEG 8 (Final Summit Embedded Wall-Run & Ascending Extraction Ferry onto VTOL Helipad: y = 24.00 -> 26.80!)
        self._box((-18.98, 24.90, -212.5), (-15.0, 25.45, -207.5), color=catwalk_col, mat_type=1, climbable=True, wallrun=False)
        self.moving_platforms.append(MovingPlatform(
            "leg8_summit",
            (-14.8, 24.95, -212.1), (-12.2, 25.45, -207.9),
            travel_offset=(1.20, 1.10, 0.0),
            period=4.8,
            phase=0.10,
            accent_color=(0.20, 1.0, 0.62),
        ))
        self._box((-10.8, 25.90, -214.8), (-1.2, 26.80, -205.2), color=(0.18, 0.23, 0.30), mat_type=1, climbable=True, wallrun=False)

        # Ascending 3D Tower Lights (automatically streamed by 3D proximity as player climbs!)
        self._light((-12.0, 5.0, -201.0), 18.0, (0.22, 0.85, 1.0))
        self._light((3.5, 9.5, -210.0), 18.0, (0.15, 0.95, 1.0))
        self._light((-6.0, 11.5, -219.5), 18.0, (1.0, 0.72, 0.25))
        self._light((-15.0, 15.5, -204.0), 18.0, (0.22, 0.88, 1.0))
        self._light((3.5, 21.0, -204.0), 19.0, (0.18, 0.92, 1.0))
        self._light((-6.0, 24.5, -219.5), 19.0, (0.25, 0.90, 1.0))
        self._light((-6.0, 30.8, -210.0), 25.0, (0.20, 1.0, 0.62))

        # ==================================================================
        # 3 STORY DATA TERMINALS (UNCOVERING WHY YOU WERE KIDNAPPED!)
        # ==================================================================
        self.terminals = [
            {
                "id": 1,
                "code": "DOSSIER 01 // INTAKE ARCHIVE",
                "title": "ACQUISITION LOG #404: 'PHASE-KINESTHETIC ANOMALY'",
                "pos": np.array([-6.8, 0.0, -26.5], dtype=np.float32),
                "yaw": math.radians(35.0),
                "read": False,
                "door_to_open": "door_zone2",
                "checkpoint_idx": 1,
                "unlock_msg": "Cryo-Coolant Chasm Bulkhead OPEN",
                "lines": [
                    "SUBJECT: Detainee #404   |   CAPTURE SITE: Metro Sector 7 Transit Collapse",
                    "",
                    "Three months ago, trauma-scanners flagged an impossible neurological signature",
                    "when Subject 404 survived a 40-meter structural collapse unscathed.",
                    "",
                    "Subject's motor cortex exhibits zero-latency spatial reflex adaptation—dubbed",
                    "'Phase-Kinesthetic Resonance.' Vanguard Helix staged Subject's disappearance",
                    "forty-eight hours ago and transported them to Sub-Level 4 (Blacksite Aegis-9).",
                    "",
                    ">> CIPHER NOTE: Keep moving across the Coolant Chasm to Biokinetics—that's",
                    ">> where Director Kael hid what they actually plan to use your brain for.",
                ],
            },
            {
                "id": 2,
                "code": "DOSSIER 02 // BIOKINETICS LAB",
                "title": "PROJECT EIDOLON: LETHAL NEURAL EXTRACTION",
                "pos": np.array([0.0, 1.2, -113.8], dtype=np.float32),
                "yaw": 0.0,
                "read": False,
                "door_to_open": "door_zone4",
                "checkpoint_idx": 2,
                "unlock_msg": "Command Overwatch Vault Bulkhead OPEN",
                "lines": [
                    "CLASSIFICATION: OMEGA BLACK   |   LEAD: Director V. Kael",
                    "",
                    "Vanguard Helix's autonomous combat sleeper-frames ('Eidolons') fail at extreme",
                    "parkour velocities—synthetic neural nets suffer gyroscopic cascade failure.",
                    "",
                    "SOLUTION: Destructive cortical mapping of Subject #404 scheduled for 04:00.",
                    "Extracting 404's living cerebellum will let Helix mass-produce 10,000 tireless",
                    "corporate assassination units—killing the host in the process.",
                    "",
                    ">> CIPHER NOTE: One terminal left inside the Command Vault ahead. Brace yourself",
                    ">> for who signed your original clearance, then take the Master Hangar Override!",
                ],
            },
            {
                "id": 3,
                "code": "DOSSIER 03 // DIRECTOR'S BLACK-BOX",
                "title": "DIRECTIVE OMEGA: THE MEMORY WIPE GAMBIT",
                "pos": np.array([0.0, 2.35, -147.0], dtype=np.float32),
                "yaw": 0.0,
                "read": False,
                "door_to_open": "door_zone5",
                "checkpoint_idx": 4,
                "unlock_msg": "SNIPER OVERWATCH BULKHEAD OPEN — STAY BEHIND COVER WALLS!",
                "lines": [
                    "INTERNAL SECURITY ALERT // SUBJECT 404 BIOMETRIC MATCH:",
                    "Detainee #404 is FORMER HELIX LEAD TEST-RUNNER K. VANCE (Clearance Level 9).",
                    "",
                    "Six months ago, you discovered Project Eidolon and conspired with your sister,",
                    "Dr. Elena Vance ('CIPHER'), to destroy it. Because Sub-Level 4 is air-gapped,",
                    "you deliberately wiped your own episodic memory to pass Helix's polygraph",
                    "scanners—allowing yourself to be kidnapped straight into the facility core!",
                    "",
                    ">> CIPHER LIVE COMMS: 'Watch out—Rail-Snipers are perched across the acid",
                    ">> chasm ahead! Hide behind the 3 walls, then parkour up the Ascension Tower!'",
                ],
            },
        ]

    def create_guards(self) -> list[Guard]:
        """Spawn 7 competent Helix Security Guards with patrols, lookout posts, & squad chokepoints."""
        return [
            # Zone 1: Containment Guard patrolling clear perimeter aisles around central cover islands
            Guard(
                guard_id=1,
                sector_id=1,
                waypoints=[
                    {"pos": (-2.4, 0.0, -14.0), "yaw": 180.0, "lookout": 2.4},
                    {"pos": (5.1, 0.0, -14.0), "yaw": 170.0, "lookout": 2.0},
                    {"pos": (5.1, 0.0, -24.2), "yaw": 90.0, "lookout": 2.2},
                    {"pos": (-6.2, 0.0, -24.2), "yaw": 20.0, "lookout": 2.6},
                    {"pos": (-6.2, 0.0, -14.0), "yaw": 180.0, "lookout": 2.0},
                ],
                chokepoint={"pos": (0.0, 0.0, -26.5), "yaw": 180.0},
            ),
            # Zone 3: Biokinetics Atrium Squad (West Patrol, East Patrol, Central Raised Lookout!)
            Guard(
                guard_id=2,
                sector_id=3,
                waypoints=[
                    {"pos": (-4.5, 1.2, -84.0), "yaw": 0.0, "lookout": 2.2},
                    {"pos": (-4.5, 1.2, -104.5), "yaw": 180.0, "lookout": 2.6},
                    {"pos": (-10.2, 1.2, -104.5), "yaw": 180.0, "lookout": 2.0},
                    {"pos": (-10.2, 1.2, -84.5), "yaw": 0.0, "lookout": 2.0},
                ],
                chokepoint={"pos": (-4.2, 1.2, -108.5), "yaw": 180.0},
            ),
            Guard(
                guard_id=3,
                sector_id=3,
                waypoints=[
                    {"pos": (4.2, 1.2, -104.0), "yaw": 180.0, "lookout": 2.4},
                    {"pos": (4.2, 1.2, -84.5), "yaw": 0.0, "lookout": 2.2},
                    {"pos": (9.2, 1.2, -88.0), "yaw": 0.0, "lookout": 2.0},
                    {"pos": (9.2, 1.2, -103.5), "yaw": 180.0, "lookout": 2.4},
                ],
                chokepoint={"pos": (4.2, 1.2, -108.5), "yaw": 180.0},
            ),
            Guard(
                guard_id=4,
                sector_id=3,
                waypoints=[
                    {"pos": (-1.5, 2.35, -94.0), "yaw": 180.0, "lookout": 3.8},
                    {"pos": (1.5, 2.35, -96.0), "yaw": 0.0, "lookout": 3.6},
                ],
                chokepoint={"pos": (0.0, 2.35, -95.0), "yaw": 180.0},
            ),
            # Zone 4: Command Overwatch Vault Elite Squad
            Guard(
                guard_id=5,
                sector_id=4,
                waypoints=[
                    {"pos": (-8.2, 1.2, -124.0), "yaw": 0.0, "lookout": 2.2},
                    {"pos": (-8.2, 1.2, -142.0), "yaw": 90.0, "lookout": 2.5},
                    {"pos": (-2.5, 1.2, -135.0), "yaw": 180.0, "lookout": 2.2},
                ],
                chokepoint={"pos": (-5.5, 1.2, -144.0), "yaw": 180.0},
            ),
            Guard(
                guard_id=6,
                sector_id=4,
                waypoints=[
                    {"pos": (8.2, 1.2, -142.0), "yaw": 180.0, "lookout": 2.4},
                    {"pos": (8.2, 1.2, -124.0), "yaw": 0.0, "lookout": 2.2},
                    {"pos": (2.5, 1.2, -135.0), "yaw": 180.0, "lookout": 2.2},
                ],
                chokepoint={"pos": (5.5, 1.2, -144.0), "yaw": 180.0},
            ),
            Guard(
                guard_id=7,
                sector_id=4,
                waypoints=[
                    {"pos": (-2.8, 1.2, -143.2), "yaw": 180.0, "lookout": 3.5},
                    {"pos": (2.8, 1.2, -143.2), "yaw": 180.0, "lookout": 3.5},
                ],
                chokepoint={"pos": (0.0, 1.2, -143.2), "yaw": 180.0},
            ),
        ]

    def create_snipers(self) -> list[Sniper]:
        """Spawn 3 Overwatch Rail-Snipers on Stage 4's far-side ledges across the acid abyss."""
        return [
            Sniper(sniper_id=1, pos=(13.85, 2.80, -163.5), base_yaw_deg=-90.0, sweep_deg=24.0, phase_offset=0.0),
            Sniper(sniper_id=2, pos=(13.85, 2.80, -176.5), base_yaw_deg=-90.0, sweep_deg=26.0, phase_offset=2.1),
            Sniper(sniper_id=3, pos=(13.85, 2.80, -189.5), base_yaw_deg=-90.0, sweep_deg=24.0, phase_offset=4.2),
        ]

    def get_moving_platform(self, platform_id: str | None) -> MovingPlatform | None:
        if not platform_id:
            return None
        for mp in self.moving_platforms:
            if mp.id == platform_id:
                return mp
        return None

    def advance_kinematics(self, dt: float):
        """Advance hydraulic doors and moving platforms prior to building active colliders."""
        dt = min(dt, 0.05)
        for d in self.doors:
            d.update(dt)
        for mp in self.moving_platforms:
            mp.update(dt)
        self._kinematics_advanced_this_step = True

    def get_active_colliders(self) -> list[AABB]:
        out = list(self.static_boxes)
        for d in self.doors:
            if d.open_progress < 0.92:
                out.append(d.current_aabb())
        for mp in self.moving_platforms:
            out.append(mp.current_aabb())
        return out

    def get_zone_name(self, pos: np.ndarray) -> str:
        z = float(pos[2])
        if z > -30.0:
            return "CONTAINMENT BLOCK B-07"
        if z > -78.0:
            return "CRYO-COOLANT CHASM"
        if z > -118.0:
            return "BIOKINETICS ATRIUM"
        if z > -152.0:
            return "COMMAND OVERWATCH VAULT"
        if z > -197.0:
            return "SNIPER OVERWATCH CHASM"
        return "ASCENSION PARKOUR TOWER"

    def all_terminals_read(self) -> bool:
        return all(t["read"] for t in self.terminals)

    def get_current_objective(self) -> tuple[str, np.ndarray]:
        if not self.keycard_collected:
            return "Pick up Dropped Keycard & Note [E]", self.keycard_pos + np.array([0.0, 0.4, 0.0], dtype=np.float32)
        cell_door = self.doors[0]
        if not cell_door.is_open:
            return "Unlock Containment Cell Door [E]", np.array([0.0, 1.35, 0.2], dtype=np.float32)
        for t in self.terminals:
            if not t["read"]:
                idx = t["id"]
                return f"Hack Dossier {idx}/3 to learn why you were taken [E]", t["pos"] + np.array([0.0, 1.35, 0.0], dtype=np.float32)
        if self.active_checkpoint_idx < 5:
            return "Hide behind the 3 walls to cross Sniper Overwatch!", np.array([-14.0, 2.6, -197.0], dtype=np.float32)
        return "Parkour up the Ascension Tower to Extraction Pad!", self.extraction_pos + np.array([0.0, 1.4, 0.0], dtype=np.float32)

    def throw_distraction_bolt(self, origin: np.ndarray, direction: np.ndarray):
        self.distraction_bolts.append({
            "pos": origin.copy(),
            "vel": direction * 15.5 + np.array([0.0, 2.6, 0.0], dtype=np.float32),
            "ttl": 3.5,
            "bounced": False,
        })

    def spawn_sound_ripple(self, pos: np.ndarray, max_radius: float):
        self.sound_ripples.append({
            "pos": pos.copy(),
            "max_radius": float(max_radius),
            "ttl": 0.65,
            "max_ttl": 0.65,
        })

    def spawn_enemy_projectile(self, pos: np.ndarray, vel: np.ndarray, yaw: float, damage: float = 24.0, kind: str = "stun", ttl: float = 2.4):
        self.enemy_projectiles.append({
            "pos": pos.copy(),
            "vel": vel.copy(),
            "yaw": float(yaw),
            "ttl": float(ttl),
            "damage": float(damage),
            "kind": kind,
        })

    def update(self, dt: float, player, guards: list[Guard], colliders: list[AABB], audio=None) -> list[dict]:
        """Advance doors (if not pre-stepped), thrown distraction bolts, sound ripples, checkpoints, & projectiles."""
        dt = min(dt, 0.05)
        extra_noises = []

        if not self._kinematics_advanced_this_step:
            for d in self.doors:
                d.update(dt)
            for mp in self.moving_platforms:
                mp.update(dt)
        self._kinematics_advanced_this_step = False

        # Update sector checkpoints automatically as player progresses horizontally & vertically!
        for idx, cp in enumerate(self.checkpoints):
            if idx > self.active_checkpoint_idx:
                if (
                    float(player.pos[2]) <= float(cp["pos"][2]) + 1.8
                    and float(player.pos[1]) >= float(cp["pos"][1]) - 1.2
                ):
                    self.active_checkpoint_idx = idx

        # Update thrown distraction bolts
        alive_bolts = []
        for b in self.distraction_bolts:
            b["ttl"] -= dt
            if b["ttl"] <= 0.0:
                continue
            b["vel"][1] -= 18.0 * dt
            nxt = b["pos"] + b["vel"] * dt
            pt_min = nxt - 0.08
            pt_max = nxt + 0.08
            hit = False
            for box in colliders:
                if box.solid and not box.hazard and box.intersects_aabb(pt_min, pt_max):
                    hit = True
                    break
            if hit:
                if not b["bounced"]:
                    b["bounced"] = True
                    b["vel"] *= -0.28
                    b["vel"][1] = abs(float(b["vel"][1])) + 1.4
                    extra_noises.append({"pos": b["pos"].copy(), "radius": 14.5, "kind": "decoy"})
                    self.spawn_sound_ripple(b["pos"], 9.5)
                    if audio:
                        audio.play("clink")
                else:
                    b["vel"][:] = 0.0
            else:
                b["pos"] = nxt
            alive_bolts.append(b)
        self.distraction_bolts = alive_bolts

        # Update sound ripples
        self.sound_ripples = [r for r in self.sound_ripples if (r.update({"ttl": r["ttl"] - dt}) or r["ttl"] > 0.0)]

        # Update enemy stun-pulse & high-velocity rail-sniper projectiles (sub-stepped so fast sniper rounds never tunnel!)
        alive_proj = []
        p_min = np.array([player.pos[0] - player.RADIUS, player.pos[1], player.pos[2] - player.RADIUS], dtype=np.float32)
        p_max = np.array([player.pos[0] + player.RADIUS, player.pos[1] + player.collider_height, player.pos[2] + player.RADIUS], dtype=np.float32)

        for pr in self.enemy_projectiles:
            pr["ttl"] -= dt
            if pr["ttl"] <= 0.0:
                continue

            spd = float(np.linalg.norm(pr["vel"]))
            n_sub = max(1, min(32, int(math.ceil((spd * dt) / 0.25))))
            step_v = pr["vel"] * (dt / float(n_sub))
            consumed = False

            for _ in range(n_sub):
                pr["pos"] = pr["pos"] + step_v
                b_mn = pr["pos"] - 0.11
                b_mx = pr["pos"] + 0.11

                # Check solid cover walls FIRST so ducking behind a wall blocks sniper shots cleanly!
                blocked = False
                for box in colliders:
                    if box.solid and box.intersects_aabb(b_mn, b_mx):
                        blocked = True
                        break
                if blocked:
                    consumed = True
                    break

                # Check player hit
                if (
                    b_mn[0] < p_max[0] and b_mx[0] > p_min[0]
                    and b_mn[1] < p_max[1] and b_mx[1] > p_min[1]
                    and b_mn[2] < p_max[2] and b_mx[2] > p_min[2]
                ):
                    self.last_damage_kind = pr.get("kind", "stun")
                    player.take_damage(float(pr.get("damage", 24.0)), audio)
                    consumed = True
                    break

            if not consumed:
                alive_proj.append(pr)
        self.enemy_projectiles = alive_proj

        return extra_noises
