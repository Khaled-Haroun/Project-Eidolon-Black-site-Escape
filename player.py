"""
First-Person 3D Parkour & Stealth Player Controller
Includes:
- Sprinting & Momentum Air-Control
- Half-Ledge Vaulting & High-Ledge Mantling (Climbing)
- Wall-Running with Camera Tilt & Wall-Jumping
- Silent Crouching, Crouch-Sliding under low gaps, & Slide-Jumping
- Light/Shadow Stealth Visibility & Acoustic Footstep/Decoy Noise Emission
"""

import math
import numpy as np
from math3d import AABB, forward_from_angles, normalize, ray_intersects_aabb, right_from_yaw


class Player:
    RADIUS = 0.34
    STAND_HEIGHT = 1.75
    CROUCH_HEIGHT = 1.02
    STAND_EYE = 1.62
    CROUCH_EYE = 1.00
    SLIDE_EYE = 0.84
    STEP_HEIGHT = 0.38

    WALK_SPEED = 5.4
    SPRINT_SPEED = 9.2
    CROUCH_SPEED = 3.0
    WALLRUN_SPEED = 9.8
    SLIDE_INITIAL_SPEED = 12.2

    GRAVITY = 20.5
    JUMP_SPEED = 7.55

    BASE_MOUSE_SENS = 0.0022
    MIN_SENSITIVITY = 0.20
    DEFAULT_SENSITIVITY = 1.00
    MAX_SENSITIVITY = 2.50

    def __init__(self, spawn_pos, spawn_yaw: float = 0.0):
        self.pos = np.array(spawn_pos, dtype=np.float32)  # Feet center (x, y, z)
        self.vel = np.zeros(3, dtype=np.float32)
        self.yaw = float(spawn_yaw)
        self.pitch = 0.0

        # Stance & collision state
        self.collider_height = self.STAND_HEIGHT
        self.eye_height = self.STAND_EYE
        self.on_ground = False
        self.coyote_timer = 0.0
        self.jump_buffer_timer = 0.0

        # Parkour states
        self.sprint_toggle_mode = True  # True = Toggle Shift (primary), False = Hold Shift [T]
        self.sprint_latched = False
        self.is_sprinting = False
        self.is_crouching = False
        self.crouch_toggle = False
        self.is_sliding = False
        self.slide_timer = 0.0
        self.slide_cooldown = 0.0
        self.slide_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)

        self.is_wall_running = False
        self.wall_run_timer = 0.0
        self.wall_normal = np.zeros(3, dtype=np.float32)
        self.wall_dir = np.zeros(3, dtype=np.float32)
        self.wall_side = 0  # -1 = wall on left, +1 = wall on right
        self.last_wall_normal = np.zeros(3, dtype=np.float32)
        self.same_wall_cooldown = 0.0

        self.is_mantling = False
        self.mantle_timer = 0.0
        self.mantle_duration = 0.34
        self.mantle_start = np.zeros(3, dtype=np.float32)
        self.mantle_target = np.zeros(3, dtype=np.float32)
        self.mantle_end_crouched = False
        self.mantle_keep_speed = 0.0
        self.can_ledge_hint = False
        self.wall_scramble_used = False
        self.standing_platform_id: str | None = None
        self.mantle_platform_id: str | None = None

        # Camera feel & juice
        self.camera_sensitivity = self.DEFAULT_SENSITIVITY
        self.camera_roll = 0.0
        self.current_fov = 75.0
        self.bob_phase = 0.0
        self.landing_dip = 0.0

        # Stealth & Combat attributes
        self.health = 100.0
        self.time_since_hit = 10.0
        self.visibility = 0.5
        self.decoy_cooldown = 0.0
        self.footstep_noise_timer = 0.0
        self.hit_hazard = False

    def respawn(self, pos, yaw: float):
        self.pos = np.array(pos, dtype=np.float32)
        self.vel[:] = 0.0
        self.yaw = float(yaw)
        self.pitch = 0.0
        self.collider_height = self.STAND_HEIGHT
        self.eye_height = self.STAND_EYE
        self.on_ground = False
        self.is_sprinting = False
        self.is_crouching = False
        self.crouch_toggle = False
        self.is_sliding = False
        self.is_wall_running = False
        self.is_mantling = False
        self.wall_scramble_used = False
        self.standing_platform_id = None
        self.mantle_platform_id = None
        self.camera_roll = 0.0
        self.current_fov = 75.0
        self.health = 100.0
        self.hit_hazard = False

    def horizontal_speed(self) -> float:
        return float(math.hypot(float(self.vel[0]), float(self.vel[2])))

    def get_camera_eye(self) -> np.ndarray:
        bob_y = 0.0
        bob_x = 0.0
        if self.on_ground and not self.is_sliding and not self.is_mantling:
            hspd = self.horizontal_speed()
            if hspd > 0.6:
                amp = 0.048 if self.is_sprinting else (0.018 if self.is_crouching else 0.030)
                bob_y = math.sin(self.bob_phase * 2.0) * amp
                bob_x = math.cos(self.bob_phase) * amp * 0.6
        right = right_from_yaw(self.yaw)
        return self.pos + right * bob_x + np.array([0.0, self.eye_height + bob_y - self.landing_dip, 0.0], dtype=np.float32)

    def get_parkour_badge(self) -> str:
        if self.is_mantling:
            return "LEDGE CLIMB"
        if self.is_wall_running:
            return "WALL RUN"
        if self.is_sliding:
            return "CROUCH SLIDE"
        if self.is_crouching:
            return "CROUCH (SILENT)"
        if not self.on_ground:
            return "AIRBORNE"
        if self.is_sprinting and self.horizontal_speed() > 6.2:
            return "SPRINTING"
        return "READY"

    def set_camera_sensitivity(self, value: float) -> float:
        """Clamp and update camera look sensitivity multiplier."""
        self.camera_sensitivity = max(self.MIN_SENSITIVITY, min(self.MAX_SENSITIVITY, float(value)))
        return self.camera_sensitivity

    def apply_mouse_delta(self, dx: float, dy: float, sensitivity: float | None = None):
        eff_sens = (self.BASE_MOUSE_SENS * self.camera_sensitivity) if sensitivity is None else sensitivity
        self.yaw += dx * eff_sens
        self.pitch -= dy * eff_sens
        max_pitch = math.radians(86.0)
        self.pitch = max(-max_pitch, min(max_pitch, self.pitch))

    def take_damage(self, amount: float, audio=None):
        if self.health <= 0.0:
            return
        self.health = max(0.0, self.health - amount)
        self.time_since_hit = 0.0
        if audio:
            audio.play("damage")

    def _apply_moving_platform_carry(self, level, colliders: list[AABB]):
        """Carry the player smoothly with the currently ridden or mantled MovingPlatform."""
        if self.is_mantling and self.mantle_platform_id:
            mp = level.get_moving_platform(self.mantle_platform_id)
            if mp is not None:
                self.pos += mp.delta
                self.mantle_start += mp.delta
                self.mantle_target += mp.delta
        elif self.on_ground and self.standing_platform_id:
            mp = level.get_moving_platform(self.standing_platform_id)
            if mp is not None:
                self.pos += mp.delta
                self._depenetrate_xz(self.RADIUS, self.collider_height, colliders)

    def _inherit_platform_jump_velocity(self, level):
        """Add subtle natural carry momentum when jumping or slide-jumping off a MovingPlatform."""
        if self.standing_platform_id:
            mp = level.get_moving_platform(self.standing_platform_id)
            if mp is not None:
                self.vel[0] += float(mp.vel[0]) * 0.35
                self.vel[2] += float(mp.vel[2]) * 0.35
                self.vel[1] += max(0.0, float(mp.vel[1]) * 0.35)
            self.standing_platform_id = None

    def update(self, dt: float, inputs: dict, colliders: list[AABB], level, audio=None) -> list[dict]:
        """
        Advance parkour & stealth physics by dt seconds.
        Returns a list of acoustic noise events [{'pos': np.ndarray, 'radius': float, 'kind': str}].
        """
        dt = min(dt, 0.05)
        noise_events = []

        # Carry player smoothly along any active moving platform
        self._apply_moving_platform_carry(level, colliders)

        # Regenerate suit shield when out of fire
        self.time_since_hit += dt
        if self.time_since_hit > 3.5 and self.health < 100.0 and self.health > 0.0:
            self.health = min(100.0, self.health + 18.0 * dt)

        if self.decoy_cooldown > 0.0:
            self.decoy_cooldown = max(0.0, self.decoy_cooldown - dt)
        if self.slide_cooldown > 0.0:
            self.slide_cooldown = max(0.0, self.slide_cooldown - dt)
        if self.same_wall_cooldown > 0.0:
            self.same_wall_cooldown = max(0.0, self.same_wall_cooldown - dt)
        if self.coyote_timer > 0.0:
            self.coyote_timer = max(0.0, self.coyote_timer - dt)
        if self.jump_buffer_timer > 0.0:
            self.jump_buffer_timer = max(0.0, self.jump_buffer_timer - dt)

        if inputs.get("jump_pressed", False):
            self.jump_buffer_timer = 0.15

        if inputs.get("crouch_toggle_pressed", False):
            self.crouch_toggle = not self.crouch_toggle
        want_crouch = inputs.get("crouch_held", False) or self.crouch_toggle
        crouch_just_pressed = inputs.get("crouch_just_pressed", False)

        # Sprint input handling: supports BOTH Hold-Shift and Toggle-Shift!
        if self.sprint_toggle_mode:
            if inputs.get("sprint_just_pressed", False):
                self.sprint_latched = not self.sprint_latched
            sprint_intent = self.sprint_latched
        else:
            self.sprint_latched = False
            sprint_intent = inputs.get("sprint", False)

        fwd_flat = forward_from_angles(self.yaw, 0.0)
        right_flat = right_from_yaw(self.yaw)

        move_in = np.zeros(3, dtype=np.float32)
        if inputs.get("forward", False):
            move_in += fwd_flat
        if inputs.get("backward", False):
            move_in -= fwd_flat
        if inputs.get("right", False):
            move_in += right_flat
        if inputs.get("left", False):
            move_in -= right_flat
        has_move_input = float(np.linalg.norm(move_in)) > 0.05
        if has_move_input:
            move_in = normalize(move_in)

        # Update ledge climb hint for HUD reticle
        ledge_candidate = self._find_climbable_ledge(colliders, fwd_flat)
        self.can_ledge_hint = ledge_candidate is not None and not self.is_mantling

        # ------------------------------------------------------------------
        # 1. ACTIVE LEDGE CLIMB / HALF-LEDGE MANTLE
        # ------------------------------------------------------------------
        if self.is_mantling:
            self.mantle_timer += dt
            t = min(1.0, self.mantle_timer / max(self.mantle_duration, 0.01))
            # Two-stage kinematic curve: quick vertical lift first, then smooth forward pull onto the ledge!
            y_prog = 1.0 - (1.0 - t) ** 2.4
            xz_prog = t * t * (3.0 - 2.0 * t)
            self.pos[0] = self.mantle_start[0] + (self.mantle_target[0] - self.mantle_start[0]) * xz_prog
            self.pos[2] = self.mantle_start[2] + (self.mantle_target[2] - self.mantle_start[2]) * xz_prog
            self.pos[1] = self.mantle_start[1] + (self.mantle_target[1] - self.mantle_start[1]) * y_prog
            self.vel[:] = 0.0

            if t >= 1.0:
                self.is_mantling = False
                self.on_ground = True
                self.standing_platform_id = self.mantle_platform_id
                self.mantle_platform_id = None
                self.is_crouching = self.mantle_end_crouched
                self.collider_height = self.CROUCH_HEIGHT if self.is_crouching else self.STAND_HEIGHT
                self._depenetrate_xz(self.RADIUS, self.collider_height, colliders)
                if inputs.get("forward", False) and not self.is_crouching:
                    carry = max(self.mantle_keep_speed, self.WALK_SPEED)
                    self.vel[0] = fwd_flat[0] * carry
                    self.vel[2] = fwd_flat[2] * carry
            self._update_camera_feel(dt, colliders)
            self._compute_visibility(level)
            return noise_events

        # ------------------------------------------------------------------
        # 2. CHECK TRIGGER FOR LEDGE CLIMB (Half-ledge vault OR airborne grab)
        # ------------------------------------------------------------------
        want_climb = (
            self.jump_buffer_timer > 0.0
            or (not self.on_ground and (inputs.get("jump_held", False) or inputs.get("forward", False)) and self.vel[1] < 5.6)
        )
        if want_climb and ledge_candidate is not None and not self.is_wall_running:
            target_pos, end_crouch, delta_h, plat_id = ledge_candidate
            # Standing on ground: only mantle when jump was pressed (so walking along a crate doesn't auto-climb unexpectedly)
            if not self.on_ground or self.jump_buffer_timer > 0.0:
                self._start_mantle(target_pos, end_crouch, delta_h, audio, platform_id=plat_id)
                self.jump_buffer_timer = 0.0
                self._update_camera_feel(dt, colliders)
                self._compute_visibility(level)
                return noise_events

        # ------------------------------------------------------------------
        # 3. CROUCH SLIDE TRIGGER & UPDATE
        # ------------------------------------------------------------------
        hspd = self.horizontal_speed()
        if (
            not self.is_sliding
            and self.on_ground
            and crouch_just_pressed
            and self.slide_cooldown <= 0.0
            and (hspd >= 6.4 or (sprint_intent and hspd >= 5.2 and has_move_input))
        ):
            self.is_sliding = True
            self.slide_timer = 0.86
            self.slide_cooldown = 0.45
            self.is_sprinting = False
            self.collider_height = self.CROUCH_HEIGHT
            self.slide_dir = normalize(np.array([self.vel[0], 0.0, self.vel[2]], dtype=np.float32))
            if float(np.linalg.norm(self.slide_dir)) < 0.1:
                self.slide_dir = fwd_flat.copy()
            burst = max(hspd * 1.28, self.SLIDE_INITIAL_SPEED)
            self.vel[0] = self.slide_dir[0] * burst
            self.vel[2] = self.slide_dir[2] * burst
            noise_events.append({"pos": self.pos.copy(), "radius": 5.5, "kind": "slide"})
            if audio:
                audio.play("slide")

        if self.is_sliding:
            self.slide_timer -= dt
            self.collider_height = self.CROUCH_HEIGHT
            self.is_crouching = True

            # Slide-Jump! Preserves boosted horizontal velocity across wide platforming gaps!
            if self.jump_buffer_timer > 0.0 and self._can_uncrouch_to(self.CROUCH_HEIGHT + 0.25, colliders):
                self.is_sliding = False
                self.on_ground = False
                self.coyote_timer = 0.0
                self.jump_buffer_timer = 0.0
                self.vel[1] = self.JUMP_SPEED * 0.97
                boost_spd = max(self.horizontal_speed(), 10.6)
                self.vel[0] = self.slide_dir[0] * boost_spd
                self.vel[2] = self.slide_dir[2] * boost_spd
                self._inherit_platform_jump_velocity(level)
                if self._can_uncrouch_to(self.STAND_HEIGHT, colliders) and not want_crouch:
                    self.is_crouching = False
                    self.crouch_toggle = False
                    self.collider_height = self.STAND_HEIGHT
                if audio:
                    audio.play("jump")
            else:
                # Apply gentle slide friction + subtle steering
                steer = move_in * 3.5 * dt if has_move_input else np.zeros(3, dtype=np.float32)
                cur_horiz = np.array([self.vel[0], 0.0, self.vel[2]], dtype=np.float32) + steer
                spd = float(np.linalg.norm(cur_horiz))
                spd = max(0.0, spd - 6.8 * dt)
                if spd > 0.05:
                    cur_horiz = normalize(cur_horiz) * spd
                self.vel[0], self.vel[2] = cur_horiz[0], cur_horiz[2]
                if not self.on_ground:
                    self.vel[1] -= self.GRAVITY * dt
                else:
                    self.vel[1] = -1.2

                if self.slide_timer <= 0.0 or spd < 3.1:
                    self.is_sliding = False
                    if not want_crouch and self._can_uncrouch_to(self.STAND_HEIGHT, colliders):
                        self.is_crouching = False
                        self.crouch_toggle = False
                        self.collider_height = self.STAND_HEIGHT

        # ------------------------------------------------------------------
        # 4. WALL-RUN UPDATE & WALL-JUMP
        # ------------------------------------------------------------------
        elif self.is_wall_running:
            self.wall_run_timer += dt
            self.wall_scramble_used = False
            # Verify wall is still beside us and player still wants forward run
            still_on_wall = self._check_wall_contact(self.wall_normal, colliders)
            if (
                not still_on_wall
                or self.on_ground
                or self.wall_run_timer > 2.15
                or inputs.get("backward", False)
                or want_crouch
            ):
                self._stop_wall_run(same_wall_cd=0.34)
            elif inputs.get("jump_pressed", False) or self.jump_buffer_timer > 0.0:
                # WALL JUMP! Camera-steered launch upward + away from wall for crisp vertical tower chaining!
                self.jump_buffer_timer = 0.0
                wn = self.wall_normal.copy()
                wdir = self.wall_dir.copy()
                self._stop_wall_run(same_wall_cd=0.34)
                look_away = float(np.dot(fwd_flat, wn))
                if look_away > 0.25:
                    # Looking across toward an opposite wall or high platform: steer cleanly where player aims!
                    launch_dir = normalize(fwd_flat * 0.78 + wn * 0.42)
                else:
                    # Looking along the wall: blend forward wall momentum with lateral push-off
                    aim_horiz = normalize(fwd_flat * 0.65 + wdir * 0.35)
                    launch_dir = normalize(aim_horiz * 0.74 + wn * 0.68)
                launch_horiz = launch_dir * 10.4
                self.vel[0] = launch_horiz[0]
                self.vel[2] = launch_horiz[2]
                pitch_lift = max(0.0, math.sin(self.pitch)) * 0.85
                self.vel[1] = self.JUMP_SPEED * 1.13 + pitch_lift
                noise_events.append({"pos": self.pos.copy(), "radius": 5.0, "kind": "jump"})
                if audio:
                    audio.play("walljump")
            else:
                # Propel smoothly along wall tangent with upward kinetic climb arc over first 0.95s!
                self.vel[0] = self.wall_dir[0] * self.WALLRUN_SPEED - self.wall_normal[0] * 1.6
                self.vel[2] = self.wall_dir[2] * self.WALLRUN_SPEED - self.wall_normal[2] * 1.6
                if self.wall_run_timer < 0.95:
                    arc = 1.0 - (self.wall_run_timer / 0.95)
                    self.vel[1] = max(0.25, self.vel[1] * 0.88) + 1.50 * arc * dt * 16.0
                    self.vel[1] = min(self.vel[1], 2.35)
                else:
                    self.vel[1] = max(-2.0, self.vel[1] - 3.8 * dt)

                self.footstep_noise_timer -= dt
                if self.footstep_noise_timer <= 0.0:
                    self.footstep_noise_timer = 0.24
                    if audio:
                        audio.play("step")

        # ------------------------------------------------------------------
        # 5. STANDARD WALK / SPRINT / CROUCH / AIR MOVEMENT + WALL-RUN ENTRY
        # ------------------------------------------------------------------
        else:
            # Handle stance (crouch vs stand: only stay crouched if an OVERHEAD ceiling/shutter blocks!)
            if want_crouch:
                self.is_crouching = True
                self.collider_height = self.CROUCH_HEIGHT
            elif self.is_crouching:
                if self._can_uncrouch_to(self.STAND_HEIGHT, colliders):
                    self.is_crouching = False
                    self.collider_height = self.STAND_HEIGHT
                else:
                    self.is_crouching = True
                    self.collider_height = self.CROUCH_HEIGHT
            else:
                self.is_crouching = False
                self.collider_height = self.STAND_HEIGHT

            self.is_sprinting = (
                sprint_intent
                and not self.is_crouching
                and inputs.get("forward", False)
            )

            target_spd = (
                self.CROUCH_SPEED
                if self.is_crouching
                else (self.SPRINT_SPEED if self.is_sprinting else self.WALK_SPEED)
            )
            wish_vel = move_in * target_spd

            if self.on_ground:
                self.wall_scramble_used = False
                accel = 42.0 if has_move_input else 34.0
                self.vel[0] += np.clip(wish_vel[0] - self.vel[0], -accel * dt, accel * dt)
                self.vel[2] += np.clip(wish_vel[2] - self.vel[2], -accel * dt, accel * dt)
                # Keep gentle downward contact pressure so floor collision stays solid every frame
                self.vel[1] = -1.2
            else:
                # Responsive air control without killing slide-jump / wall-jump excess momentum!
                if has_move_input:
                    cur_h = np.array([self.vel[0], 0.0, self.vel[2]], dtype=np.float32)
                    cur_spd = float(np.linalg.norm(cur_h))
                    cap_spd = max(target_spd, cur_spd)
                    steered = cur_h + move_in * (22.5 * dt)
                    if float(np.linalg.norm(steered)) > cap_spd:
                        steered = normalize(steered) * cap_spd
                    self.vel[0], self.vel[2] = steered[0], steered[2]
                self.vel[1] -= self.GRAVITY * dt

                # Vertical Wall-Scramble Kick-Up: pressing forward + jump against a tall climbable face gives one upward boost!
                if (
                    not self.wall_scramble_used
                    and inputs.get("forward", False)
                    and (inputs.get("jump_held", False) or self.jump_buffer_timer > 0.0)
                    and -1.4 < self.vel[1] < 6.2
                ):
                    if self._can_wall_scramble(fwd_flat, colliders):
                        self.wall_scramble_used = True
                        self.vel[1] = max(float(self.vel[1]) + 2.45, 5.85)
                        if audio:
                            audio.play("step")

            # Standard Jump (with Coyote Time + Jump Buffer!)
            if self.jump_buffer_timer > 0.0 and (self.on_ground or self.coyote_timer > 0.0):
                if not self.is_crouching or self._can_uncrouch_to(self.CROUCH_HEIGHT + 0.16, colliders):
                    self.vel[1] = self.JUMP_SPEED
                    self.on_ground = False
                    self.coyote_timer = 0.0
                    self.jump_buffer_timer = 0.0
                    if self.is_sprinting and has_move_input:
                        # Small forward sprint-jump boost
                        self.vel[0] = move_in[0] * (self.SPRINT_SPEED * 1.05)
                        self.vel[2] = move_in[2] * (self.SPRINT_SPEED * 1.05)
                    self._inherit_platform_jump_velocity(level)
                    if audio:
                        audio.play("jump")

            # Check Wall-Run Entry when airborne!
            if not self.on_ground and not self.is_crouching and self.vel[1] > -11.5:
                engage_intent = inputs.get("forward", False) and (
                    sprint_intent
                    or inputs.get("jump_held", False)
                    or self.horizontal_speed() >= 5.2
                )
                if engage_intent and not self._near_floor(colliders, 0.30):
                    wr_hit = self._detect_wall_run_surface(fwd_flat, right_flat, colliders)
                    if wr_hit is not None:
                        w_norm, w_dir, w_side = wr_hit
                        self.is_wall_running = True
                        self.wall_run_timer = 0.0
                        self.wall_normal = w_norm
                        self.wall_dir = w_dir
                        self.wall_side = w_side
                        self.vel[1] = max(self.vel[1] * 0.45, 1.25)
                        self.jump_buffer_timer = 0.0  # Don't instantly wall-jump on the exact attach frame
                        if audio:
                            audio.play("wallrun")

        # ------------------------------------------------------------------
        # 6. MOVE & RESOLVE 3D COLLISIONS (Step-up, Floors, Walls, Hazards)
        # ------------------------------------------------------------------
        was_on_ground = self.on_ground
        pre_vy = float(self.vel[1])
        self._move_and_collide(dt, colliders)

        if was_on_ground and not self.on_ground and self.vel[1] <= 0.0:
            self.coyote_timer = 0.13

        # Landing feedback & acoustic noise
        if not was_on_ground and self.on_ground:
            if self.is_wall_running:
                self._stop_wall_run(0.0)
            impact = abs(pre_vy)
            if impact > 3.5:
                self.landing_dip = min(0.18, impact * 0.015)
                if not self.is_crouching and impact > 7.5:
                    rad = min(10.5, 4.0 + (impact - 7.5) * 0.9)
                    noise_events.append({"pos": self.pos.copy(), "radius": rad, "kind": "land"})
                if audio:
                    audio.play("land")

        # Sprint footstep acoustic noise & head-bob
        if self.on_ground and not self.is_sliding:
            spd = self.horizontal_speed()
            if spd > 0.8:
                freq = 10.5 if self.is_sprinting else (5.2 if self.is_crouching else 7.6)
                self.bob_phase += dt * freq
                self.footstep_noise_timer -= dt
                if self.footstep_noise_timer <= 0.0:
                    self.footstep_noise_timer = 0.30 if self.is_sprinting else 0.44
                    if self.is_sprinting:
                        noise_events.append({"pos": self.pos.copy(), "radius": 8.2, "kind": "sprint"})
                        if audio:
                            audio.play("step")

        self._update_camera_feel(dt, colliders)
        self._compute_visibility(level)
        return noise_events

    def _stop_wall_run(self, same_wall_cd: float):
        if self.is_wall_running:
            self.last_wall_normal = self.wall_normal.copy()
            self.same_wall_cooldown = same_wall_cd
        self.is_wall_running = False
        self.wall_side = 0

    def _start_mantle(self, target_pos: np.ndarray, end_crouch: bool, delta_h: float, audio=None, platform_id: str | None = None):
        self.is_mantling = True
        self.is_sliding = False
        self.is_wall_running = False
        self.same_wall_cooldown = 0.0
        self.wall_scramble_used = False
        self.standing_platform_id = None
        self.mantle_platform_id = platform_id
        self.mantle_timer = 0.0
        # Half-ledge vaults (delta_h <= 1.25m) are fast & punchy (0.25s); high ledges take 0.37s
        self.mantle_duration = 0.25 if delta_h <= 1.25 else 0.37
        self.mantle_start = self.pos.copy()
        self.mantle_target = target_pos.copy()
        self.mantle_end_crouched = end_crouch
        self.mantle_keep_speed = max(
            self.horizontal_speed(),
            self.SPRINT_SPEED if (self.is_sprinting or self.sprint_latched) else self.WALK_SPEED,
        )
        if audio:
            audio.play("mantle")

    def _can_stand_at(self, feet_pos: np.ndarray, height: float, colliders: list[AABB], radius_override: float | None = None) -> bool:
        """Check whether a destination spot (e.g. atop a ledge or step) is free of solid obstacles."""
        r = (self.RADIUS - 0.004) if radius_override is None else radius_override
        b_min = np.array([feet_pos[0] - r, feet_pos[1] + 0.04, feet_pos[2] - r], dtype=np.float32)
        b_max = np.array([feet_pos[0] + r, feet_pos[1] + height, feet_pos[2] + r], dtype=np.float32)
        for box in colliders:
            if box.solid and not box.hazard and box.intersects_aabb(b_min, b_max):
                return False
        return True

    def _can_wall_scramble(self, fwd_flat: np.ndarray, colliders: list[AABB]) -> bool:
        """Return True if pressing into a tall climbable platform face (2.35m..3.45m above feet) for a boot kick-up."""
        probe = self.pos + fwd_flat * (self.RADIUS + 0.38)
        for box in colliders:
            if not box.solid or not box.climbable or box.hazard:
                continue
            if (
                box.min_pt[0] - 0.10 <= probe[0] <= box.max_pt[0] + 0.10
                and box.min_pt[2] - 0.10 <= probe[2] <= box.max_pt[2] + 0.10
            ):
                delta_h = float(box.max_pt[1]) - float(self.pos[1])
                if 2.30 <= delta_h <= 3.45 and float(box.min_pt[1]) <= float(self.pos[1]) + 1.4:
                    return True
        return False

    def _can_uncrouch_to(self, target_height: float, colliders: list[AABB]) -> bool:
        """
        Check ONLY overhead ceilings/shutters above crouched height so standing next to
        a floor-to-ceiling vertical wall NEVER forces or traps the player in crouch,
        while low blast shutters and vents safely keep the player crouched!
        """
        r = self.RADIUS + 0.004
        low_cut = float(self.pos[1]) + self.CROUCH_HEIGHT - 0.08
        b_min = np.array([self.pos[0] - r, low_cut, self.pos[2] - r], dtype=np.float32)
        b_max = np.array([self.pos[0] + r, float(self.pos[1]) + target_height + 0.01, self.pos[2] + r], dtype=np.float32)
        for box in colliders:
            if not box.solid or box.hazard:
                continue
            # Ignore full-height vertical walls whose base is down near our feet/shins!
            if float(box.min_pt[1]) < float(self.pos[1]) + 0.55:
                continue
            if box.intersects_aabb(b_min, b_max):
                return False
        return True

    def _near_floor(self, colliders: list[AABB], dist: float) -> bool:
        r = self.RADIUS * 0.8
        b_min = np.array([self.pos[0] - r, self.pos[1] - dist, self.pos[2] - r], dtype=np.float32)
        b_max = np.array([self.pos[0] + r, self.pos[1] + 0.02, self.pos[2] + r], dtype=np.float32)
        for box in colliders:
            if box.solid and not box.hazard and box.intersects_aabb(b_min, b_max):
                return True
        return False

    def _find_climbable_ledge(self, colliders: list[AABB], fwd_flat: np.ndarray):
        """
        Detect climbable half-ledges and high ledges ahead (including angled corner approaches
        and generous airborne grab reach for vertical tower platforming).
        Returns (target_feet_pos, end_crouched, delta_height, platform_id) or None.
        """
        best = None
        best_dist = 999.0

        min_dh = 0.40 if self.on_ground else 0.22
        max_dh = 2.30 if self.on_ground else 2.58

        # Center ray + subtle +-18 deg shoulder whiskers so diagonal wall-jumps catch platform corners cleanly
        c18, s18 = math.cos(math.radians(18.0)), math.sin(math.radians(18.0))
        fx, fz = float(fwd_flat[0]), float(fwd_flat[2])
        whisker_l = np.array([fx * c18 + fz * s18, 0.0, -fx * s18 + fz * c18], dtype=np.float32)
        whisker_r = np.array([fx * c18 - fz * s18, 0.0, fx * s18 + fz * c18], dtype=np.float32)
        probe_dirs = (fwd_flat, whisker_l, whisker_r)

        for dist in (0.46, 0.74, 1.06):
            for p_dir in probe_dirs:
                probe_xz = self.pos + p_dir * dist
                for box in colliders:
                    if not box.solid or not box.climbable or box.hazard:
                        continue
                    if (
                        box.min_pt[0] - 0.10 <= probe_xz[0] <= box.max_pt[0] + 0.10
                        and box.min_pt[2] - 0.10 <= probe_xz[2] <= box.max_pt[2] + 0.10
                    ):
                        ledge_y = float(box.max_pt[1])
                        delta_h = ledge_y - float(self.pos[1])
                        if min_dh <= delta_h <= max_dh:
                            # Clamp target XZ slightly inward onto the top surface of the box
                            margin = min(self.RADIUS + 0.05, min(float(box.size[0]), float(box.size[2])) * 0.42)
                            tx = float(np.clip(probe_xz[0], box.min_pt[0] + margin, box.max_pt[0] - margin))
                            tz = float(np.clip(probe_xz[2], box.min_pt[2] + margin, box.max_pt[2] - margin))
                            cand_pos = np.array([tx, ledge_y + 0.01, tz], dtype=np.float32)

                            # Check clearance on top of ledge (standing first, or crouched for vent openings!)
                            stand_ok = self._can_stand_at(cand_pos, self.STAND_HEIGHT, colliders)
                            crouch_ok = stand_ok or self._can_stand_at(cand_pos, self.CROUCH_HEIGHT, colliders)
                            if not crouch_ok:
                                continue

                            # Ensure vertical rise & horizontal pull onto ledge aren't blocked by solid ceilings/doors
                            head_check = np.array([self.pos[0], ledge_y + 0.02, self.pos[2]], dtype=np.float32)
                            if not self._can_stand_at(head_check, 0.88, colliders, radius_override=self.RADIUS - 0.032):
                                continue
                            p_over = np.array([self.pos[0], ledge_y + 0.35, self.pos[2]], dtype=np.float32)
                            p_dest = np.array([tx, ledge_y + 0.35, tz], dtype=np.float32)
                            seg = p_dest - p_over
                            seg_len = float(np.linalg.norm(seg))
                            if seg_len > 1e-4:
                                seg_dir = seg / seg_len
                                blocked_path = False
                                for sbox in colliders:
                                    if sbox.solid and not sbox.hazard:
                                        if ray_intersects_aabb(p_over, seg_dir, sbox.min_pt, sbox.max_pt, seg_len) >= 0.0:
                                            blocked_path = True
                                            break
                                if blocked_path:
                                    continue

                            d_horiz = math.hypot(tx - float(self.pos[0]), tz - float(self.pos[2]))
                            if d_horiz < best_dist:
                                best_dist = d_horiz
                                plat_id = box.tag[6:] if box.tag.startswith("mplat:") else None
                                best = (cand_pos, not stand_ok, delta_h, plat_id)
            if best is not None:
                return best
        return None

    def _detect_wall_run_surface(self, fwd_flat: np.ndarray, right_flat: np.ndarray, colliders: list[AABB]):
        """Check left (-1) and right (+1) sides for a vertical wall-runnable surface."""
        probe_reach = self.RADIUS + 0.48
        for side in (-1, 1):
            side_vec = right_flat * float(side)
            p_end = self.pos + side_vec * probe_reach
            b_min = np.array([
                min(self.pos[0], p_end[0]) - 0.14,
                self.pos[1] + 0.30,
                min(self.pos[2], p_end[2]) - 0.14,
            ], dtype=np.float32)
            b_max = np.array([
                max(self.pos[0], p_end[0]) + 0.14,
                self.pos[1] + 1.48,
                max(self.pos[2], p_end[2]) + 0.14,
            ], dtype=np.float32)

            for box in colliders:
                if not box.solid or not box.wallrun or box.hazard:
                    continue
                if float(box.size[1]) < 1.55:
                    continue
                if not box.intersects_aabb(b_min, b_max):
                    continue

                # Determine outward face normal of the AABB closest to player
                dx_min = abs(float(self.pos[0] - box.min_pt[0]))
                dx_max = abs(float(self.pos[0] - box.max_pt[0]))
                dz_min = abs(float(self.pos[2] - box.min_pt[2]))
                dz_max = abs(float(self.pos[2] - box.max_pt[2]))
                m = min(dx_min, dx_max, dz_min, dz_max)
                if m == dx_min:
                    w_norm = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
                elif m == dx_max:
                    w_norm = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                elif m == dz_min:
                    w_norm = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                else:
                    w_norm = np.array([0.0, 0.0, 1.0], dtype=np.float32)

                # Ensure normal faces toward player from that side
                if float(np.dot(w_norm, -side_vec)) < 0.42:
                    continue

                # Cooldown check: only block immediate re-attach to the EXACT SAME wall orientation
                if self.same_wall_cooldown > 0.0 and float(np.dot(w_norm, self.last_wall_normal)) > 0.85:
                    continue

                # Project forward direction onto wall tangent (forgiving up to ~77 deg approach angle)
                tangent = fwd_flat - w_norm * float(np.dot(fwd_flat, w_norm))
                if float(np.linalg.norm(tangent)) < 0.22:
                    continue
                w_dir = normalize(tangent)
                if float(np.dot(fwd_flat, w_dir)) < 0.22:
                    continue
                return w_norm, w_dir, side
        return None

    def _check_wall_contact(self, wall_normal: np.ndarray, colliders: list[AABB]) -> bool:
        into_wall = -wall_normal * (self.RADIUS + 0.46)
        p = self.pos + into_wall
        b_min = np.array([p[0] - 0.16, self.pos[1] + 0.35, p[2] - 0.16], dtype=np.float32)
        b_max = np.array([p[0] + 0.16, self.pos[1] + 1.35, p[2] + 0.16], dtype=np.float32)
        for box in colliders:
            if box.solid and box.wallrun and not box.hazard and float(box.size[1]) >= 1.55:
                if box.intersects_aabb(b_min, b_max):
                    return True
        return False

    def _move_and_collide(self, dt: float, colliders: list[AABB]):
        """
        Sub-stepped, skin-buffered 3D AABB collision solver.
        Prevents wall tunneling on fast slides/jumps and guarantees wall touches
        NEVER push the player downward through floors.
        """
        r = self.RADIUS
        h = self.collider_height

        # Sub-step movement so player never moves more than 0.10m in a single collision step
        speed_3d = math.sqrt(float(self.vel[0] ** 2 + self.vel[1] ** 2 + self.vel[2] ** 2))
        n_steps = max(1, min(10, int(math.ceil((speed_3d * dt) / 0.10))))
        sub_dt = dt / float(n_steps)

        grounded_any = False
        grounded_platform_id: str | None = None
        was_grounded = self.on_ground

        for _ in range(n_steps):
            landed, landed_plat = self._substep_collide(sub_dt, r, h, was_grounded or grounded_any, colliders)
            if landed:
                grounded_any = True
                grounded_platform_id = landed_plat

        self.on_ground = grounded_any
        self.standing_platform_id = grounded_platform_id if grounded_any else None

        if self.pos[1] < -25.0:
            self.hit_hazard = True

    def _substep_collide(self, sub_dt: float, r: float, h: float, can_step_up: bool, colliders: list[AABB]) -> tuple[bool, str | None]:
        skin = 0.002

        # 1. Move & resolve X
        self.pos[0] += self.vel[0] * sub_dt
        self._resolve_horizontal(0, r, h, skin, can_step_up, colliders)

        # 2. Move & resolve Z
        self.pos[2] += self.vel[2] * sub_dt
        self._resolve_horizontal(2, r, h, skin, can_step_up, colliders)

        # 3. Move & resolve Y (strictly floor-top when falling, ceiling-bottom when rising!)
        prev_y = float(self.pos[1])
        self.pos[1] += self.vel[1] * sub_dt
        landed = False
        landed_platform_id: str | None = None

        # Slightly narrower XZ footprint during Y pass so flush vertical walls NEVER trigger Y resolution
        r_y = r - 0.006
        b_min = np.array([self.pos[0] - r_y, self.pos[1], self.pos[2] - r_y], dtype=np.float32)
        b_max = np.array([self.pos[0] + r_y, self.pos[1] + h, self.pos[2] + r_y], dtype=np.float32)

        for box in colliders:
            if not box.intersects_aabb(b_min, b_max):
                continue
            if box.hazard:
                self.hit_hazard = True
                continue
            if not box.solid:
                continue

            if self.vel[1] <= 0.0:
                # Only land on surfaces whose top was at or near/below our previous feet!
                if prev_y >= float(box.max_pt[1]) - 0.28:
                    self.pos[1] = float(box.max_pt[1])
                    self.vel[1] = 0.0
                    landed = True
                    landed_platform_id = box.tag[6:] if box.tag.startswith("mplat:") else None
                    b_min[1] = self.pos[1]
                    b_max[1] = self.pos[1] + h
            else:
                # Only hit ceilings whose underside was at or near/above our previous head!
                if (prev_y + h) <= float(box.min_pt[1]) + 0.28:
                    self.pos[1] = float(box.min_pt[1]) - h - skin
                    self.vel[1] = 0.0
                    b_min[1] = self.pos[1]
                    b_max[1] = self.pos[1] + h

        # 4. Horizontal corner/pinch safety depenetration (never pushes downward!)
        self._depenetrate_xz(r, h, colliders)
        return landed, landed_platform_id

    def _resolve_horizontal(self, axis: int, r: float, h: float, skin: float, can_step_up: bool, colliders: list[AABB]):
        b_min = np.array([self.pos[0] - r, self.pos[1] + 0.04, self.pos[2] - r], dtype=np.float32)
        b_max = np.array([self.pos[0] + r, self.pos[1] + h - 0.03, self.pos[2] + r], dtype=np.float32)

        for box in colliders:
            if not box.intersects_aabb(b_min, b_max):
                continue
            if box.hazard:
                self.hit_hazard = True
                continue
            if not box.solid:
                continue

            # Attempt automatic stair/curb step-up when grounded and obstacle top <= STEP_HEIGHT
            step_delta = float(box.max_pt[1] - self.pos[1])
            if can_step_up and 0.0 < step_delta <= self.STEP_HEIGHT:
                stepped_pos = self.pos.copy()
                stepped_pos[1] = float(box.max_pt[1]) + skin
                if self._can_stand_at(stepped_pos, h, colliders):
                    self.pos[1] = float(box.max_pt[1])
                    b_min[1] = self.pos[1] + 0.04
                    b_max[1] = self.pos[1] + h - 0.03
                    continue

            # Resolve via minimum penetration depth + 2mm skin margin,
            # and only resolve along `axis` if `axis` is indeed the shallowest horizontal penetration!
            other = 2 - axis
            pen_neg = float(b_max[axis] - box.min_pt[axis])
            pen_pos = float(box.max_pt[axis] - b_min[axis])
            other_pen = min(float(b_max[other] - box.min_pt[other]), float(box.max_pt[other] - b_min[other]))
            if min(pen_neg, pen_pos) > other_pen + 0.001:
                continue

            if pen_neg <= pen_pos:
                self.pos[axis] = float(box.min_pt[axis]) - r - skin
                if self.vel[axis] > 0.0:
                    if not self.is_wall_running or abs(float(self.wall_normal[axis])) < 0.5:
                        self.vel[axis] = 0.0
            else:
                self.pos[axis] = float(box.max_pt[axis]) + r + skin
                if self.vel[axis] < 0.0:
                    if not self.is_wall_running or abs(float(self.wall_normal[axis])) < 0.5:
                        self.vel[axis] = 0.0

            b_min[axis] = self.pos[axis] - r
            b_max[axis] = self.pos[axis] + r

    def _depenetrate_xz(self, r: float, h: float, colliders: list[AABB]):
        """Ensure player's horizontal cylinder/AABB never remains inside any solid wall or corner."""
        skin = 0.002
        for _ in range(2):
            b_min = np.array([self.pos[0] - r, self.pos[1] + 0.05, self.pos[2] - r], dtype=np.float32)
            b_max = np.array([self.pos[0] + r, self.pos[1] + h - 0.03, self.pos[2] + r], dtype=np.float32)
            moved = False
            for box in colliders:
                if not box.solid or box.hazard or not box.intersects_aabb(b_min, b_max):
                    continue
                px_neg = float(b_max[0] - box.min_pt[0])
                px_pos = float(box.max_pt[0] - b_min[0])
                pz_neg = float(b_max[2] - box.min_pt[2])
                pz_pos = float(box.max_pt[2] - b_min[2])
                m = min(px_neg, px_pos, pz_neg, pz_pos)
                if m == px_neg:
                    self.pos[0] = float(box.min_pt[0]) - r - skin
                elif m == px_pos:
                    self.pos[0] = float(box.max_pt[0]) + r + skin
                elif m == pz_neg:
                    self.pos[2] = float(box.min_pt[2]) - r - skin
                else:
                    self.pos[2] = float(box.max_pt[2]) + r + skin
                b_min[0], b_max[0] = self.pos[0] - r, self.pos[0] + r
                b_min[2], b_max[2] = self.pos[2] - r, self.pos[2] + r
                moved = True
            if not moved:
                break

    def _update_camera_feel(self, dt: float, colliders: list[AABB]):
        target_eye = (
            self.SLIDE_EYE
            if self.is_sliding
            else (self.CROUCH_EYE if self.is_crouching else self.STAND_EYE)
        )
        self.eye_height += (target_eye - self.eye_height) * min(1.0, dt * 14.0)
        self.landing_dip = max(0.0, self.landing_dip - dt * 0.75)

        if self.is_wall_running:
            # Roll camera away from wall: left wall (-1) -> tilt right (-roll_rad or +roll_rad)
            # Check view_matrix_fps: new_right = right*cos + up*sin. Positive roll tilts screen counter-clockwise.
            target_roll = math.radians(13.5 * float(self.wall_side))
        elif self.is_sliding:
            target_roll = math.radians(-4.0)
        else:
            target_roll = 0.0
        self.camera_roll += (target_roll - self.camera_roll) * min(1.0, dt * 11.0)

        if self.is_sliding:
            target_fov = 89.0
        elif self.is_wall_running:
            target_fov = 87.0
        elif self.is_sprinting and self.horizontal_speed() > 6.0:
            target_fov = 85.0
        else:
            target_fov = 75.0
        self.current_fov += (target_fov - self.current_fov) * min(1.0, dt * 9.0)

    def _compute_visibility(self, level):
        """Calculate player stealth visibility [0.15 .. 1.0] from facility lights, stance, & speed."""
        eye_sample = self.pos + np.array([0.0, 0.9, 0.0], dtype=np.float32)
        illum = 0.22
        for lt in level.point_lights:
            d = float(np.linalg.norm(lt["pos"] - eye_sample))
            rad = lt["radius"]
            if d < rad:
                atten = (1.0 - d / rad) ** 1.6
                lum = float(max(lt["color"]))
                illum += atten * lum * 0.55
        illum = min(1.0, illum)

        stance_mult = 0.52 if (self.is_crouching or self.is_sliding) else 1.0
        move_mult = 1.22 if self.is_sprinting else (0.85 if self.horizontal_speed() < 0.5 else 1.0)
        self.visibility = float(np.clip(illum * stance_mult * move_mult, 0.16, 1.0))
