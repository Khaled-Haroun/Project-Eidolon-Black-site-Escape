"""
Lifelike Tactical Guard AI & Squad Stealth System
Features:
  - Smooth inertia-based movement, persistent obstacle corner-rounding, & AABB wall-sliding (zero stutter)
  - Fast sector-culled raycasting & collision checks
  - Human saccadic lookout gaze (look -> hold -> pan, including glancing at high catwalks)
  - Startle reaction when hearing noises, cautious rifle-ready investigation, & tactical combat strafing
  - Squad radio coordination (Active Searcher + Chokepoint Lookout split)
  - Discoverable Silent Takedown prompts from rear/flank approach
"""

import math
import random
import numpy as np
from math3d import AABB, forward_from_angles, line_of_sight_clear, normalize, ray_intersects_aabb, right_from_yaw


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= math.tau
    while a < -math.pi:
        a += math.tau
    return a


def _lerp_angle(cur: float, target: float, max_step: float) -> float:
    diff = _wrap_angle(target - cur)
    if abs(diff) <= max_step:
        return target
    return cur + math.copysign(max_step, diff)


class Guard:
    RADIUS = 0.36
    HEIGHT = 1.80
    _next_incident_id = 0
    _incident_called_sectors: dict[int, set[int]] = {}

    @classmethod
    def _new_incident(cls, initial_sector: int | None = None) -> int:
        cls._next_incident_id += 1
        iid = cls._next_incident_id
        cls._incident_called_sectors[iid] = {initial_sector} if initial_sector is not None else set()
        return iid

    def __init__(
        self,
        guard_id: int,
        waypoints: list[dict],
        chokepoint: dict | None = None,
        sector_id: int = 1,
    ):
        self.id = guard_id
        self.sector_id = sector_id
        self.waypoints = []
        for wp in waypoints:
            self.waypoints.append({
                "pos": np.array(wp["pos"], dtype=np.float32),
                "yaw": math.radians(wp.get("yaw", 0.0)),
                "lookout": float(wp.get("lookout", 2.4)),
            })
        self.spawn_pos = self.waypoints[0]["pos"].copy()
        self.spawn_yaw = self.waypoints[0]["yaw"]

        if chokepoint is not None:
            self.chokepoint_pos = np.array(chokepoint["pos"], dtype=np.float32)
            self.chokepoint_yaw = math.radians(chokepoint.get("yaw", 0.0))
        else:
            self.chokepoint_pos = self.spawn_pos.copy()
            self.chokepoint_yaw = self.spawn_yaw

        self.reset()

    def reset(self):
        self.pos = self.spawn_pos.copy()
        self.vel = np.zeros(3, dtype=np.float32)
        self.body_yaw = self.spawn_yaw
        self.look_yaw = self.spawn_yaw
        self.look_pitch = -0.05
        self.wp_index = 0

        self.state = "PATROL"
        self.suspicion = 0.0
        self.state_timer = 0.0
        self.startle_timer = 0.0
        self.lookout_timer = self.waypoints[0]["lookout"]
        self.scan_phase = float(self.id) * 1.7

        # Human saccadic gaze targets during Lookout / Search
        self.gaze_hold_timer = 0.6
        self.gaze_offset_yaw = 0.0
        self.gaze_offset_pitch = -0.05
        self._gaze_step = 0

        # Smooth obstacle avoidance memory (prevents left/right jitter!)
        self.avoid_sign = 1.0 if (self.id % 2 == 0) else -1.0
        self.avoid_lock_timer = 0.0
        self.strafe_sign = 1.0
        self.strafe_timer = 1.6

        self.last_known_pos = self.spawn_pos.copy()
        self.last_known_vel = np.zeros(3, dtype=np.float32)
        self.search_points: list[np.ndarray] = []
        self.search_idx = 0
        self.search_pause = 0.0
        self.holding_lookout_post = False

        self.los_lost_timer = 0.0
        self.fire_cooldown = 0.65
        self.walk_phase = 0.0
        self.current_speed = 0.0
        self.anim_blend = 0.0       # Smoothed [0..1] walk cycle amplitude
        self.rifle_raise = 0.0      # Smoothed [0..1] low-ready -> shoulder-aim
        self.crouch_lean = 0.0      # Smoothed [0..1] upright -> tactical combat crouch
        self.counted_alert = False
        self.incident_id = 0
        self.handled_incidents: set[int] = set()

    @property
    def vision_range(self) -> float:
        if self.state in ("ALERT", "SEARCHING"):
            return 21.5
        if self.state == "SUSPICIOUS":
            return 19.0
        return 17.0

    def get_flashlight_params(self):
        # Anchor flashlight beam right at the tactical rifle emitter!
        head_fwd = forward_from_angles(self.look_yaw, self.look_pitch)
        right = right_from_yaw(self.body_yaw)
        emitter = (
            self.pos
            + right * 0.18
            + head_fwd * 0.58
            + np.array([0.0, 1.22 - self.crouch_lean * 0.14, 0.0], dtype=np.float32)
        )
        if self.state == "ALERT":
            col = (1.0, 0.22, 0.22)
        elif self.state == "SEARCHING":
            col = (1.0, 0.56, 0.16)
        elif self.state == "SUSPICIOUS":
            col = (1.0, 0.85, 0.28)
        else:
            col = (0.68, 0.90, 1.0)
        return emitter, head_fwd, col

    def can_be_taken_down(self, player) -> bool:
        """Generous 2.65m rear/flank silent takedown check."""
        if self.state in ("STUNNED", "ALERT"):
            return False
        diff = player.pos - self.pos
        if abs(float(diff[1])) > 1.45:
            return False
        dist = math.hypot(float(diff[0]), float(diff[2]))
        if dist > 2.65:
            return False
        g_fwd = forward_from_angles(self.look_yaw, 0.0)
        to_player = normalize(np.array([diff[0], 0.0, diff[2]], dtype=np.float32))
        return float(np.dot(g_fwd, to_player)) <= 0.32

    def can_show_takedown_hint(self, player) -> bool:
        """Show subtle world-space 'SNEAK BEHIND -> [F] TAKEDOWN' cue within 9m when unalerted."""
        if self.state in ("STUNNED", "ALERT"):
            return False
        diff = player.pos - self.pos
        if abs(float(diff[1])) > 2.6:
            return False
        dist = math.hypot(float(diff[0]), float(diff[2]))
        if dist <= 2.65 or dist > 9.2:
            return False
        g_fwd = forward_from_angles(self.look_yaw, 0.0)
        to_player = normalize(np.array([diff[0], 0.0, diff[2]], dtype=np.float32))
        return float(np.dot(g_fwd, to_player)) <= 0.38

    def stun(self, audio=None):
        self.state = "STUNNED"
        self.suspicion = 0.0
        self.vel[:] = 0.0
        self.current_speed = 0.0
        self.anim_blend = 0.0
        if audio:
            audio.play("takedown")

    def _filter_local_colliders(self, colliders: list[AABB]) -> list[AABB]:
        """Pre-cull colliders to a 26m Z-window around this guard for fast, lag-free AI."""
        gz = float(self.pos[2])
        z_lo, z_hi = gz - 26.0, gz + 26.0
        return [b for b in colliders if float(b.max_pt[2]) >= z_lo and float(b.min_pt[2]) <= z_hi]

    def hear_sound(self, sound_pos: np.ndarray, radius: float, colliders: list[AABB], audio=None, level=None):
        if self.state in ("STUNNED", "ALERT"):
            return
        if abs(float(sound_pos[1] - self.pos[1])) > 4.8:
            return
        dist = float(np.linalg.norm(sound_pos - self.pos))
        if dist > radius:
            return

        local_cols = self._filter_local_colliders(colliders)
        clear = line_of_sight_clear(
            self.pos + np.array([0.0, 1.4, 0.0], dtype=np.float32),
            sound_pos + np.array([0.0, 0.5, 0.0], dtype=np.float32),
            local_cols,
        )
        eff_radius = radius if clear else radius * 0.72
        if dist > eff_radius:
            return

        self.last_known_pos = sound_pos.copy()
        self.last_known_vel[:] = 0.0
        boost = 0.48 if clear else 0.34
        self.suspicion = max(self.suspicion, min(0.88, boost + 0.25 * (1.0 - dist / max(eff_radius, 0.1))))

        if self.state in ("PATROL", "LOOKOUT"):
            self.state = "SUSPICIOUS"
            self.state_timer = 8.0
            self.startle_timer = 0.38  # Natural human startle pause before creeping in!
            if level is not None:
                level.radio_callout = "HELIX SENTINEL: 'Wait—heard noise nearby. Moving to check.'"
            if audio:
                audio.play("suspicious")
        elif self.state == "SEARCHING":
            self._build_search_pattern(sound_pos, np.zeros(3, dtype=np.float32), local_cols)

    def receive_squad_radio(
        self,
        lkp: np.ndarray,
        lkv: np.ndarray,
        role: str,
        colliders: list[AABB],
        incident_id: int = 0,
        duration: float = 14.5,
    ):
        if self.state in ("STUNNED", "ALERT"):
            return
        if incident_id > 0:
            if incident_id in self.handled_incidents:
                return
            self.incident_id = incident_id
            self.handled_incidents.add(incident_id)
        local_cols = self._filter_local_colliders(colliders)
        self.last_known_pos = lkp.copy()
        self.last_known_vel = lkv.copy()
        self.suspicion = max(self.suspicion, 0.78)
        self.state = "SEARCHING"
        self.state_timer = duration
        if role == "LOOKOUT":
            self.holding_lookout_post = True
            self.search_points = [self.chokepoint_pos.copy()]
            self.search_idx = 0
            self.search_pause = 0.0
        else:
            self.holding_lookout_post = False
            self._build_search_pattern(lkp, lkv, local_cols)

    def _same_unlocked_space(self, other_pos: np.ndarray, level) -> bool:
        """Return True if no closed/locked bulkhead door separates self.pos and other_pos along Z."""
        if level is None:
            return True
        z_lo = min(float(self.pos[2]), float(other_pos[2]))
        z_hi = max(float(self.pos[2]), float(other_pos[2]))
        for door in level.doors:
            dz = float((door.closed_min[2] + door.closed_max[2]) * 0.5)
            if z_lo < dz < z_hi and door.open_progress < 0.85:
                return False
        return True

    @staticmethod
    def _is_in_sector_threshold(z: float, target_sector: int) -> bool:
        """Return True when z has entered (or reached the open doorway threshold of) target_sector."""
        if target_sector == 1:
            return z >= -31.5
        if target_sector == 3:
            return -119.5 <= z <= -76.5
        if target_sector == 4:
            return -153.5 <= z <= -116.5
        return False

    @staticmethod
    def _clamp_anchor_to_sector(lkp: np.ndarray, target_sector: int, flank_x: float) -> np.ndarray:
        """Place a rallied guard's search anchor inside their own room near the breach point."""
        out = lkp.copy()
        out[0] = float(np.clip(float(out[0]) + flank_x, -10.5, 10.5))
        if target_sector == 3:
            out[2] = float(np.clip(float(out[2]), -114.5, -82.0))
        elif target_sector == 4:
            out[2] = float(np.clip(float(out[2]), -148.0, -121.0))
        elif target_sector == 1:
            out[2] = float(np.clip(float(out[2]), -27.0, -9.0))
        return out

    def _try_call_cross_stage_patrol_once(self, all_guards: list, colliders: list[AABB], level, audio=None):
        """
        One-shot cross-stage squad call: when an ALERT or SEARCHING guard is lured into
        another unlocked stage (or direct line-of-sight across the open doorway), call that
        stage's patrol squad AT MOST ONCE for this incident—never repeatedly!
        """
        if self.state not in ("ALERT", "SEARCHING") or self.incident_id <= 0:
            return

        iid = self.incident_id
        called_sectors = Guard._incident_called_sectors.setdefault(iid, {self.sector_id})
        my_z = float(self.pos[2])
        my_eye = self.pos + np.array([0.0, 1.52, 0.0], dtype=np.float32)

        # Check uncalled sectors for calm patrol guards reachable across unlocked bulkheads
        candidate_sectors: set[int] = set()
        for ally in all_guards:
            if ally.id == self.id or ally.sector_id == self.sector_id:
                continue
            if ally.sector_id in called_sectors or iid in ally.handled_incidents:
                continue
            if ally.state not in ("PATROL", "LOOKOUT", "SUSPICIOUS"):
                continue
            if abs(float(ally.pos[1] - self.pos[1])) > 4.5:
                continue
            if not self._same_unlocked_space(ally.pos, level):
                continue

            entered_stage = self._is_in_sector_threshold(my_z, ally.sector_id)
            dist = float(np.linalg.norm(ally.pos - self.pos))
            ally_eye = ally.pos + np.array([0.0, 1.52, 0.0], dtype=np.float32)
            sees_ally = (dist <= 20.0) and line_of_sight_clear(my_eye, ally_eye, colliders)

            if entered_stage or sees_ally:
                candidate_sectors.add(ally.sector_id)

        for target_sector in candidate_sectors:
            # Lock this sector immediately so this incident NEVER calls it a second time!
            called_sectors.add(target_sector)

            room_patrol = [
                g for g in all_guards
                if g.id != self.id
                and g.sector_id == target_sector
                and g.state in ("PATROL", "LOOKOUT", "SUSPICIOUS")
                and iid not in g.handled_incidents
                and self._same_unlocked_space(g.pos, level)
            ]
            if not room_patrol:
                continue

            room_patrol.sort(key=lambda g: float(np.linalg.norm(g.pos - self.last_known_pos)))
            flank_offsets = (-3.6, 3.6, 0.0)
            for idx, g in enumerate(room_patrol):
                is_lookout = (len(room_patrol) >= 2 and idx == len(room_patrol) - 1)
                role = "LOOKOUT" if is_lookout else "SEARCH"
                anchor = self._clamp_anchor_to_sector(
                    self.last_known_pos,
                    target_sector,
                    flank_offsets[idx % len(flank_offsets)],
                )
                anchor[1] = float(g.pos[1])
                g.receive_squad_radio(
                    anchor,
                    self.last_known_vel,
                    role,
                    colliders,
                    incident_id=iid,
                    duration=13.5,
                )

            if level is not None and not level.radio_callout:
                level.radio_callout = "HELIX SQUAD: 'Pursuit entered our sector—sweeping area once!'"
            if audio:
                audio.play("suspicious")

    def _step_human_gaze(self, dt: float, max_yaw_deg: float, check_high: bool = False):
        """Human saccadic head scan: hold gaze -> snap/pan smoothly to next angle -> hold."""
        self.gaze_hold_timer -= dt
        if self.gaze_hold_timer <= 0.0:
            self._gaze_step = (self._gaze_step + 1) % 4
            pattern = [-1.0, 0.0, 1.0, 0.25]
            self.gaze_offset_yaw = math.radians(max_yaw_deg * pattern[self._gaze_step])
            if check_high and self._gaze_step == 3:
                self.gaze_offset_pitch = 0.22  # Glance up at elevated parkour catwalks!
            else:
                self.gaze_offset_pitch = -0.06
            self.gaze_hold_timer = 0.85 + 0.25 * (self._gaze_step % 2)

    def update(self, dt: float, player, all_guards: list, colliders: list[AABB], level, stats: dict, audio=None):
        if self.state == "STUNNED":
            return

        dt = min(dt, 0.05)
        self.scan_phase += dt
        if self.avoid_lock_timer > 0.0:
            self.avoid_lock_timer = max(0.0, self.avoid_lock_timer - dt)

        local_cols = self._filter_local_colliders(colliders)

        # 1. Evaluate 3D Vision Cone & Raycast Occlusion
        sees_player, detect_rate = self._check_player_visibility(player, local_cols)

        if sees_player:
            self.last_known_pos = player.pos.copy()
            self.last_known_vel = player.vel.copy()
            self.los_lost_timer = 0.0
            self.suspicion = min(1.0, self.suspicion + detect_rate * dt)

            dy = float((player.pos[1] + player.eye_height * 0.7) - (self.pos[1] + 1.5))
            horiz_d = max(0.5, math.hypot(float(player.pos[0] - self.pos[0]), float(player.pos[2] - self.pos[2])))
            target_pitch = float(np.clip(math.atan2(dy, horiz_d), -0.65, 0.65))
            self.look_pitch += (target_pitch - self.look_pitch) * min(1.0, dt * 8.5)

            if self.suspicion >= 1.0 and self.state != "ALERT":
                self._enter_alert(all_guards, colliders, stats, audio, level)
            elif self.suspicion >= 0.36 and self.state in ("PATROL", "LOOKOUT"):
                self.state = "SUSPICIOUS"
                self.state_timer = 8.0
                self.startle_timer = 0.30
                if audio:
                    audio.play("suspicious")
        else:
            if self.state != "ALERT":
                decay = 0.08 if self.state == "SEARCHING" else 0.16
                self.suspicion = max(0.0, self.suspicion - decay * dt)

        # Smoothly blend human posture (rifle ready & combat crouch)
        target_rifle = 1.0 if self.state in ("SUSPICIOUS", "SEARCHING", "ALERT") else 0.15
        target_crouch = 1.0 if self.state == "ALERT" else (0.35 if self.state == "SEARCHING" else 0.0)
        self.rifle_raise += (target_rifle - self.rifle_raise) * min(1.0, dt * 7.0)
        self.crouch_lean += (target_crouch - self.crouch_lean) * min(1.0, dt * 6.0)

        # 2. Tactical State Machine
        if self.state == "PATROL":
            wp = self.waypoints[self.wp_index]
            arrived = self._steer_smooth(wp["pos"], 2.30, dt, local_cols, stop_dist=0.50)
            self._step_human_gaze(dt, 20.0, check_high=True)
            self.look_yaw = _lerp_angle(self.look_yaw, self.body_yaw + self.gaze_offset_yaw, 3.4 * dt)
            if not sees_player:
                self.look_pitch += (self.gaze_offset_pitch - self.look_pitch) * min(1.0, dt * 4.0)
            if arrived:
                if wp["lookout"] > 0.1:
                    self.state = "LOOKOUT"
                    self.lookout_timer = wp["lookout"]
                    self.gaze_hold_timer = 0.2
                else:
                    self.wp_index = (self.wp_index + 1) % len(self.waypoints)

        elif self.state == "LOOKOUT":
            self._decelerate_to_stop(dt)
            wp = self.waypoints[self.wp_index]
            self.body_yaw = _lerp_angle(self.body_yaw, wp["yaw"], 3.4 * dt)
            self._step_human_gaze(dt, 52.0, check_high=True)
            self.look_yaw = _lerp_angle(self.look_yaw, wp["yaw"] + self.gaze_offset_yaw, 4.2 * dt)
            if not sees_player:
                self.look_pitch += (self.gaze_offset_pitch - self.look_pitch) * min(1.0, dt * 4.5)
            self.lookout_timer -= dt
            if self.lookout_timer <= 0.0:
                self.wp_index = (self.wp_index + 1) % len(self.waypoints)
                self.state = "PATROL"

        elif self.state == "SUSPICIOUS":
            self.state_timer -= dt
            to_lkp = self.last_known_pos - self.pos
            target_yaw = math.atan2(float(to_lkp[0]), float(-to_lkp[2]))

            if self.startle_timer > 0.0:
                # Double-take pause: snap gaze toward stimulus before advancing!
                self.startle_timer -= dt
                self._decelerate_to_stop(dt)
                self.body_yaw = _lerp_angle(self.body_yaw, target_yaw, 6.5 * dt)
                self.look_yaw = _lerp_angle(self.look_yaw, target_yaw, 9.5 * dt)
            elif sees_player:
                self.body_yaw = _lerp_angle(self.body_yaw, target_yaw, 5.5 * dt)
                self.look_yaw = _lerp_angle(self.look_yaw, target_yaw, 7.5 * dt)
                self._steer_smooth(self.last_known_pos, 2.55, dt, local_cols, stop_dist=2.2)
            else:
                arrived = self._steer_smooth(self.last_known_pos, 2.75, dt, local_cols, stop_dist=1.25)
                self._step_human_gaze(dt, 34.0, check_high=True)
                self.look_yaw = _lerp_angle(self.look_yaw, self.body_yaw + self.gaze_offset_yaw, 5.0 * dt)
                if arrived:
                    shared_iid = 0
                    for g in all_guards:
                        if (
                            g.id != self.id
                            and g.state in ("ALERT", "SEARCHING")
                            and g.incident_id > 0
                            and self._same_unlocked_space(g.pos, level)
                        ):
                            shared_iid = g.incident_id
                            break
                    iid = shared_iid if shared_iid > 0 else Guard._new_incident(initial_sector=self.sector_id)
                    self.incident_id = iid
                    self.handled_incidents.add(iid)
                    self.state = "SEARCHING"
                    self.state_timer = 11.5
                    self.holding_lookout_post = False
                    self._build_search_pattern(self.last_known_pos, self.last_known_vel, local_cols)
                elif self.state_timer <= 0.0:
                    self.state = "PATROL"

        elif self.state == "SEARCHING":
            self.state_timer -= dt
            if self.holding_lookout_post:
                arrived = self._steer_smooth(self.chokepoint_pos, 3.65, dt, local_cols, stop_dist=0.60)
                if arrived:
                    self._decelerate_to_stop(dt)
                    self.body_yaw = _lerp_angle(self.body_yaw, self.chokepoint_yaw, 4.5 * dt)
                    self._step_human_gaze(dt, 60.0, check_high=True)
                    self.look_yaw = _lerp_angle(self.look_yaw, self.chokepoint_yaw + self.gaze_offset_yaw, 5.5 * dt)
                else:
                    self.look_yaw = _lerp_angle(self.look_yaw, self.body_yaw, 5.5 * dt)
            else:
                if not self.search_points:
                    self._build_search_pattern(self.last_known_pos, self.last_known_vel, local_cols)
                target_pt = self.search_points[self.search_idx % len(self.search_points)]
                if self.search_pause > 0.0:
                    self._decelerate_to_stop(dt)
                    self.search_pause -= dt
                    self._step_human_gaze(dt, 65.0, check_high=True)
                    self.look_yaw = _lerp_angle(self.look_yaw, self.body_yaw + self.gaze_offset_yaw, 6.0 * dt)
                    if not sees_player:
                        self.look_pitch += (self.gaze_offset_pitch - self.look_pitch) * min(1.0, dt * 4.5)
                    if self.search_pause <= 0.0:
                        self.search_idx = (self.search_idx + 1) % len(self.search_points)
                else:
                    arrived = self._steer_smooth(target_pt, 3.55, dt, local_cols, stop_dist=0.85)
                    self._step_human_gaze(dt, 28.0, check_high=False)
                    self.look_yaw = _lerp_angle(self.look_yaw, self.body_yaw + self.gaze_offset_yaw, 5.5 * dt)
                    if arrived:
                        self.search_pause = 1.55

            if self.state_timer <= 0.0:
                self.state = "PATROL"
                self.holding_lookout_post = False
                self.counted_alert = False
                self.incident_id = 0

        elif self.state == "ALERT":
            to_target = (player.pos if sees_player else self.last_known_pos) - self.pos
            target_yaw = math.atan2(float(to_target[0]), float(-to_target[2]))
            self.body_yaw = _lerp_angle(self.body_yaw, target_yaw, 7.5 * dt)
            self.look_yaw = _lerp_angle(self.look_yaw, target_yaw, 9.5 * dt)

            if sees_player:
                horiz_dist = math.hypot(float(to_target[0]), float(to_target[2]))
                self.strafe_timer -= dt
                if self.strafe_timer <= 0.0:
                    self.strafe_sign = -self.strafe_sign
                    self.strafe_timer = 1.5 + 0.5 * (self.id % 2)

                if horiz_dist > 8.5:
                    self._steer_smooth(player.pos, 4.15, dt, local_cols, stop_dist=7.0)
                else:
                    # Tactical lateral strafe while aiming so guards fight like trained soldiers!
                    right_v = right_from_yaw(self.body_yaw) * self.strafe_sign
                    strafe_goal = self.pos + right_v * 2.2
                    if self._is_walkable_point(strafe_goal, local_cols):
                        self._steer_smooth(strafe_goal, 2.2, dt, local_cols, stop_dist=0.2, turn_body=False)
                    else:
                        self.strafe_sign = -self.strafe_sign
                        self._decelerate_to_stop(dt)

                self.fire_cooldown -= dt
                if self.fire_cooldown <= 0.0:
                    self.fire_cooldown = 1.15
                    muzzle, _, _ = self.get_flashlight_params()
                    # Slight target lead based on player velocity!
                    lead_pt = (
                        player.pos
                        + player.vel * 0.14
                        + np.array([0.0, player.collider_height * 0.62, 0.0], dtype=np.float32)
                    )
                    vel_dir = normalize(lead_pt - muzzle)
                    level.spawn_enemy_projectile(muzzle, vel_dir * 15.5, self.look_yaw)
                    if audio:
                        audio.play("laser")
            else:
                self.los_lost_timer += dt
                self._steer_smooth(self.last_known_pos, 4.25, dt, local_cols, stop_dist=1.1)
                if self.los_lost_timer >= 3.2:
                    if self.incident_id <= 0:
                        self.incident_id = Guard._new_incident(initial_sector=self.sector_id)
                        self.handled_incidents.add(self.incident_id)
                    self.state = "SEARCHING"
                    self.suspicion = 0.85
                    self.state_timer = 14.0
                    self.holding_lookout_post = False
                    self._build_search_pattern(self.last_known_pos, self.last_known_vel, local_cols)
                    if level is not None:
                        level.radio_callout = "HELIX SQUAD: 'Lost visual! Fan out and lock down the sector exit!'"

        # 3. One-shot cross-stage squad call if lured into another unlocked stage
        self._try_call_cross_stage_patrol_once(all_guards, colliders, level, audio)

        # Update smooth limb walk cycle
        self.current_speed = float(math.hypot(float(self.vel[0]), float(self.vel[2])))
        target_blend = min(1.0, self.current_speed / 2.4)
        self.anim_blend += (target_blend - self.anim_blend) * min(1.0, dt * 10.0)
        if self.current_speed > 0.15:
            self.walk_phase += dt * (2.6 + self.current_speed * 2.3)

    def _decelerate_to_stop(self, dt: float):
        decay = max(0.0, 1.0 - 12.0 * dt)
        self.vel[0] *= decay
        self.vel[2] *= decay

    def _enter_alert(self, all_guards: list, colliders: list[AABB], stats: dict, audio=None, level=None):
        shared_iid = 0
        for g in all_guards:
            if (
                g.id != self.id
                and g.state == "ALERT"
                and g.incident_id > 0
                and self._same_unlocked_space(g.pos, level)
            ):
                shared_iid = g.incident_id
                break
        iid = shared_iid if shared_iid > 0 else Guard._new_incident(initial_sector=self.sector_id)
        self.incident_id = iid
        self.handled_incidents.add(iid)
        Guard._incident_called_sectors.setdefault(iid, set()).add(self.sector_id)

        self.state = "ALERT"
        self.suspicion = 1.0
        self.los_lost_timer = 0.0
        self.fire_cooldown = 0.55
        if not self.counted_alert:
            self.counted_alert = True
            stats["alerts_triggered"] = stats.get("alerts_triggered", 0) + 1
        if level is not None:
            level.radio_callout = "HELIX COMMAND: 'Containment breach! Hostile spotted—all units converge!'"
        if audio:
            audio.play("alert")

        allies = [
            g for g in all_guards
            if g.id != self.id
            and g.sector_id == self.sector_id
            and g.state not in ("STUNNED", "ALERT")
            and iid not in g.handled_incidents
            and abs(float(g.pos[1] - self.pos[1])) < 4.5
            and float(np.linalg.norm(g.pos - self.pos)) < 36.0
            and self._same_unlocked_space(g.pos, level)
        ]
        allies.sort(key=lambda g: float(np.linalg.norm(g.pos - self.last_known_pos)))
        for i, ally in enumerate(allies):
            is_lookout = (len(allies) >= 2 and i == len(allies) - 1)
            role = "LOOKOUT" if is_lookout else "SEARCH"
            ally.receive_squad_radio(self.last_known_pos, self.last_known_vel, role, colliders, incident_id=iid)

    def _check_player_visibility(self, player, local_cols: list[AABB]) -> tuple[bool, float]:
        eye = self.pos + np.array([0.0, 1.58 - self.crouch_lean * 0.12, 0.0], dtype=np.float32)
        p_head = player.pos + np.array([0.0, player.eye_height * 0.95, 0.0], dtype=np.float32)
        p_torso = player.pos + np.array([0.0, player.collider_height * 0.55, 0.0], dtype=np.float32)

        diff = p_head - eye
        dist = float(np.linalg.norm(diff))
        if dist > self.vision_range:
            return False, 0.0
        if dist < 0.05:
            return True, 3.5

        to_p = diff / dist
        gaze = forward_from_angles(self.look_yaw, self.look_pitch)
        cos_ang = float(np.dot(gaze, to_p))

        outer_deg = 66.0 if self.state in ("SEARCHING", "ALERT", "SUSPICIOUS") else 56.0
        inner_deg = 29.0
        cos_outer = math.cos(math.radians(outer_deg))
        cos_inner = math.cos(math.radians(inner_deg))

        close_bump = dist < 1.65 and cos_ang > -0.15 and not player.is_crouching
        if cos_ang < cos_outer and not close_bump:
            return False, 0.0

        los_head = line_of_sight_clear(eye, p_head, local_cols)
        los_torso = line_of_sight_clear(eye, p_torso, local_cols)
        if not los_head and not los_torso:
            return False, 0.0

        exposure = 1.0 if (los_head and los_torso) else 0.62
        dist_factor = max(0.18, 1.0 - (dist / self.vision_range) ** 0.85)
        cone_factor = 1.0 if (cos_ang >= cos_inner or close_bump) else 0.42
        state_mult = 1.65 if self.state in ("SEARCHING", "ALERT") else (1.30 if self.state == "SUSPICIOUS" else 1.0)
        point_blank = 1.9 if (dist < 4.0 and cos_ang >= cos_inner) else 1.0
        rate = 1.85 * player.visibility * exposure * dist_factor * cone_factor * state_mult * point_blank
        return True, rate

    def _build_search_pattern(self, lkp: np.ndarray, lkv: np.ndarray, local_cols: list[AABB]):
        base_y = float(self.pos[1])
        anchor = np.array([lkp[0], base_y, lkp[2]], dtype=np.float32)
        candidates = []

        vel_flat = np.array([lkv[0], 0.0, lkv[2]], dtype=np.float32)
        if float(np.linalg.norm(vel_flat)) > 1.5:
            pred_dir = normalize(vel_flat)
            candidates.append(anchor + pred_dir * 3.6)

        candidates.append(anchor.copy())
        offsets = [(2.8, 2.2), (-2.8, 2.2), (2.6, -2.6), (-2.6, -2.6), (3.8, 0.0), (-3.8, 0.0)]
        for ox, oz in offsets:
            pt = anchor + np.array([ox, 0.0, oz], dtype=np.float32)
            if self._is_walkable_point(pt, local_cols):
                candidates.append(pt)
            if len(candidates) >= 4:
                break

        valid = [pt for pt in candidates if self._is_walkable_point(pt, local_cols)]
        self.search_points = valid if valid else [self.pos.copy()]
        self.search_idx = 0
        self.search_pause = 0.45

    def _is_walkable_point(self, pt: np.ndarray, local_cols: list[AABB]) -> bool:
        r = self.RADIUS + 0.06
        body_min = np.array([pt[0] - r, pt[1] + 0.12, pt[2] - r], dtype=np.float32)
        body_max = np.array([pt[0] + r, pt[1] + self.HEIGHT, pt[2] + r], dtype=np.float32)
        floor_min = np.array([pt[0] - 0.15, pt[1] - 0.45, pt[2] - 0.15], dtype=np.float32)
        floor_max = np.array([pt[0] + 0.15, pt[1] + 0.05, pt[2] + 0.15], dtype=np.float32)

        has_floor = False
        for box in local_cols:
            if box.hazard and box.intersects_aabb(floor_min, body_max):
                return False
            if not box.solid:
                continue
            if box.intersects_aabb(body_min, body_max):
                return False
            if box.intersects_aabb(floor_min, floor_max):
                has_floor = True
        return has_floor

    def _steer_smooth(
        self,
        target: np.ndarray,
        speed: float,
        dt: float,
        local_cols: list[AABB],
        stop_dist: float = 0.45,
        turn_body: bool = True,
    ) -> bool:
        """
        Smooth inertia-driven steering with committed corner rounding and axis-separated
        wall-sliding so guards never jitter or freeze on crate/pillar corners.
        """
        diff = np.array([target[0] - self.pos[0], 0.0, target[2] - self.pos[2]], dtype=np.float32)
        dist = float(np.linalg.norm(diff))
        if dist <= stop_dist:
            self._decelerate_to_stop(dt)
            return True

        desired_yaw = math.atan2(float(diff[0]), float(-diff[2]))
        ahead_dist = 0.85

        # Check direct path (both near & mid-range) so wide cover crates don't cause oscillation!
        direct_dir = forward_from_angles(desired_yaw, 0.0)
        direct_clear = (
            self._is_walkable_point(self.pos + direct_dir * 0.65, local_cols)
            and self._is_walkable_point(self.pos + direct_dir * min(dist, 1.45), local_cols)
        )
        chosen_dir = None

        if self.avoid_lock_timer <= 0.0 and direct_clear:
            chosen_dir = direct_dir
        else:
            s = self.avoid_sign
            angles = [35.0 * s, 68.0 * s, 96.0 * s, -35.0 * s, -68.0 * s, -96.0 * s, 125.0 * s, -125.0 * s]
            for off_deg in angles:
                cand_yaw = desired_yaw + math.radians(off_deg)
                cand_dir = forward_from_angles(cand_yaw, 0.0)
                if self._is_walkable_point(self.pos + cand_dir * ahead_dist, local_cols):
                    chosen_dir = cand_dir
                    self.avoid_sign = math.copysign(1.0, off_deg)
                    # Keep side commitment locked as long as direct line is still obstructed!
                    if not direct_clear:
                        self.avoid_lock_timer = 0.70
                    break

        if chosen_dir is None:
            self._decelerate_to_stop(dt)
            return True

        # Smooth acceleration toward wish velocity
        wish_vel = chosen_dir * speed
        accel = 15.0 * dt
        self.vel[0] += float(np.clip(wish_vel[0] - self.vel[0], -accel, accel))
        self.vel[2] += float(np.clip(wish_vel[2] - self.vel[2], -accel, accel))

        if turn_body and (abs(float(self.vel[0])) + abs(float(self.vel[2]))) > 0.15:
            move_yaw = math.atan2(float(self.vel[0]), float(-self.vel[2]))
            self.body_yaw = _lerp_angle(self.body_yaw, move_yaw, 6.2 * dt)

        # Axis-separated wall sliding so touching a crate corner glides cleanly!
        nx = self.pos.copy()
        nx[0] += self.vel[0] * dt
        if self._is_walkable_point(nx, local_cols):
            self.pos[0] = nx[0]
        else:
            self.vel[0] = 0.0

        nz = self.pos.copy()
        nz[2] += self.vel[2] * dt
        if self._is_walkable_point(nz, local_cols):
            self.pos[2] = nz[2]
        else:
            self.vel[2] = 0.0

        return False


class Sniper:
    """
    Stage 4 Overwatch Rail-Sniper:
    Stationed on elevated ledges across the cryo-acid abyss behind waist-high railings.
    Continuously sweeps a visible laser sight across the gaps between the 3 cover walls;
    if the player enters their line of sight (not hidden behind a cover wall), locks on
    and fires high-velocity rail rounds with ballistic dispersion (no guaranteed hit).
    """

    VISION_RANGE = 48.0

    def __init__(
        self,
        sniper_id: int,
        pos,
        base_yaw_deg: float = -90.0,
        sweep_deg: float = 24.0,
        phase_offset: float = 0.0,
    ):
        self.id = sniper_id
        self.spawn_pos = np.array(pos, dtype=np.float32)
        self.base_yaw = math.radians(base_yaw_deg)
        self.sweep_rad = math.radians(sweep_deg)
        self.phase_offset = float(phase_offset)
        self._rng = random.Random(100 + sniper_id)
        self.reset()

    def reset(self):
        self.pos = self.spawn_pos.copy()
        self.body_yaw = self.base_yaw
        self.look_yaw = self.base_yaw
        self.look_pitch = -0.07
        self.state = "SCANNING"  # "SCANNING" or "LOCKED"
        self.scan_time = self.phase_offset
        self.lock_timer = 0.0
        self.lock_required = 0.48
        self.fire_cooldown = 0.35
        self.cooldown_memory = 0.0
        self.laser_start = self.pos + np.array([-0.55, 1.32, 0.0], dtype=np.float32)
        self.laser_end = self.pos + np.array([-26.0, 1.0, 0.0], dtype=np.float32)
        self.laser_len = 25.5

    def get_muzzle_pos(self) -> np.ndarray:
        aim_fwd = forward_from_angles(self.look_yaw, self.look_pitch)
        right = right_from_yaw(self.body_yaw)
        return (
            self.pos
            + right * 0.16
            + aim_fwd * 0.92
            + np.array([0.0, 1.34, 0.0], dtype=np.float32)
        )

    def _filter_sniper_colliders(self, colliders: list[AABB]) -> list[AABB]:
        sz = float(self.pos[2])
        z_lo, z_hi = sz - 34.0, sz + 34.0
        return [b for b in colliders if float(b.max_pt[2]) >= z_lo and float(b.min_pt[2]) <= z_hi]

    def _can_see_player(self, player, local_cols: list[AABB]) -> tuple[bool, bool]:
        """
        Return (sees_player, in_direct_scope).
        Hiding behind any of the 3 cover walls completely occludes both head and torso!
        """
        eye = self.pos + np.array([0.0, 1.54, 0.0], dtype=np.float32)
        p_head = player.pos + np.array([0.0, player.eye_height * 0.92, 0.0], dtype=np.float32)
        p_torso = player.pos + np.array([0.0, player.collider_height * 0.54, 0.0], dtype=np.float32)

        diff = p_head - eye
        dist = float(np.linalg.norm(diff))
        if dist > self.VISION_RANGE or dist < 0.2:
            return False, False

        to_p = diff / dist
        base_fwd = forward_from_angles(self.base_yaw, -0.06)
        # Wide overwatch arc across the opposite gaps (+-58 deg around base overwatch direction)
        if float(np.dot(base_fwd, to_p)) < math.cos(math.radians(58.0)):
            return False, False

        clear = (
            line_of_sight_clear(eye, p_head, local_cols)
            or line_of_sight_clear(eye, p_torso, local_cols)
        )
        if not clear:
            return False, False

        cur_gaze = forward_from_angles(self.look_yaw, self.look_pitch)
        in_scope = float(np.dot(cur_gaze, to_p)) >= math.cos(math.radians(24.0))
        return True, in_scope

    def _update_laser_ray(self, local_cols: list[AABB]):
        muzzle = self.get_muzzle_pos()
        aim_dir = forward_from_angles(self.look_yaw, self.look_pitch)
        max_len = 42.0
        best_t = max_len
        for box in local_cols:
            if not box.solid or box.hazard or not box.occludes_sight:
                continue
            t = ray_intersects_aabb(muzzle, aim_dir, box.min_pt, box.max_pt, best_t)
            if 0.15 < t < best_t:
                best_t = t
        self.laser_start = muzzle
        self.laser_len = best_t
        self.laser_end = muzzle + aim_dir * best_t

    def update(self, dt: float, player, colliders: list[AABB], level, stats: dict, audio=None):
        dt = min(dt, 0.05)
        # Active strictly while player is inside Stage 4 (z in [-197.0, -152.0])
        pz = float(player.pos[2])
        if pz > -152.0 or pz < -197.0:
            self.state = "SCANNING"
            self.lock_timer = 0.0
            self.cooldown_memory = 0.0
            return

        local_cols = self._filter_sniper_colliders(colliders)
        if self.fire_cooldown > 0.0:
            self.fire_cooldown = max(0.0, self.fire_cooldown - dt)

        sees_player, in_scope = self._can_see_player(player, local_cols)

        if sees_player:
            was_scanning = (self.state != "LOCKED")
            self.state = "LOCKED"
            self.cooldown_memory = 0.55
            if was_scanning:
                self.lock_required = 0.30 if in_scope else 0.46
                self.lock_timer = 0.0
                if audio:
                    audio.play("sniper_lock")
                if level is not None and not level.radio_callout:
                    level.radio_callout = "OVERWATCH SNIPER: 'Target in the gap—taking the shot!'"

            # Slew rifle & laser sight onto player's center-of-mass
            eye = self.pos + np.array([0.0, 1.44, 0.0], dtype=np.float32)
            target_pt = player.pos + np.array([0.0, player.collider_height * 0.58, 0.0], dtype=np.float32)
            diff = target_pt - eye
            horiz_d = max(0.5, math.hypot(float(diff[0]), float(diff[2])))
            desired_yaw = math.atan2(float(diff[0]), float(-diff[2]))
            desired_pitch = float(np.clip(math.atan2(float(diff[1]), horiz_d), -0.55, 0.45))

            self.look_yaw = _lerp_angle(self.look_yaw, desired_yaw, 7.5 * dt)
            self.body_yaw = _lerp_angle(self.body_yaw, desired_yaw, 5.0 * dt)
            self.look_pitch += (desired_pitch - self.look_pitch) * min(1.0, dt * 8.5)

            self.lock_timer += dt
            if self.lock_timer >= self.lock_required and self.fire_cooldown <= 0.0:
                self.fire_cooldown = 1.12
                muzzle = self.get_muzzle_pos()
                # Marksman lead: anticipate horizontal movement over ~85% of the round's flight time
                aim_center = player.pos + np.array([0.0, player.collider_height * 0.56, 0.0], dtype=np.float32)
                flight_t = float(np.linalg.norm(aim_center - muzzle)) / 110.0
                lead_t = min(0.8, flight_t * 0.95)
                h_vel = np.array([player.vel[0], 0.0, player.vel[2]], dtype=np.float32)
                lead_pt = aim_center + h_vel * lead_t
                ideal_dir = normalize(lead_pt - muzzle)

                # Ballistic dispersion ("no guarantee to hit you"): sprinting/sliding/jumping widens spread!
                move_factor = min(1.0, player.horizontal_speed() / 8.5)
                evade_bonus = 0.95 if (player.is_sliding or not player.on_ground) else 0.0
                sigma_yaw = math.radians(0.95 + 1.25 * move_factor + evade_bonus)
                sigma_pitch = math.radians(0.80 + 0.90 * move_factor + evade_bonus * 0.7)

                base_shot_yaw = math.atan2(float(ideal_dir[0]), float(-ideal_dir[2]))
                base_shot_pitch = math.asin(float(np.clip(ideal_dir[1], -0.95, 0.95)))
                noisy_yaw = base_shot_yaw + self._rng.gauss(0.0, sigma_yaw)
                noisy_pitch = base_shot_pitch + self._rng.gauss(0.0, sigma_pitch)
                shot_dir = forward_from_angles(noisy_yaw, noisy_pitch)

                level.spawn_enemy_projectile(
                    muzzle,
                    shot_dir * 110.0,
                    noisy_yaw,
                    damage=34.0,
                    kind="sniper",
                    ttl=0.9,
                )
                if audio:
                    audio.play("sniper_shot")
        else:
            if self.cooldown_memory > 0.0:
                self.cooldown_memory = max(0.0, self.cooldown_memory - dt)
            else:
                self.state = "SCANNING"
                self.lock_timer = 0.0
                self.scan_time += dt * 0.82
                # Smooth marksman sweep across the gaps with brief holds near extrema
                wave = math.sin(self.scan_time) + 0.18 * math.sin(self.scan_time * 3.0)
                target_yaw = self.base_yaw + float(np.clip(wave, -1.0, 1.0)) * self.sweep_rad
                self.look_yaw = _lerp_angle(self.look_yaw, target_yaw, 2.2 * dt)
                self.body_yaw = _lerp_angle(self.body_yaw, target_yaw, 1.8 * dt)
                self.look_pitch += (-0.07 - self.look_pitch) * min(1.0, dt * 3.5)

        self._update_laser_ray(local_cols)
