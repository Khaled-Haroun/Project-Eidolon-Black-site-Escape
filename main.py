"""
PROJECT EIDOLON: BLACKSITE ESCAPE
A 3D First-Person Sci-Fi Parkour & Stealth Escape Game built with PyOpenGL & GLFW.

Controls:
  WASD          - Move
  Mouse / Arrows- Look around
  Left Shift    - Sprint
  Space         - Jump / Climb Half-Ledge & High Ledge / Wall-Run & Wall-Jump
  Left Ctrl / C - Silent Crouch / Crouch-Slide (while Sprinting)
  E             - Interact (Pick up Cell Keycard, Open Doors, Hack Story Terminals)
  Q / G         - Toss Metallic Decoy Bolt (distracts guards)
  F             - Silent Takedown (behind unalerted guard)
  Tab           - Toggle 3D Objective Waypoint
  R             - Reload Latest Sector Checkpoint
  Esc           - Pause / Close Terminal
"""

import math
import os
import sys
import time
import OpenGL
OpenGL.ERROR_CHECKING = False
import glfw
import numpy as np

# Ensure local imports resolve cleanly regardless of working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from audio import AudioSystem
from glutils import create_window
from level import BlacksiteLevel
from math3d import forward_from_angles
from player import Player
from renderer import GameRenderer


class BlacksiteEscapeGame:
    def __init__(self, width: int = 1280, height: int = 720, visible: bool = True, enable_audio: bool = True):
        self.width = width
        self.height = height
        self.window = create_window(
            width,
            height,
            "Project Eidolon: Blacksite Escape [PyOpenGL 3.3 Core]",
            visible=visible,
            samples=4,
        )
        glfw.swap_interval(1)

        fb_w, fb_h = glfw.get_framebuffer_size(self.window)
        self.renderer = GameRenderer(fb_w, fb_h)
        self.audio = AudioSystem(os.path.join(SCRIPT_DIR, "sfx_cache"), enabled=enable_audio)

        # Input tracking
        self.keys_down: set[int] = set()
        self.keys_just_pressed: set[int] = set()
        self.first_mouse = True
        self.last_mouse_x = width * 0.5
        self.last_mouse_y = height * 0.5
        self.mouse_dx = 0.0
        self.mouse_dy = 0.0
        self.dragging_sens_slider = False

        glfw.set_framebuffer_size_callback(self.window, self._on_resize)
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor_pos)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_scroll_callback(self.window, self._on_scroll)

        self.show_waypoint = True
        self.restart_full_mission(start_on_title=True)

    def restart_full_mission(self, start_on_title: bool = False):
        prev_sprint_toggle = (
            self.player.sprint_toggle_mode
            if getattr(self, "player", None) is not None
            else True
        )
        prev_sens = (
            self.player.camera_sensitivity
            if getattr(self, "player", None) is not None
            else Player.DEFAULT_SENSITIVITY
        )
        self.level = BlacksiteLevel()
        self.renderer.build_level_meshes(self.level.static_boxes)
        self.guards = self.level.create_guards()
        self.snipers = self.level.create_snipers()
        self.player = Player(self.level.player_spawn, self.level.player_spawn_yaw)
        self.player.sprint_toggle_mode = prev_sprint_toggle
        self.player.set_camera_sensitivity(prev_sens)

        self.game_time = 0.0
        self.run_elapsed = 0.0
        self.active_terminal = None
        self.toast_text = ""
        self.toast_timer = 0.0
        self.death_reason = ""
        self.stats = {"elapsed": 0.0, "alerts_triggered": 0, "takedowns": 0}

        if start_on_title:
            self._set_mode("TITLE")
        else:
            self._set_mode("PLAYING")
            self.show_toast("CIPHER WHISPER: Check the floor by your cell door—I dropped a keycard!", 6.5)

    def respawn_at_checkpoint(self):
        cp = self.level.checkpoints[self.level.active_checkpoint_idx]
        self.player.respawn(cp["pos"], cp["yaw"])
        self.level.enemy_projectiles.clear()
        self.level.distraction_bolts.clear()
        # Calm active guards back to patrol/lookout (preserving stunned guards!)
        for g in self.guards:
            if g.state != "STUNNED":
                g.reset()
        for s in self.snipers:
            s.reset()
        self._set_mode("PLAYING")
        self.show_toast(f"SECTOR CHECKPOINT RESTORED // {cp['name']}", 3.8)

    def show_toast(self, text: str, duration: float = 4.5):
        self.toast_text = text
        self.toast_timer = duration

    def _set_mode(self, new_mode: str):
        self.mode = new_mode
        self.dragging_sens_slider = False
        self.keys_just_pressed.clear()
        if new_mode == "PLAYING":
            self.first_mouse = True
            glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_DISABLED)
            self.audio.set_music_paused(False)
        else:
            glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_NORMAL)
            if new_mode in ("PAUSED", "CAUGHT"):
                self.audio.set_music_paused(True)

    def _on_resize(self, window, w: int, h: int):
        self.width = max(1, w)
        self.height = max(1, h)
        self.renderer.resize(self.width, self.height)

    def _on_key(self, window, key: int, scancode: int, action: int, mods: int):
        if action == glfw.PRESS:
            self.keys_down.add(key)
            self.keys_just_pressed.add(key)
        elif action == glfw.RELEASE:
            self.keys_down.discard(key)

    def _window_to_hud(self, xpos: float, ypos: float) -> tuple[float, float]:
        win_w, win_h = glfw.get_window_size(self.window)
        hx = (xpos / max(1, win_w)) * self.renderer.hud_w
        hy = (ypos / max(1, win_h)) * self.renderer.hud_h
        return hx, hy

    def _update_sensitivity_from_hud_x(self, hx: float):
        x0, _, x1, _ = self.renderer.get_pause_sensitivity_bar_rect()
        t = max(0.0, min(1.0, (hx - x0) / max(1.0, float(x1 - x0))))
        val = self.player.MIN_SENSITIVITY + t * (self.player.MAX_SENSITIVITY - self.player.MIN_SENSITIVITY)
        if abs(val - self.player.DEFAULT_SENSITIVITY) <= 0.02:
            val = self.player.DEFAULT_SENSITIVITY
        self.player.set_camera_sensitivity(val)

    def _on_cursor_pos(self, window, xpos: float, ypos: float):
        if self.mode != "PLAYING":
            self.last_mouse_x = xpos
            self.last_mouse_y = ypos
            if self.mode == "PAUSED" and self.dragging_sens_slider:
                hx, _ = self._window_to_hud(xpos, ypos)
                self._update_sensitivity_from_hud_x(hx)
            return
        if self.first_mouse:
            self.last_mouse_x = xpos
            self.last_mouse_y = ypos
            self.first_mouse = False
            return
        self.mouse_dx += xpos - self.last_mouse_x
        self.mouse_dy += ypos - self.last_mouse_y
        self.last_mouse_x = xpos
        self.last_mouse_y = ypos

    def _on_mouse_button(self, window, button: int, action: int, mods: int):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.PRESS:
            if self.mode == "TITLE":
                self._set_mode("PLAYING")
                self.show_toast("CIPHER WHISPER: Grab the magnetic keycard by the cell door [E]!", 6.5)
            elif self.mode == "PAUSED":
                cx_pos, cy_pos = glfw.get_cursor_pos(self.window)
                hx, hy = self._window_to_hud(cx_pos, cy_pos)
                x0, y0, x1, y1 = self.renderer.get_pause_sensitivity_bar_rect()
                if (x0 - 16) <= hx <= (x1 + 16) and (y0 - 16) <= hy <= (y1 + 16):
                    self.dragging_sens_slider = True
                    self._update_sensitivity_from_hud_x(hx)
        elif action == glfw.RELEASE:
            self.dragging_sens_slider = False

    def _on_scroll(self, window, xoffset: float, yoffset: float):
        """Mouse wheel Tactical Recon Zoom (CS352 glutils.Camera scroll_callback)."""
        if self.mode == "PLAYING":
            self.renderer.camera.process_mouse_scroll(yoffset)

    def _handle_ui_keys(self):
        jp = self.keys_just_pressed

        if glfw.KEY_TAB in jp:
            self.show_waypoint = not self.show_waypoint

        # [1] (number key above Q): Cycle 3 UI Modes (1 = Full, 2 = Minimal, 3 = No UI)
        if glfw.KEY_1 in jp:
            um = self.renderer.cycle_ui_mode()
            names = {1: "MODE 1 (FULL UI)", 2: "MODE 2 (STREAMLINED UI)", 3: "MODE 3 (NO UI)"}
            self.show_toast(f"HUD LAYOUT // {names[um]}", 2.8)

        # [T]: Switch Sprint Input between Hold-Shift and Toggle-Shift
        if glfw.KEY_T in jp:
            self.player.sprint_toggle_mode = not self.player.sprint_toggle_mode
            self.player.sprint_latched = False
            lbl = "TOGGLE SHIFT" if self.player.sprint_toggle_mode else "HOLD SHIFT"
            self.show_toast(f"SPRINT INPUT // {lbl}", 3.0)

        # [V]: Toggle Guard Vision POV Cones ON / OFF
        if glfw.KEY_V in jp:
            vc = self.renderer.toggle_guard_cones()
            self.show_toast(f"GUARD VISION POV CONES // {'ON' if vc else 'OFF'}", 3.0)

        # [M]: Toggle Gameplay Synthwave Music ON / OFF
        if glfw.KEY_M in jp:
            mo = self.audio.toggle_music()
            self.show_toast(f"GAMEPLAY MUSIC // {'ON' if mo else 'MUTED'}", 3.0)

        # CS352 Course Concept Live Toggles (Wireframe EBO / Texture Filtering)
        if glfw.KEY_F1 in jp:
            wf = self.renderer.toggle_wireframe()
            self.show_toast(f"RENDER MODE // EBO WIREFRAME: {'ON' if wf else 'OFF'}", 3.0)
        if glfw.KEY_F2 in jp:
            nf = self.renderer.toggle_filtering()
            self.show_toast(f"TEXTURE FILTER // {'GL_NEAREST (Blocky)' if nf else 'GL_LINEAR_MIPMAP_LINEAR'}", 3.0)

        if self.mode == "TITLE":
            if glfw.KEY_E in jp:
                self._set_mode("PLAYING")
                self.show_toast("CIPHER WHISPER: Grab the magnetic keycard by the cell door [E]!", 6.5)
            elif glfw.KEY_ESCAPE in jp:
                glfw.set_window_should_close(self.window, True)

        elif self.mode == "TERMINAL":
            if glfw.KEY_E in jp or glfw.KEY_ESCAPE in jp:
                self.active_terminal = None
                self._set_mode("PLAYING")

        elif self.mode == "PAUSED":
            if glfw.KEY_ESCAPE in jp or glfw.KEY_E in jp:
                self._set_mode("PLAYING")
            elif glfw.KEY_LEFT in jp or glfw.KEY_MINUS in jp:
                self.player.set_camera_sensitivity(round(self.player.camera_sensitivity - 0.05, 2))
            elif glfw.KEY_RIGHT in jp or glfw.KEY_EQUAL in jp:
                self.player.set_camera_sensitivity(round(self.player.camera_sensitivity + 0.05, 2))
            elif glfw.KEY_R in jp:
                self.respawn_at_checkpoint()
            elif glfw.KEY_F10 in jp:
                self.restart_full_mission(start_on_title=False)
            elif glfw.KEY_X in jp:
                glfw.set_window_should_close(self.window, True)

        elif self.mode == "CAUGHT":
            if glfw.KEY_E in jp or glfw.KEY_R in jp:
                self.respawn_at_checkpoint()
            elif glfw.KEY_ESCAPE in jp:
                glfw.set_window_should_close(self.window, True)

        elif self.mode == "VICTORY":
            if glfw.KEY_F10 in jp or glfw.KEY_R in jp:
                self.restart_full_mission(start_on_title=False)
            elif glfw.KEY_E in jp or glfw.KEY_ESCAPE in jp:
                glfw.set_window_should_close(self.window, True)

        elif self.mode == "PLAYING":
            if glfw.KEY_ESCAPE in jp:
                self._set_mode("PAUSED")
            elif glfw.KEY_R in jp:
                self.respawn_at_checkpoint()
            elif glfw.KEY_F10 in jp:
                self.restart_full_mission(start_on_title=False)

    def _compute_context_and_interactions(self) -> str:
        """Return HUD context prompt and execute [E], [F], [Q] actions when pressed."""
        jp = self.keys_just_pressed
        prompt = ""

        # 1. Check silent takedown opportunity [F]
        takedown_target = None
        for g in self.guards:
            if g.can_be_taken_down(self.player):
                takedown_target = g
                break
        if takedown_target is not None:
            prompt = "[F] SILENT NEURAL TAKEDOWN"
            if glfw.KEY_F in jp:
                takedown_target.stun(self.audio)
                self.stats["takedowns"] += 1
                self.show_toast("GUARD NEUTRALIZED SILENTLY", 2.6)
                return prompt

        # 2. Check Dropped Keycard pickup [E]
        if not self.level.keycard_collected:
            dist_k = float(np.linalg.norm(self.level.keycard_pos - self.player.pos))
            if dist_k < 2.55:
                prompt = "[E] PICK UP CELL KEYCARD & CIPHER'S NOTE"
                if glfw.KEY_E in jp:
                    self.level.keycard_collected = True
                    self.audio.play("pickup")
                    self.show_toast(
                        "NOTE FROM CIPHER: 'Subject 404—use my key on the cell door. Hack all 3 Helix Terminals to learn why they kidnapped you!'",
                        7.5,
                    )
                    return ""

        # 3. Check Doors [E] (do not overwrite active keycard pickup prompt)
        if not prompt:
            for door in self.level.doors:
                if not door.is_open:
                    d_center = (door.closed_min + door.closed_max) * 0.5
                    dist_d = float(np.linalg.norm(d_center - (self.player.pos + np.array([0.0, 1.0, 0.0], dtype=np.float32))))
                    if dist_d < 2.9:
                        if door.id == "cell_door":
                            if self.level.keycard_collected:
                                prompt = "[E] UNLOCK CONTAINMENT CELL B-07"
                                if glfw.KEY_E in jp:
                                    door.unlock_and_open(self.audio)
                                    self.show_toast("CELL B-07 UNLOCKED — Stay out of sight & watch for low slide gaps!", 5.0)
                            else:
                                prompt = "LOCKED — Pick up Dropped Keycard first!"
                        else:
                            prompt = f"LOCKED — Requires {door.requires}"

        # 4. Check Story Data Terminals [E]
        for term in self.level.terminals:
            dist_t = float(np.linalg.norm(term["pos"] - self.player.pos))
            if dist_t < 2.85:
                action_verb = "REVIEW" if term["read"] else "HACK & READ"
                prompt = f"[E] {action_verb} {term['code']}"
                if glfw.KEY_E in jp:
                    was_unread = not term["read"]
                    term["read"] = True
                    self.active_terminal = term
                    self.audio.play("pickup")
                    if was_unread:
                        self.level.active_checkpoint_idx = max(self.level.active_checkpoint_idx, term["checkpoint_idx"])
                        for d in self.level.doors:
                            if d.id == term["door_to_open"]:
                                d.unlock_and_open(self.audio)
                        if term["id"] == 3:
                            self.level.lockdown_active = True
                            self.show_toast("LOCKDOWN TRIGGERED! Sprint, Slide & Wall-Run up the Ascension Shaft!", 6.5)
                    self._set_mode("TERMINAL")
                    return prompt

        # 5. Parkour climb hint when standing near a half-ledge / high ledge
        if not prompt and self.player.can_ledge_hint and self.player.on_ground:
            prompt = "[SPACE] CLIMB LEDGE"

        # 6. Throw metallic Decoy Bolt [Q] or [G]
        if (glfw.KEY_Q in jp or glfw.KEY_G in jp) and self.player.decoy_cooldown <= 0.0:
            self.player.decoy_cooldown = 5.5
            eye = self.player.get_camera_eye()
            aim = forward_from_angles(self.player.yaw, self.player.pitch)
            self.level.throw_distraction_bolt(eye + aim * 0.55, aim)

        return prompt

    def step_simulation(self, dt: float) -> str:
        """Advance one simulation tick during PLAYING mode; returns contextual prompt string."""
        self.game_time += dt
        self.run_elapsed += dt
        if self.toast_timer > 0.0:
            self.toast_timer = max(0.0, self.toast_timer - dt)
            if self.toast_timer <= 0.0:
                self.toast_text = ""

        # Apply mouse & optional arrow-key look
        look_kb_x = (1.0 if glfw.KEY_RIGHT in self.keys_down else 0.0) - (1.0 if glfw.KEY_LEFT in self.keys_down else 0.0)
        look_kb_y = (1.0 if glfw.KEY_DOWN in self.keys_down else 0.0) - (1.0 if glfw.KEY_UP in self.keys_down else 0.0)
        self.player.apply_mouse_delta(
            self.mouse_dx + look_kb_x * 950.0 * dt,
            self.mouse_dy + look_kb_y * 750.0 * dt,
        )
        self.mouse_dx = 0.0
        self.mouse_dy = 0.0

        crouch_held = (glfw.KEY_LEFT_CONTROL in self.keys_down) or (glfw.KEY_RIGHT_CONTROL in self.keys_down)
        crouch_just = (
            (glfw.KEY_LEFT_CONTROL in self.keys_just_pressed)
            or (glfw.KEY_RIGHT_CONTROL in self.keys_just_pressed)
            or (glfw.KEY_C in self.keys_just_pressed)
        )
        sprint_just = (glfw.KEY_LEFT_SHIFT in self.keys_just_pressed) or (glfw.KEY_RIGHT_SHIFT in self.keys_just_pressed)
        inputs = {
            "forward": glfw.KEY_W in self.keys_down,
            "backward": glfw.KEY_S in self.keys_down,
            "left": glfw.KEY_A in self.keys_down,
            "right": glfw.KEY_D in self.keys_down,
            "sprint": (glfw.KEY_LEFT_SHIFT in self.keys_down) or (glfw.KEY_RIGHT_SHIFT in self.keys_down),
            "sprint_just_pressed": sprint_just,
            "jump_pressed": glfw.KEY_SPACE in self.keys_just_pressed,
            "jump_held": glfw.KEY_SPACE in self.keys_down,
            "crouch_held": crouch_held,
            "crouch_toggle_pressed": (glfw.KEY_C in self.keys_just_pressed) and not (self.player.is_sprinting or self.player.horizontal_speed() >= 6.4),
            "crouch_just_pressed": crouch_just,
        }

        self.level.advance_kinematics(dt)
        colliders = self.level.get_active_colliders()
        player_noises = self.player.update(dt, inputs, colliders, self.level, self.audio)
        world_noises = self.level.update(dt, self.player, self.guards, colliders, self.audio)

        # One-time stealth takedown & decoy discovery tip upon entering Zone 1 Stealth Hall!
        if not self.level.zone1_stealth_tip_shown and float(self.player.pos[2]) < -7.2:
            self.level.zone1_stealth_tip_shown = True
            self.show_toast("STEALTH TIP: Sneak behind guards for [F] Silent Takedown, or press [Q] to toss a Decoy!", 6.5)

        # Broadcast acoustic noise events (sprint footsteps, landings, slides, decoy bolts) to guards!
        for nev in player_noises + world_noises:
            if nev["kind"] in ("sprint", "land"):
                self.level.spawn_sound_ripple(nev["pos"], min(3.8, nev["radius"] * 0.42))
            for g in self.guards:
                g.hear_sound(nev["pos"], nev["radius"], colliders, self.audio, self.level)

        # Update all tactical guards & Stage 4 overwatch snipers
        for g in self.guards:
            g.update(dt, self.player, self.guards, colliders, self.level, self.stats, self.audio)
        for s in self.snipers:
            s.update(dt, self.player, colliders, self.level, self.stats, self.audio)

        if self.level.radio_callout:
            self.show_toast(self.level.radio_callout, 3.6)
            self.level.radio_callout = ""

        prompt = self._compute_context_and_interactions()

        # Check Chasm Hazard or Suit Shield Depletion -> play gameover SFX!
        if self.player.hit_hazard:
            self.death_reason = "FELL INTO SUBTERRANEAN CRYO-COOLANT ABYSS"
            self.audio.play("gameover")
            self._set_mode("CAUGHT")
        elif self.player.health <= 0.0:
            if getattr(self.level, "last_damage_kind", "") == "sniper":
                self.death_reason = "ELIMINATED BY OVERWATCH RAIL-SNIPER — STAY BEHIND COVER WALLS!"
            else:
                self.death_reason = "NEURAL STUN OVERLOAD — CAPTURED BY VANGUARD HELIX SECURITY"
            self.audio.play("gameover")
            self._set_mode("CAUGHT")

        # Check Surface Extraction Beacon Victory!
        dist_ext = float(np.linalg.norm(self.level.extraction_pos - self.player.pos))
        if dist_ext < 3.4:
            if self.level.all_terminals_read():
                self.stats["elapsed"] = self.run_elapsed
                self.audio.play("victory")
                self._set_mode("VICTORY")
            else:
                prompt = "HACK ALL 3 DOSSIERS FIRST TO UNLOCK VTOL EXTRACTION!"

        return prompt

    def run(self):
        last_t = time.perf_counter()
        context_prompt = ""

        while not glfw.window_should_close(self.window):
            glfw.poll_events()
            now = time.perf_counter()
            dt = min(0.05, max(0.0005, now - last_t))
            last_t = now

            self._handle_ui_keys()
            if self.mode == "PLAYING":
                context_prompt = self.step_simulation(dt)
            else:
                self.game_time += dt * 0.35
                self.mouse_dx = 0.0
                self.mouse_dy = 0.0

            self.keys_just_pressed.clear()

            vp = self.renderer.render_world(
                self.level,
                self.player,
                self.guards,
                self.game_time,
                show_viewmodel=(self.mode == "PLAYING"),
                snipers=self.snipers,
            )
            self.renderer.render_hud({
                "mode": self.mode,
                "player": self.player,
                "level": self.level,
                "guards": self.guards,
                "snipers": self.snipers,
                "vp": vp,
                "time": self.game_time,
                "context_prompt": context_prompt,
                "toast_text": self.toast_text,
                "show_waypoint": self.show_waypoint,
                "active_terminal": self.active_terminal,
                "death_reason": self.death_reason,
                "stats": self.stats,
                "music_on": self.audio.music_enabled,
                "dragging_sens": self.dragging_sens_slider,
            })

            glfw.swap_buffers(self.window)

        self.audio.shutdown()
        glfw.destroy_window(self.window)
        glfw.terminate()


if __name__ == "__main__":
    game = BlacksiteEscapeGame()
    game.run()
