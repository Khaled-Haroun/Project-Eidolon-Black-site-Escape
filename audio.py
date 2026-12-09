"""
Procedural Sci-Fi Sound Effect Synthesizer & Concurrent Stereo Gameplay Music Engine
for Project Eidolon: Blacksite Escape.

- Sound Effects (17 WAV cues including 'damage' & 'gameover'): played via winsound.PlaySound.
- Gameplay Music (32-second 120 BPM D-Minor Cyberpunk Stealth-Parkour Synth Track):
  played on an independent hardware-mixed Win32 waveOutOpen channel with seamless
  kernel-level looping (WHDR_BEGINLOOP | WHDR_ENDLOOP), so SFX never interrupt the music!
  Also supports dropping a custom WAV at `resources/custom_music.wav`.
"""

import ctypes
from ctypes import wintypes
import os
import time
import wave
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None


class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


WHDR_BEGINLOOP = 0x00000004
WHDR_ENDLOOP = 0x00000008
WAVE_MAPPER = 0xFFFFFFFF


class AudioSystem:
    SAMPLE_RATE = 22050

    def __init__(self, cache_dir: str, enabled: bool = True):
        self.enabled = enabled and (winsound is not None)
        self.music_enabled = self.enabled
        self.cache_dir = cache_dir
        self.paths: dict[str, str] = {}
        self.last_play: dict[str, float] = {}
        self.last_global = 0.0
        self.last_priority = 0

        # Win32 waveOut handle & pinned buffers for seamless looping background music
        self._hwave = wintypes.HANDLE()
        self._music_opened = False
        self._music_playing = False
        self._music_pcm_buf = None
        self._music_hdr = None

        if self.enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
            self._generate_all_sfx()
            self._init_background_music()

    def _save_wav(self, name: str, samples: np.ndarray):
        path = os.path.join(self.cache_dir, f"{name}.wav")
        clipped = np.clip(samples, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.SAMPLE_RATE)
            wf.writeframes(pcm.tobytes())
        self.paths[name] = path

    def _env(self, n: int, attack: float = 0.05, decay: float = 0.95) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        up = np.clip(t / max(attack, 1e-4), 0.0, 1.0)
        down = np.clip((1.0 - t) / max(decay, 1e-4), 0.0, 1.0) ** 1.6
        return np.minimum(up, down)

    def _generate_all_sfx(self):
        sr = self.SAMPLE_RATE
        rng = np.random.default_rng(42)

        # Footstep tap
        n = int(sr * 0.065)
        t = np.linspace(0, 0.065, n, dtype=np.float32)
        s = (np.sin(2 * np.pi * 115 * t) * 0.5 + rng.uniform(-0.35, 0.35, n)) * self._env(n, 0.05, 0.95) * 0.24
        self._save_wav("step", s)

        # Jump impulse
        n = int(sr * 0.14)
        freq = np.linspace(160, 340, n)
        s = np.sin(2 * np.pi * np.cumsum(freq) / sr) * self._env(n, 0.08, 0.92) * 0.32
        self._save_wav("jump", s)

        # Wall-run attach kinetic hum
        n = int(sr * 0.18)
        freq = np.linspace(220, 480, n)
        s = (np.sin(2 * np.pi * np.cumsum(freq) / sr) * 0.7 + rng.uniform(-0.2, 0.2, n)) * self._env(n, 0.1, 0.9) * 0.32
        self._save_wav("wallrun", s)

        # Wall-jump launch
        n = int(sr * 0.18)
        freq = np.linspace(260, 620, n)
        s = np.sin(2 * np.pi * np.cumsum(freq) / sr) * self._env(n, 0.05, 0.95) * 0.38
        self._save_wav("walljump", s)

        # Half-ledge / Ledge climb grab
        n = int(sr * 0.20)
        freq = np.linspace(140, 290, n)
        s = (np.sin(2 * np.pi * np.cumsum(freq) / sr) + rng.uniform(-0.25, 0.25, n)) * self._env(n, 0.08, 0.92) * 0.34
        self._save_wav("mantle", s)

        # Crouch slide whoosh
        n = int(sr * 0.28)
        noise = rng.uniform(-1.0, 1.0, n).astype(np.float32)
        kernel = np.ones(14, dtype=np.float32) / 14.0
        s = np.convolve(noise, kernel, mode="same") * self._env(n, 0.12, 0.88) * 0.55
        self._save_wav("slide", s)

        # Landing thud
        n = int(sr * 0.11)
        freq = np.linspace(130, 55, n)
        s = np.sin(2 * np.pi * np.cumsum(freq) / sr) * self._env(n, 0.04, 0.96) * 0.40
        self._save_wav("land", s)

        # Keycard / Terminal pickup chime
        n = int(sr * 0.32)
        t = np.linspace(0, 0.32, n, dtype=np.float32)
        s = np.where(t < 0.14, np.sin(2 * np.pi * 660 * t), np.sin(2 * np.pi * 990 * t)) * self._env(n, 0.05, 0.95) * 0.42
        self._save_wav("pickup", s)

        # Hydraulic door open
        n = int(sr * 0.38)
        noise = np.convolve(rng.uniform(-1.0, 1.0, n).astype(np.float32), np.ones(18, dtype=np.float32) / 18.0, mode="same")
        t = np.linspace(0, 0.38, n, dtype=np.float32)
        s = (noise * 0.6 + np.sin(2 * np.pi * 95 * t) * 0.4) * self._env(n, 0.15, 0.85) * 0.45
        self._save_wav("door", s)

        # Decoy bolt metallic clink
        n = int(sr * 0.22)
        t = np.linspace(0, 0.22, n, dtype=np.float32)
        s = (np.sin(2 * np.pi * 1480 * t) + 0.6 * np.sin(2 * np.pi * 2210 * t)) * np.exp(-t * 18.0) * 0.38
        self._save_wav("clink", s)

        # Guard suspicious ping
        n = int(sr * 0.22)
        freq = np.linspace(420, 580, n)
        s = np.sin(2 * np.pi * np.cumsum(freq) / sr) * self._env(n, 0.06, 0.94) * 0.36
        self._save_wav("suspicious", s)

        # Guard full alert klaxon
        n = int(sr * 0.42)
        t = np.linspace(0, 0.42, n, dtype=np.float32)
        freq = np.where(t < 0.21, 740.0, 520.0)
        s = np.sign(np.sin(2 * np.pi * np.cumsum(freq) / sr)) * self._env(n, 0.05, 0.95) * 0.28
        self._save_wav("alert", s)

        # Stun rifle laser shot
        n = int(sr * 0.15)
        freq = np.linspace(920, 210, n)
        s = np.sin(2 * np.pi * np.cumsum(freq) / sr) * self._env(n, 0.04, 0.96) * 0.34
        self._save_wav("laser", s)

        # Silent takedown zap
        n = int(sr * 0.20)
        freq = np.linspace(380, 110, n)
        s = (np.sin(2 * np.pi * np.cumsum(freq) / sr) + rng.uniform(-0.3, 0.3, n)) * self._env(n, 0.05, 0.95) * 0.36
        self._save_wav("takedown", s)

        # Sniper optical target lock warning chirp
        n = int(sr * 0.16)
        t = np.linspace(0, 0.16, n, dtype=np.float32)
        f_lock = np.where(t < 0.08, 1180.0, 1560.0)
        s = np.sin(2 * np.pi * np.cumsum(f_lock) / sr) * self._env(n, 0.04, 0.96) * 0.34
        self._save_wav("sniper_lock", s)

        # High-velocity Rail-Sniper crack & chasm echo
        n = int(sr * 0.34)
        t = np.linspace(0, 0.34, n, dtype=np.float32)
        crack_noise = rng.uniform(-1.0, 1.0, n).astype(np.float32) * np.exp(-t * 26.0) * 0.75
        rail_drop = np.sin(2 * np.pi * np.cumsum(np.linspace(920, 72, n)) / sr) * np.exp(-t * 11.0) * 0.68
        tail = np.convolve(rng.uniform(-0.5, 0.5, n).astype(np.float32), np.ones(8, dtype=np.float32) / 8.0, mode="same") * np.exp(-t * 6.5) * 0.35
        s = (crack_noise + rail_drop + tail) * 0.68
        self._save_wav("sniper_shot", s)

        # Player Damage / Shield Hit Impact + Electric Disruption!
        n = int(sr * 0.26)
        t = np.linspace(0, 0.26, n, dtype=np.float32)
        thud = np.sin(2 * np.pi * np.cumsum(np.linspace(195, 52, n)) / sr) * 0.75
        zaps = np.sign(np.sin(2 * np.pi * 620 * t + 8 * np.sin(2 * np.pi * 45 * t))) * 0.35
        crackle = rng.uniform(-0.45, 0.45, n).astype(np.float32)
        s = (thud + zaps + crackle) * np.exp(-t * 9.5) * 0.62
        self._save_wav("damage", s)

        # Game Over / Containment Termination Power-Down & Neural Flatline!
        n = int(sr * 1.15)
        t = np.linspace(0, 1.15, n, dtype=np.float32)
        f_drop = np.select(
            [t < 0.22, t < 0.44, t < 0.68, t >= 0.68],
            [440.0, 349.23, 261.63, np.linspace(196.0, 98.0, n)],
        )
        phase = 2 * np.pi * np.cumsum(f_drop) / sr
        sub = np.sin(phase * 0.5) * 0.55
        lead = (np.sin(phase) * 0.6 + 0.3 * np.sign(np.sin(phase))) * 0.45
        s = (sub + lead) * self._env(n, 0.03, 0.97) * 0.55
        self._save_wav("gameover", s)

        # Victory fanfare
        n = int(sr * 0.65)
        t = np.linspace(0, 0.65, n, dtype=np.float32)
        f = np.select([t < 0.18, t < 0.36, t >= 0.36], [523.25, 659.25, 783.99])
        s = np.sin(2 * np.pi * np.cumsum(f) / sr) * self._env(n, 0.04, 0.96) * 0.42
        self._save_wav("victory", s)

    def _load_and_convert_custom_wav(self, wav_path: str) -> bytes | None:
        """Load any user-supplied 16-bit/8-bit mono or stereo WAV (any sample rate) into 22050 Hz stereo PCM."""
        try:
            with wave.open(wav_path, "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                fr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)

            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                return None

            arr = arr.reshape((-1, ch))
            if ch == 1:
                arr = np.repeat(arr, 2, axis=1)
            elif ch > 2:
                arr = arr[:, :2]

            if fr != self.SAMPLE_RATE:
                out_len = max(1, int(len(arr) * (self.SAMPLE_RATE / float(fr))))
                x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
                left = np.interp(x_new, x_old, arr[:, 0])
                right = np.interp(x_new, x_old, arr[:, 1])
                arr = np.column_stack([left, right])

            return (np.clip(arr * 0.65, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        except Exception:
            return None

    def _compose_stealth_parkour_music(self) -> bytes:
        """
        Compose a dark, brooding 36-second Subterranean Blacksite Stealth & Suspense Score
        (C Phrygian / C Minor dark ambient drones, sub-bass reactor pulse, muffled heartbeat
        percussion, and filtered industrial tension swells—zero cheesy bells or synthpop!).
        """
        sr = self.SAMPLE_RATE
        old_cache = os.path.join(self.cache_dir, "blacksite_theme.wav")
        if os.path.exists(old_cache):
            try:
                os.remove(old_cache)
            except Exception:
                pass

        music_cache = os.path.join(self.cache_dir, "blacksite_dark_stealth.wav")
        custom_wav = os.path.join(os.path.dirname(self.cache_dir), "resources", "custom_music.wav")

        if os.path.exists(custom_wav):
            converted = self._load_and_convert_custom_wav(custom_wav)
            if converted is not None:
                return converted

        if os.path.exists(music_cache):
            try:
                with wave.open(music_cache, "rb") as wf:
                    if wf.getnchannels() == 2 and wf.getsampwidth() == 2 and wf.getframerate() == sr:
                        return wf.readframes(wf.getnframes())
            except Exception:
                pass

        # 12 bars at 80 BPM (3.0s per bar = 36.0 seconds seamless dark ambient loop)
        bar_sec = 3.0
        bars = 12
        total_sec = bars * bar_sec
        n_total = int(sr * total_sec)
        t_all = np.linspace(0.0, total_sec, n_total, endpoint=False, dtype=np.float32)

        left = np.zeros(n_total, dtype=np.float32)
        right = np.zeros(n_total, dtype=np.float32)
        rng = np.random.default_rng(77)

        def midi_hz(m: float) -> float:
            return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

        def lowpass_fir(sig: np.ndarray, width: int) -> np.ndarray:
            k = np.hanning(width).astype(np.float32)
            k /= max(float(np.sum(k)), 1e-6)
            return np.convolve(sig, k, mode="same")

        # Dark C-Phrygian / C-Minor progression (3 bars = 9s per harmonic movement):
        # Cm (C1, G1, C2, Eb2) -> Abmaj7#11 (Ab1, Eb2, G2) -> Fm(add9) (F1, C2, G2, Ab2) -> Db(b5) Phrygian tension!
        sections = [
            (24, [36, 43, 48, 51]),   # Deep C1 sub + C2-G2-C3-Eb3 dark cello drone
            (32, [44, 51, 55, 60]),   # Ab1 sub + Ab2-Eb3-G3-C4 suspended shadow pad
            (29, [41, 48, 53, 56]),   # F1 sub  + F2-C3-F3-Ab3 brooding minor swell
            (25, [37, 44, 49, 55]),   # Db1 Phrygian dark tension resolving seamlessly back to C1!
        ]

        sec_len = int(sr * 9.0)
        t_sec = np.linspace(0.0, 9.0, sec_len, endpoint=False, dtype=np.float32)
        # Smooth raised-cosine crossfade envelope with 1.2s overlap so chords melt into each other
        fade_n = int(sr * 1.2)

        for idx_s, (sub_midi, drone_notes) in enumerate(sections):
            s0 = idx_s * sec_len
            s1 = min(n_total, s0 + sec_len)
            m = s1 - s0

            env = np.ones(m, dtype=np.float32)
            env[:fade_n] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32))
            env[-fade_n:] = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32))

            # 1. Deep Subterranean Reactor Sub-Bass (slow breathing 0.33 Hz pulse, pure low register)
            f_sub = midi_hz(sub_midi)
            sub_breath = 0.72 + 0.28 * np.sin(2.0 * np.pi * (t_sec[:m] / 3.0) - 0.5 * np.pi)
            sub_wave = (
                np.sin(2.0 * np.pi * f_sub * t_sec[:m]) * 0.78
                + np.sin(2.0 * np.pi * (f_sub * 2.0) * t_sec[:m]) * 0.22
            ) * sub_breath * env * 0.30
            left[s0:s1] += sub_wave
            right[s0:s1] += sub_wave

            # 2. Dark Low-Register Cinematic Bow/Pad Swell (heavily low-passed -> velvety & ominous)
            pad_l = np.zeros(m, dtype=np.float32)
            pad_r = np.zeros(m, dtype=np.float32)
            swell = 0.55 + 0.45 * np.sin(np.pi * (t_sec[:m] / 9.0))
            for ni, n_midi in enumerate(drone_notes):
                fn = midi_hz(n_midi)
                # Gentle bowed string-like odd+even harmonic blend before dark low-pass filtering
                wl = np.sin(2.0 * np.pi * (fn * 0.998) * t_sec[:m] + ni) + 0.35 * np.sin(4.0 * np.pi * (fn * 0.996) * t_sec[:m])
                wr = np.sin(2.0 * np.pi * (fn * 1.002) * t_sec[:m] + ni + 0.8) + 0.35 * np.sin(4.0 * np.pi * (fn * 1.004) * t_sec[:m])
                pad_l += wl * (0.28 if ni < 2 else 0.16)
                pad_r += wr * (0.28 if ni < 2 else 0.16)

            pad_l = lowpass_fir(pad_l, 45) * swell * env * 0.24
            pad_r = lowpass_fir(pad_r, 45) * swell * env * 0.24
            left[s0:s1] += pad_l
            right[s0:s1] += pad_r

            # Wrap crossfade tail into next section so loop boundary (36s -> 0s) is 100% click-free!
            next_s0 = ((idx_s + 1) % 4) * sec_len
            tail_env = 0.5 - 0.5 * np.cos(np.pi * np.linspace(1.0, 0.0, fade_n, dtype=np.float32))
            tail_t = np.linspace(9.0, 9.0 + 1.2, fade_n, endpoint=False, dtype=np.float32)
            tail_sub = np.sin(2.0 * np.pi * f_sub * tail_t) * tail_env * 0.20
            left[next_s0:next_s0 + fade_n] += tail_sub
            right[next_s0:next_s0 + fade_n] += tail_sub

        # 3. Subterranean Ventilation Air-Pressure Undertone (deep, ultra-filtered dark room tone)
        air_l = lowpass_fir(rng.normal(0.0, 1.0, n_total).astype(np.float32), 140) * 0.09
        air_r = lowpass_fir(rng.normal(0.0, 1.0, n_total).astype(np.float32), 140) * 0.09
        air_mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * t_all / 6.0)
        left += air_l * air_mod
        right += air_r * air_mod

        # 4. Tense Muffled Stealth Heartbeat Pulse (lub-dub every 1.5s = 80 BPM half-time)
        pulse_interval = int(sr * 1.5)
        hit_len = int(sr * 0.24)
        t_hit = np.linspace(0.0, 0.24, hit_len, endpoint=False, dtype=np.float32)
        f_lub = np.linspace(68.0, 33.0, hit_len, dtype=np.float32)
        lub = np.sin(2.0 * np.pi * np.cumsum(f_lub) / sr) * np.exp(-t_hit * 16.0) * np.clip(t_hit / 0.008, 0.0, 1.0)
        f_dub = np.linspace(56.0, 29.0, hit_len, dtype=np.float32)
        dub = np.sin(2.0 * np.pi * np.cumsum(f_dub) / sr) * np.exp(-t_hit * 19.0) * np.clip(t_hit / 0.008, 0.0, 1.0)

        second_offset = int(sr * 0.375)  # Dotted-eighth stealth heartbeat spacing!
        for p_start in range(0, n_total - second_offset - hit_len, pulse_interval):
            left[p_start:p_start + hit_len] += lub * 0.24
            right[p_start:p_start + hit_len] += lub * 0.24
            p2 = p_start + second_offset
            left[p2:p2 + hit_len] += dub * 0.16
            right[p2:p2 + hit_len] += dub * 0.16

        # 5. Distant Muffled Industrial Hull Resonance every 6 seconds (dark cinematic impact)
        boom_len = int(sr * 2.2)
        t_boom = np.linspace(0.0, 2.2, boom_len, endpoint=False, dtype=np.float32)
        boom_noise = lowpass_fir(rng.normal(0.0, 1.0, boom_len).astype(np.float32), 85)
        boom = (boom_noise * 0.7 + np.sin(2.0 * np.pi * 43.65 * t_boom) * 0.3) * np.exp(-t_boom * 2.4) * np.clip(t_boom / 0.04, 0.0, 1.0)
        for b_start in range(int(sr * 3.0), n_total - boom_len, int(sr * 6.0)):
            left[b_start:b_start + boom_len] += boom * 0.18
            right[b_start:b_start + boom_len] += boom * 0.15

        # Smooth master limiting at comfortable dark-ambient background level
        stereo = np.empty((n_total, 2), dtype=np.float32)
        stereo[:, 0] = np.tanh(left * 0.90) * 0.42
        stereo[:, 1] = np.tanh(right * 0.90) * 0.42
        pcm_bytes = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

        try:
            with wave.open(music_cache, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm_bytes)
        except Exception:
            pass
        return pcm_bytes

    def _init_background_music(self):
        """Open a dedicated Win32 waveOut stereo stream with infinite hardware loop."""
        try:
            pcm_bytes = self._compose_stealth_parkour_music()
            self._music_pcm_buf = ctypes.create_string_buffer(pcm_bytes, len(pcm_bytes))

            wfx = _WAVEFORMATEX(
                wFormatTag=1,  # WAVE_FORMAT_PCM
                nChannels=2,
                nSamplesPerSec=self.SAMPLE_RATE,
                nAvgBytesPerSec=self.SAMPLE_RATE * 4,
                nBlockAlign=4,
                wBitsPerSample=16,
                cbSize=0,
            )
            winmm = ctypes.windll.winmm
            rc = winmm.waveOutOpen(ctypes.byref(self._hwave), WAVE_MAPPER, ctypes.byref(wfx), 0, 0, 0)
            if rc != 0:
                return

            self._music_opened = True
            self._music_hdr = _WAVEHDR(
                lpData=ctypes.cast(self._music_pcm_buf, ctypes.c_char_p),
                dwBufferLength=len(pcm_bytes),
                dwBytesRecorded=0,
                dwUser=0,
                dwFlags=WHDR_BEGINLOOP | WHDR_ENDLOOP,
                dwLoops=0xFFFFFFFF,
                lpNext=None,
                reserved=0,
            )
            winmm.waveOutPrepareHeader(self._hwave, ctypes.byref(self._music_hdr), ctypes.sizeof(_WAVEHDR))
            winmm.waveOutWrite(self._hwave, ctypes.byref(self._music_hdr), ctypes.sizeof(_WAVEHDR))
            self._music_playing = True
        except Exception:
            self._music_opened = False

    def toggle_music(self) -> bool:
        """Toggle gameplay background music ON/OFF ([M] key)."""
        if not self._music_opened:
            return False
        winmm = ctypes.windll.winmm
        if self.music_enabled:
            self.music_enabled = False
            winmm.waveOutPause(self._hwave)
        else:
            self.music_enabled = True
            winmm.waveOutRestart(self._hwave)
        return self.music_enabled

    def set_music_paused(self, paused: bool):
        if not self._music_opened or not self.music_enabled:
            return
        winmm = ctypes.windll.winmm
        if paused and self._music_playing:
            winmm.waveOutPause(self._hwave)
            self._music_playing = False
        elif not paused and not self._music_playing:
            winmm.waveOutRestart(self._hwave)
            self._music_playing = True

    def shutdown(self):
        if self._music_opened:
            try:
                winmm = ctypes.windll.winmm
                winmm.waveOutReset(self._hwave)
                if self._music_hdr is not None:
                    winmm.waveOutUnprepareHeader(self._hwave, ctypes.byref(self._music_hdr), ctypes.sizeof(_WAVEHDR))
                winmm.waveOutClose(self._hwave)
            except Exception:
                pass
            self._music_opened = False

    def play(self, name: str):
        if not self.enabled or name not in self.paths:
            return
        priorities = {
            "step": 1,
            "land": 2,
            "jump": 2,
            "slide": 3,
            "wallrun": 3,
            "walljump": 3,
            "mantle": 3,
            "clink": 4,
            "laser": 4,
            "sniper_lock": 6,
            "sniper_shot": 7,
            "takedown": 6,
            "suspicious": 5,
            "door": 6,
            "damage": 7,
            "pickup": 7,
            "alert": 8,
            "victory": 9,
            "gameover": 10,
        }
        prio = priorities.get(name, 2)
        now = time.perf_counter()
        if now - self.last_global < 0.22 and prio < self.last_priority:
            return
        if now - self.last_play.get(name, 0.0) < 0.08:
            return

        self.last_play[name] = now
        self.last_global = now
        self.last_priority = prio
        try:
            winsound.PlaySound(
                self.paths[name],
                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
            )
        except Exception:
            pass
