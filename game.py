"""Single-kart SuperTuxKart session with tick-aligned AI controls and camera frames."""
import atexit
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("XDG_CACHE_HOME", str(Path(__file__).resolve().parent / ".assets"))
import pystk2 as stk

ACTION_FIELDS = ("steer", "acceleration", "brake", "drift", "nitro", "fire", "rescue")
PHYSICS_HZ = 120
TICKS_PER_DECISION = 12
_graphics_size = None


def init_graphics(width, height):
    global _graphics_size
    if _graphics_size is None:
        config = stk.GraphicsConfig.ld()
        config.screen_width, config.screen_height = width, height
        config.display = False
        stk.init(config)
        _graphics_size = (width, height)
        atexit.register(stk.clean)
    if _graphics_size != (width, height):
        raise ValueError("Use one render resolution per process")


def action_object(values):
    values = np.asarray(values)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("expected seven finite control values")
    result = stk.Action()
    result.steer = float(np.clip(values[0], -1, 1))
    result.acceleration = float(np.clip(values[1], 0, 1))
    for key, val in zip(ACTION_FIELDS[2:], values[2:]):
        setattr(result, key, bool(val >= .5))
    return result


class KartGame:
    def __init__(self, track="lighthouse", seed=0, ai=True, width=96, height=96,
                 difficulty=1, start_offset_m=0., start_yaw_deg=0., cpu_opponent=False):
        self.cpu_opponent = cpu_opponent
        self.track, self.seed, self.ai = track, seed, ai
        self.width, self.height, self.difficulty = width, height, difficulty
        self.start_offset_m, self.start_yaw_deg = start_offset_m, start_yaw_deg
        self.race = None

    def __enter__(self):
        init_graphics(self.width, self.height)
        cfg = stk.RaceConfig(track=self.track, num_kart=1 + int(self.cpu_opponent))
        cfg.step_size = 1 / PHYSICS_HZ
        cfg.laps, cfg.seed, cfg.difficulty = 1, self.seed, self.difficulty
        player = cfg.players[0]
        player.controller = (stk.PlayerConfig.Controller.AI_CONTROL if self.ai
                             else stk.PlayerConfig.Controller.PLAYER_CONTROL)
        player.camera_mode = stk.PlayerConfig.CameraMode.ON
        if self.cpu_opponent:
            cfg.players.append(stk.PlayerConfig(kart="tux", controller=stk.PlayerConfig.Controller.AI_CONTROL,
                                               camera_mode=stk.PlayerConfig.CameraMode.OFF))
        self.race = stk.Race(cfg)
        self.race.start()
        self.state = stk.WorldState()
        track = stk.Track()
        track.update()
        self.length = float(track.length)
        ready = (stk.WorldState.Phase.GO_PHASE, stk.WorldState.Phase.MUSIC_PHASE,
                 stk.WorldState.Phase.RACE_PHASE)
        for _ in range(1800):
            self.race.step()
            self.state.update()
            if self.state.phase in ready:
                break
        else:
            self.__exit__(None, None, None)
            raise RuntimeError("race never reached the start signal")
        kart = self.state.players[0].kart
        if self.start_offset_m or self.start_yaw_deg:
            location = np.array(kart.location, dtype=np.float64)
            front = np.asarray(kart.front) - location
            heading = np.arctan2(front[0], front[2])
            right = np.array([np.cos(heading), 0., -np.sin(heading)])
            heading += np.deg2rad(self.start_yaw_deg)
            rotation = [0., np.sin(.5 * heading), 0., np.cos(.5 * heading)]
            self.state.set_kart_location(kart.id, location + self.start_offset_m * right,
                                         rotation, 0.)
            # Refresh the native camera before taking the first training observation.
            self.race.step()
            self.state.update()
            kart = self.state.players[0].kart
        self.previous_distance = float(kart.distance_down_track)
        self.progress = 0.
        self.finished = False
        self.tick = 0
        self.last_tick_actions = []
        return self

    def displace(self, offset_m, yaw_deg):
        """Start a new camera segment at a small lateral and heading error."""
        kart = self.state.players[0].kart
        position = np.array(kart.location, dtype=np.float64)
        front = np.asarray(kart.front) - position
        heading = np.arctan2(front[0], front[2])
        right = np.array([np.cos(heading), 0., -np.sin(heading)])
        # The state exposes inverse rotation in wxyz; the setter takes world xyzw.
        w, ix, iy, iz = kart.rotation
        x, y, z = -ix, -iy, -iz
        sin, cos = np.sin(np.deg2rad(yaw_deg / 2)), np.cos(np.deg2rad(yaw_deg / 2))
        rotation = [cos*x + sin*z, cos*y + sin*w, cos*z - sin*x, cos*w - sin*y]
        self.state.set_kart_location(kart.id, position + offset_m * right, rotation,
                                     max(0., float(kart.speed)))
        self.race.step()
        self.state.update()
        kart = self.state.players[0].kart
        self.update_progress(float(kart.distance_down_track))
        self.finished = bool(kart.has_finished_race)
        self.tick += 1
        return self.observe()

    def update_progress(self, distance):
        delta = distance - self.previous_distance
        if delta < -self.length / 2:
            delta += self.length
        elif delta > self.length / 2:
            delta -= self.length
        self.progress += delta
        self.previous_distance = distance

    def observe(self):
        kart = self.state.players[0].kart
        buffers = self.race.render_data[0]
        duel = {}
        if self.cpu_opponent:
            opponent, = [k for k in self.state.karts if k.id != kart.id]
            duel = dict(position=int(kart.position), player_finished=bool(kart.has_finished_race),
                        opponent_progress_m=float(opponent.overall_distance), opponent_finished=bool(opponent.has_finished_race))
        return dict(**duel, rgb=np.array(buffers.image, dtype=np.uint8, copy=True),
                    depth=np.array(buffers.depth, dtype=np.float32, copy=True),
                    progress_m=self.progress, track_length_m=self.length,
                    finished=self.finished, on_road=bool(kart.is_on_road),
                    speed_mps=float(kart.speed), game_time=float(self.state.time),
                    tick=self.tick, aux_ticks=int(self.state.aux_ticks),
                    lap=int(kart.finished_laps))

    def step(self, action=None):
        if self.finished:
            raise RuntimeError("race has finished")
        if self.ai != (action is None):
            raise ValueError("AI sessions take no action and player sessions require one")
        command = None if self.ai else action_object(action)
        labels = []
        for _ in range(TICKS_PER_DECISION):
            alive = self.race.step() if command is None else self.race.step(command)
            control = self.race.get_kart_action(0)
            labels.append([getattr(control, key) for key in ACTION_FIELDS])
            self.tick += 1
            self.state.update()
            kart = self.state.players[0].kart
            self.update_progress(float(kart.distance_down_track))
            self.finished = bool(kart.has_finished_race or not alive)
            if self.finished:
                break
        self.last_tick_actions = np.array(labels, dtype=np.float32)
        return self.observe()

    def __exit__(self, exc_type, exc, tb):
        if self.race is not None:
            self.race.stop()
            self.race = None
