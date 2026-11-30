"""Tree chopping in a natural Minecraft world.

Same task as the arena (chop/envs/arena.py): same image, diamond axe and +1 reward per log. Actions are
the arena's 11 plus jump and forward_jump (13), since the terrain has hills and ledges;
make_env(jump=False) gives the arena's 11 for models trained before jump was added.
make_env(actions="multi") gives multi-choice actions instead: move, turn, look and (with jump)
jump every step, attack always held (common.MULTI_NVEC_JUMP).
The difference is the world. Instead of a walled superflat arena with 8 placed
oaks, the agent plays in a normal generated world (fixed seed) and spawns in a
forest.

Chopped trees don't grow back in a natural world, so every episode starts at a
new spot. On each reset the env drops the player at random points (first within
HOP_RANGE blocks of the last good spot, since forests are contiguous; later
anywhere within FAR_RANGE) and keeps the first landing that is
  - in an oak/birch forest biome (FOREST_CHECK), and
  - on dirt/grass, i.e. under the trees rather than on top of the canopy
(or, with spawn="wooded", in any biome with trees and not on leaves or logs; with spawn="anywhere",
anywhere on land and not on leaves or logs; see SPAWN_CHECKS).

How: CraftGround runs a reset's extra_commands in no reliable order, so the
search instead sends one command per step (env.add_command) and waits for that
command's reply in the chat before sending the next. The forest check is a
single `execute if ...` command, which replies "Test passed" when it passes
(a failure shows nothing, so a miss is a short timeout).
These setup steps are not part of the episode.

Run tools/check_natural.py to see it working (frames go to check_frames/).
"""

import json
import math
import os
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np

import craftground
from craftground import InitialEnvironmentConfig
from craftground.environment.action_space import ActionSpaceVersion, no_op_v2
from craftground.initial_environment_config import Difficulty, GameMode, WorldType

from chop.envs import minerl
from chop.envs.common import (ACTION_NAMES, ACTION_NAMES_JUMP, AXE, EPISODE_STEPS, IMAGE_HEIGHT, IMAGE_WIDTH,
                              multi_nvec, to_craftground_action, to_craftground_multi)
from chop.paths import ROOT

# --- Experiment settings -----------------------------------------------------

SEED = "20261114"  # fixed so runs are comparable; every instance builds the same world
# A second world that training never uses (evaluate.py --held-out): the agent has never seen
# any of its forests, so its score there shows how well the agent generalises to new terrain.
HELD_OUT_SEED = "20261117"
# Oak and birch forests: minecraft:is_forest minus dark forest and (snowy, spruce) grove.
FOREST_CHECK = ("if biome ~ ~ ~ #minecraft:is_forest "
                "unless biome ~ ~ ~ minecraft:dark_forest unless biome ~ ~ ~ minecraft:grove")
# Spawn rules (make_env(spawn=...)): where a reset may drop the player. Each is a list of
# `execute` conditions; a landing passes if ANY of them passes (all are sent in the same step,
# and only a pass replies, so the list costs one timeout like a single check).
#   forest: oak/birch forest, standing on dirt/grass (everything before 2026-11-18).
#   wooded: any biome with trees, snowy ones included (taiga, snowy taiga, grove, dark forest,
#     jungle, swamps, cherry grove, windswept forest), standing on anything but leaves or logs
#     (snow and stone are fine; leaves would mean the canopy). Not savanna: its acacias are
#     sparse, and with it 4 of 5 world-wide finds were savanna (tools/check_natural.py, 2026-11-18).
#   anywhere: any landing spreadplayers accepts (it already refuses water and lava), in any biome
#     (plains, desert, savanna, mountains... included), standing on anything but leaves or logs.
#     Many such spots have no tree in reach, so an episode can teach searching rather than chopping.
NOT_CANOPY = "unless block ~ ~-1 ~ #minecraft:leaves unless block ~ ~-1 ~ #minecraft:logs"
WOODED_BIOMES = ["#minecraft:is_forest", "#minecraft:is_taiga", "#minecraft:is_jungle",
                 "minecraft:windswept_forest", "minecraft:swamp", "minecraft:mangrove_swamp",
                 "minecraft:cherry_grove"]
SPAWN_CHECKS = {
    "forest": [f"if block ~ ~-1 ~ #minecraft:dirt {FOREST_CHECK}"],
    "wooded": [f"if biome ~ ~ ~ {b} {NOT_CANOPY}" for b in WOODED_BIOMES],
    "anywhere": [NOT_CANOPY],
}
SPAWNS = tuple(SPAWN_CHECKS)
LOG_KEYS = ["oak_log", "birch_log", "spruce_log", "dark_oak_log",
            "jungle_log", "acacia_log", "mangrove_log", "cherry_log"]
REWARD = "+1 per log chopped (any wood type)"
# "Stuck": the player's horizontal position moved less than STUCK_DISTANCE blocks over the last
# STUCK_WINDOW ticks, and no log was chopped in that time (chopping excuses standing still). Typical
# case: jumping at a wall too high to climb. Every episode counts its stuck ticks (info["stuck_ticks"],
# saved per episode by evaluate.py); with stuck_penalty > 0 each stuck tick also costs that much reward.
# Turning on the spot for 2 s without chopping counts as stuck too.
STUCK_WINDOW = 40      # ticks = 2 s
STUCK_DISTANCE = 1.0   # blocks
# Hard-spawn replay (replay > 0, from 2026-11-24): a simple form of prioritized level replay. A
# training episode that chops fewer than REPLAY_LOGS logs saves its spawn (position and facing);
# with probability `replay` a reset drops the player back at one of the saved spawns instead of
# searching. A spawn leaves the list once the agent chops REPLAY_LOGS there, or after REPLAY_MAX_TRIES
# replays (spots no agent can solve, like a ravine floor, shouldn't take over training). Spawns
# within REPLAY_EXCLUDE_RADIUS blocks of any evaluation spot in the training world are never saved.
# Chopped trees don't grow back, but a spawn is only saved when few logs were chopped there.
# Each instance keeps its own list.
REPLAY_LOGS = 20             # ~18% of training episodes of Impala BC->PPO + CG 4.5M score below this
REPLAY_MAX_TRIES = 3
REPLAY_BUFFER = 200          # saved spawns per instance; the oldest go first
REPLAY_EXCLUDE_RADIUS = 32   # blocks

HOP_RANGE = 150       # first landings: within this many blocks of the last good spot
HOP_TRIES = 12        # landings near the last spot before searching the whole world
# Wooded spawns pass the first hop almost every time, so without a limit an instance stays in one
# region (12 resets in a row in one savanna, tools/check_natural.py, 2026-11-18). After this many
# episodes near one far-found spot, the next reset searches the whole world. Forest spawns keep
# hopping without a limit (unchanged, so runs before 2026-11-18 stay comparable).
MAX_HOP_EPISODES = {"forest": None, "wooded": 4, "anywhere": 4}
FAR_RANGE = 25_000    # then: anywhere in this square around 0, 0
MAX_TRIES = 60
REPLY_TIMEOUT_S = 60.0  # wall-clock wait for one command's reply (new terrain is slow)
# The forest check only replies when it passes, so a miss is a timeout. A pass has always
# replied within 0.31 s, teleport included (results/benchmark_resets.csv), so this leaves
# 2x margin; a pass that came later would only cost one extra try.
CHECK_TIMEOUT_S = 0.75
# After the teleport, idle until the view stops changing: chunks appear a few at a time
# (in wall-clock time, not ticks), so "drawn" = no new terrain for RENDER_STABLE_S.
RENDER_STABLE_S = 1.5
RENDER_MIN_S = 0.5
RENDER_MAX_S = 15.0
RENDER_TOLERANCE = 0.005  # change in non-sky fraction that counts as "still drawing"
MIN_GROUND = 0.15         # and at least this much of the view must be terrain (not just sky)
DEBUG = False
# Fixed evaluation spots (make_eval_spots.py): the same forest spots for every model, so
# evaluations differ by the agent, not by which forests it happened to land in.
EVAL_SPOTS = ROOT / "results" / "eval_spots_natural.json"


def _eval_spot_xz(seed: str = SEED) -> list[tuple[float, float]]:
    """(x, z) of every evaluation spot made in this world, from every results/eval_spots_natural*.json."""
    xz = []
    for path in sorted((ROOT / "results").glob("eval_spots_natural*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if str(data.get("world_seed")) == str(seed):
            xz += [(s["x"], s["z"]) for s in data["spots"]]
    return xz


def eval_spots_path(seed: str = SEED) -> Path:
    """Each world has its own spot file: EVAL_SPOTS for the training world,
    eval_spots_natural_seed<seed>.json for any other."""
    return EVAL_SPOTS if seed == SEED else EVAL_SPOTS.with_name(f"eval_spots_natural_seed{seed}.json")

# Memory: Java grows Minecraft's heap towards its limit as episodes hop to new forests, so with
# CraftGround's defaults (3G heap, render distance 6) 4 instances outgrew this 32 GB machine
# about 15-20 minutes into a run, twice. Each instance uses ~1.5 GB on top of the heap (code,
# graphics, Gradle launcher processes), so a 2G heap caps it at ~3.3-3.7 GB.
# tools/memtest.py, 20 min, 4 instances (results/memtest.csv): 3G -> 12.3 GB, 2G -> 12.0 GB and still
# levelling off, no slowdown or crash. Both at render distance 4 (less terrain per spot; 2G at 6
# is untested). Changed 2026-11-15; earlier runs used 6 / 3G (see each run's config.json).
RENDER_DISTANCE = 4   # chunks drawn around the player (CraftGround's default: 6)
JVM_MAX_MEMORY = "2G"  # Minecraft's Java heap limit, -Xmx (CraftGround's default: 3G)

NOOP = to_craftground_action(0)
NOOP_V2 = no_op_v2()  # the same, in the V2 format multi actions use


def _setup_commands() -> list[str]:
    """Order-independent world rules, run on every reset."""
    return [
        "gamerule doMobSpawning false",
        "gamerule doDaylightCycle false",
        "gamerule doWeatherCycle false",
        "time set noon",
        "weather clear",
        "kill @e[type=item]",
        # Falls never hurt (hills and ledges), but lava, fire and drowning do, and dying ends the
        # episode, so the agent can learn to avoid them. Before 2026-11-16 the player had
        # Resistance 255 instead, which blocked all damage; clear it in case a saved world kept it.
        "gamerule fallDamage false",
        "effect clear @p minecraft:resistance",
    ]


def ground_y(y: float) -> int:
    """The ground surface a recorded height belongs to. Right after a landing the client lets the
    player sink a little (y=63.85 on ground at 64), so most saved spots are a fraction of a block
    low; teleporting there puts the feet inside the top block, the player drops through it and
    suffocates. Forest spots stand on dirt/grass (full blocks), so the surface is y rounded up."""
    return math.ceil(y - 1e-3)


def _ground_fraction(image: np.ndarray) -> float:
    """Fraction of pixels that aren't sky (sky = bright and clearly blue)."""
    img = np.asarray(image, dtype=np.int16)
    r, b = img[..., 0], img[..., 2]
    sky = (b > 200) & (b - r > 40)
    return 1.0 - float(sky.mean())


class NaturalChopTreesEnv(gym.Wrapper):
    """Gymnasium env: image in, action out, +1 reward per log chopped."""

    def __init__(self, port: int = 8023, verbose: bool = False, env_path: Optional[str] = None,
                 jump: bool = True, render_distance: int = RENDER_DISTANCE,
                 jvm_max_memory: str = JVM_MAX_MEMORY, spots: Optional[list[dict]] = None,
                 seed: str = SEED, actions: str = "single", spawn: str = "forest",
                 axe: Optional[str] = None, episode_ticks: int = EPISODE_STEPS, log_cap: Optional[int] = None,
                 tick_frames: bool = False, stuck_penalty: float = 0.0, render_wait: bool = True,
                 minerl_ticks: int = minerl.FRAME_SKIP, replay: float = 0.0, render_scale: int = 1):
        """jump: offer the 13 actions with jump / forward_jump (default) instead of the arena's 11.
        Hills and 1-block ledges are common here; without jump the agent can only walk around them.
        Use jump=False to run models trained before jump was added (2026-11-15).
        actions: "single" = one action per step (as above); "multi" = (move, turn, look, jump)
        every step with attack held, or (move, turn, look) with jump=False.
        spots: play these spots ({x, y, z, yaw}) in order, one per reset, instead of searching
        (evaluate.py's fixed evaluation set); once they run out, resets search as usual.
        seed: the world to generate. Training always uses SEED; HELD_OUT_SEED is for evaluation.
        spawn: where resets search for a spot, "forest" (default), "wooded" or "anywhere" (see SPAWN_CHECKS).
        actions="minerl": the MineRL project's view and actions (chop/envs/minerl.py), 4 ticks per step
        with the turn split over them, so MineRL-trained models run unchanged (jump is ignored: its
        move choice has forward+jump).
        axe: the item the player holds (default: the one-hit AXE, or an iron axe with actions="minerl").
        episode_ticks: game ticks per episode (MineRL's own evaluation ran 4000).
        log_cap: end the episode once this many logs are chopped (MineRL's: 64). Default: no cap.
        tick_frames: also return every tick's frame, not just the last one, as info["tick_frames"]:
        a list of (image, logs chopped so far) per tick, so videos can play at 20 fps (evaluate.py).
        stuck_penalty: reward taken off per stuck tick (see STUCK_WINDOW). Default 0: stuck ticks are
        only counted.
        render_wait: after the teleport, idle until the terrain has finished drawing (RENDER_STABLE_S).
        False starts the episode at once, terrain still appearing (evaluate.py --no-render-wait, a test
        of whether the wait matters).
        minerl_ticks: actions="minerl" only, game ticks per decision (default MineRL's FRAME_SKIP = 4).
        Every tick turns YAW_DEGREES / FRAME_SKIP whatever this is, so the turning speed per tick stays
        MineRL's: with 1, a "yaw +40" decision turns 10 degrees and lasts one tick.
        replay: probability that a reset replays a saved hard spawn (see REPLAY_LOGS). Default 0: never.
        Not with fixed spots (evaluation).
        render_scale: actions="minerl" only, draw Minecraft at this many times RENDER_RES (4 = 1280x720)
        for display videos (tools/record_hd.py). The network still gets the same 64x64 view, shrunk
        from the bigger frame; last_pov holds the big one."""
        if actions not in ("single", "multi", "minerl"):
            raise ValueError(f"actions must be 'single', 'multi' or 'minerl', not {actions!r}")
        if spawn not in SPAWN_CHECKS:
            raise ValueError(f"spawn must be one of {SPAWNS}, not {spawn!r}")
        self.spawn = spawn
        self.world_seed = seed
        self.multi = actions == "multi"
        self.minerl = actions == "minerl"
        self.action_names = ACTION_NAMES_JUMP if jump else ACTION_NAMES
        if minerl_ticks < 1:
            raise ValueError(f"minerl_ticks must be at least 1, not {minerl_ticks}")
        self.ticks_per_step = minerl_ticks if self.minerl else 1
        self.tick_frames = tick_frames
        self.episode_ticks = episode_ticks
        self.log_cap = log_cap
        self.stuck_penalty = stuck_penalty
        self.render_wait = render_wait
        self.axe = axe or (minerl.IRON_AXE if self.minerl else AXE)
        # Multi / MineRL actions turn by exact degrees, which needs CraftGround's V2 action format.
        self.v2 = self.multi or self.minerl
        self._noop = NOOP_V2 if self.v2 else NOOP
        # CraftGround's build.gradle reads this when it launches Minecraft (-Xmx).
        os.environ["CRAFTGROUND_JVM_MAX_MEMORY"] = jvm_max_memory
        if render_scale != 1 and not self.minerl:
            raise ValueError("render_scale is for actions='minerl' only")
        width, height = ((minerl.RENDER_RES[0] * render_scale, minerl.RENDER_RES[1] * render_scale)
                         if self.minerl else (IMAGE_WIDTH, IMAGE_HEIGHT))
        config = InitialEnvironmentConfig(
            image_width=width,
            image_height=height,
            world_type=WorldType.DEFAULT,
            seed=seed,
            gamemode=GameMode.SURVIVAL,
            difficulty=Difficulty.PEACEFUL,
            generate_structures=False,
            hud_hidden=not self.minerl,  # MineRL shows the hand; process_pov crops the hotbar off
            render_distance=render_distance,
            simulation_distance=render_distance,
            mined_stat_keys=LOG_KEYS,
            initial_extra_commands=_setup_commands(),
        )
        version = ActionSpaceVersion.V2_MINERL_HUMAN if self.v2 else ActionSpaceVersion.V1_MINEDOJO
        super().__init__(craftground.make(initial_env_config=config, port=port, verbose=verbose, env_path=env_path,
                                          action_space_version=version))

        if self.minerl:
            self.action_space = gym.spaces.MultiDiscrete(minerl.NVEC)
        elif self.multi:
            self.action_space = gym.spaces.MultiDiscrete(multi_nvec(jump))
        else:
            self.action_space = gym.spaces.Discrete(len(self.action_names))
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=minerl.OBS_SHAPE if self.minerl else (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            dtype=np.uint8
        )
        self.last_pov: Optional[np.ndarray] = None  # the full frame Minecraft drew last
        self._recipes_unlocked = False
        self._rng = random.Random()
        self._anchor: Optional[tuple[int, int]] = None  # last good spot
        self._hop_episodes = 0  # episodes since the last world-wide search found a spot
        self._ticks = 0
        self._logs_at_start = 0
        self._logs_chopped = 0
        self._positions: deque = deque(maxlen=STUCK_WINDOW + 1)  # (x, z) of the last ticks
        self._last_log_tick = 0
        self._stuck_ticks = 0
        self.spot: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.found = False  # whether the last reset found a forest spot
        self._spots = list(spots or [])
        self.spot_index: Optional[int] = None  # which fixed spot the current episode plays
        if not 0.0 <= replay <= 1.0:
            raise ValueError(f"replay must be a probability, not {replay}")
        if replay and spots:
            raise ValueError("replay is for training; fixed spots (evaluation) play every spot as given")
        self.replay = replay
        self._replay_spawns: deque = deque(maxlen=REPLAY_BUFFER)  # {x, y, z, yaw, tries}
        self._replaying: Optional[dict] = None  # the saved spawn this episode replays
        self._spawn: Optional[dict] = None  # this episode's spawn, {x, y, z, yaw}
        self._episode_recorded = False
        self._no_replay_xz = _eval_spot_xz(seed) if replay else []

    # --- running commands one at a time ---------------------------------------

    def _command(self, command: str | list[str], replies: tuple[str, ...], timeout: float = REPLY_TIMEOUT_S,
                 quiet: bool = False):
        """Send one command (or several in the same step) and idle until a chat line containing
        one of `replies` arrives. Returns (obs, matching chat line or None on timeout)."""
        self.env.unwrapped.add_commands([command] if isinstance(command, str) else command)
        deadline = time.monotonic() + timeout
        while True:
            obs, _, _, _, _ = self.env.step(self._noop)
            for m in obs["full"].chat_messages:
                if any(r in m.message for r in replies):
                    return obs, m.message
            if time.monotonic() > deadline:
                if not quiet:
                    print(f"[natural] no reply to: {command}")
                return obs, None

    def _try_spot(self, x: int, z: int, r: int):
        """Drop the player somewhere within r blocks of (x, z); return (obs, passes the spawn rule)."""
        obs, reply = self._command(f"spreadplayers {x} {z} 0 {r} false @p",
                                   ("Spread", "Could not spread", "Unable", "Invalid", "rror"))
        if reply is None or "Spread" not in reply:
            return obs, False
        obs, reply = self._command(
            [f"execute as @p at @s {check}" for check in SPAWN_CHECKS[self.spawn]],
            ("Test passed",), timeout=CHECK_TIMEOUT_S, quiet=True)
        return obs, reply is not None and "Test passed" in reply

    def find_far_spot(self) -> Optional[dict]:
        """One try at a forest spot anywhere in the world (the same test resets use). Returns
        {x, y, z} where the player now stands, or None if this landing wasn't a forest."""
        obs, ok = self._try_spot(0, 0, FAR_RANGE)
        if not ok:
            return None
        f = obs["full"]
        return {"x": round(f.x, 2), "y": ground_y(f.y), "z": round(f.z, 2)}

    def _wait_for_render(self, obs):
        """Idle until the new terrain has finished drawing (see RENDER_STABLE_S)."""
        start = last_change = time.monotonic()
        last = _ground_fraction(obs["pov"])
        while True:
            obs, _, _, _, _ = self.env.step(self._noop)
            now = time.monotonic()
            frac = _ground_fraction(obs["pov"])
            if abs(frac - last) > RENDER_TOLERANCE:
                last, last_change = frac, now
            if (now - start >= RENDER_MIN_S and now - last_change >= RENDER_STABLE_S
                    and frac >= MIN_GROUND):
                return obs
            if now - start >= RENDER_MAX_S:
                if DEBUG:
                    print("[natural] terrain still changing after "
                          f"{RENDER_MAX_S:.0f}s; starting anyway")
                return obs

    # --- gym API ---------------------------------------------------------------

    @staticmethod
    def _logs_mined_total(obs) -> int:
        stats = obs["full"].mined_statistics
        return sum(stats.get(key, 0) for key in LOG_KEYS)

    def _image(self, obs) -> np.ndarray:
        self.last_pov = np.asarray(obs["pov"])
        return minerl.process_pov(self.last_pov) if self.minerl else np.ascontiguousarray(self.last_pov)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        start = time.perf_counter()
        if seed is not None:
            self._rng.seed(seed)
        obs, _ = self.env.reset(seed=seed)
        t_base = time.perf_counter()

        self.found = False
        near_tries = far_tries = 0
        self.spot_index = None
        fixed = self._spots.pop(0) if self._spots else None
        self._replaying = None
        if fixed is None and self._replay_spawns and self._rng.random() < self.replay:
            self._replaying = self._rng.choice(self._replay_spawns)
            fixed = self._replaying  # teleported to like a fixed spot; the search's anchor stays as it was
            print(f"[natural] replaying a hard spawn at ({fixed['x']:.0f}, {fixed['z']:.0f}), "
                  f"try {fixed['tries'] + 1} ({len(self._replay_spawns)} saved)")
        max_hops = MAX_HOP_EPISODES[self.spawn]
        if max_hops is not None and self._hop_episodes >= max_hops:
            self._anchor = None  # time for a new region
        if fixed is not None:
            # A fixed evaluation spot (or a replayed spawn): teleport there (same seed, so same
            # terrain) and skip the search.
            self.spot_index = fixed.get("index")
            obs, reply = self._command(f"tp @p {fixed['x']} {ground_y(fixed['y'])} {fixed['z']} {fixed['yaw']} 0",
                                       ("Teleported",))
            self.found = reply is not None
        for attempt in range(0 if fixed is not None else MAX_TRIES):
            if self._anchor is not None and attempt < HOP_TRIES:
                near_tries += 1
                obs, self.found = self._try_spot(*self._anchor, HOP_RANGE)
            else:
                far_tries += 1
                obs, self.found = self._try_spot(0, 0, FAR_RANGE)
            if DEBUG:
                f = obs["full"]
                print(f"[natural] try {attempt}: forest={self.found} at ({f.x:.0f}, {f.y:.0f}, {f.z:.0f})")
            if self.found:
                break
        else:
            if fixed is None:
                print(f"[natural] no forest spot found in {MAX_TRIES} tries; playing anyway")

        t_search = time.perf_counter()
        yaw = fixed["yaw"] if fixed is not None else self._rng.choice(range(-180, 180, 15))
        obs, _ = self._command(f"execute as @p at @s run tp @s ~ ~ ~ {yaw} 0", ("Teleported",))
        obs, _ = self._command("clear @p", ("Removed", "No items"))
        obs, _ = self._command(f"item replace entity @p weapon.mainhand with {self.axe}", ("Replaced",))
        if self.minerl and not self._recipes_unlocked:
            obs = minerl.unlock_all_recipes(self.env.unwrapped, self._noop)  # no toasts (MineRL had none)
            self._recipes_unlocked = True
        t_setup = time.perf_counter()
        if self.render_wait:
            obs = self._wait_for_render(obs)
        t_render = time.perf_counter()

        full = obs["full"]
        self.spot = (full.x, full.y, full.z)
        self._spawn = {"x": round(full.x, 2), "y": ground_y(full.y), "z": round(full.z, 2), "yaw": yaw}
        self._episode_recorded = False
        if self.found and fixed is None:
            self._anchor = (int(full.x), int(full.z))
            self._hop_episodes = 0 if far_tries else self._hop_episodes + 1
        self._ticks = 0
        # Minecraft stats never reset, so count logs relative to the episode start.
        self._logs_at_start = self._logs_mined_total(obs)
        self._logs_chopped = 0
        self._positions.clear()
        self._last_log_tick = 0
        self._stuck_ticks = 0
        # Where the reset's time went (benchmark.py logs these per reset).
        timing = {
            "reset_seconds": time.perf_counter() - start,
            "base_reset_s": t_base - start,       # CraftGround's own reset
            "search_s": t_search - t_base,        # spreadplayers + forest checks
            "setup_s": t_setup - t_search,        # turn, clear inventory, give axe
            "render_s": t_render - t_setup,       # waiting for terrain to draw
            "near_tries": near_tries,
            "far_tries": far_tries,
            "found": self.found,
            "spot_index": self.spot_index,
            "replay": int(self._replaying is not None),
        }
        return self._image(obs), {"logs_chopped": 0, **timing}

    def _game_action(self, action):
        if self.minerl:
            # Always split over FRAME_SKIP: the turn per tick stays MineRL's with fewer ticks per decision.
            return minerl.tick_action(action, minerl.FRAME_SKIP)
        return to_craftground_multi(action) if self.multi else to_craftground_action(int(action))

    def _stuck_now(self, obs) -> bool:
        """Record this tick's position; True if the player is stuck (see STUCK_WINDOW)."""
        f = obs["full"]
        self._positions.append((f.x, f.z))
        if len(self._positions) <= STUCK_WINDOW or self._ticks - self._last_log_tick < STUCK_WINDOW:
            return False
        (x0, z0), (x1, z1) = self._positions[0], self._positions[-1]
        return math.hypot(x1 - x0, z1 - z0) < STUCK_DISTANCE

    def _record_spawn(self):
        """At an episode's end (replay only): update the replay list with how this spawn went."""
        if self._episode_recorded:
            return
        self._episode_recorded = True
        hard = self._logs_chopped < REPLAY_LOGS
        if self._replaying is not None:
            self._replaying["tries"] += 1
            if (not hard or self._replaying["tries"] >= REPLAY_MAX_TRIES) and self._replaying in self._replay_spawns:
                self._replay_spawns.remove(self._replaying)
        elif hard and self.found and self._spawn is not None and not any(
                math.hypot(self._spawn["x"] - x, self._spawn["z"] - z) < REPLAY_EXCLUDE_RADIUS
                for x, z in self._no_replay_xz):
            self._replay_spawns.append({**self._spawn, "tries": 0})

    def step(self, action):
        # One tick per step, except MineRL actions: minerl_ticks ticks (default 4), logs added up over them.
        reward = 0.0
        terminated = False
        act = self._game_action(action)
        frames = []
        for _ in range(self.ticks_per_step):
            obs, _, _, _, _ = self.env.step(dict(act) if self.v2 else list(act))
            self._ticks += 1
            logs_now = self._logs_mined_total(obs) - self._logs_at_start
            if logs_now > self._logs_chopped:
                self._last_log_tick = self._ticks
            reward += float(logs_now - self._logs_chopped)
            self._logs_chopped = logs_now
            if self._stuck_now(obs):
                self._stuck_ticks += 1
                reward -= self.stuck_penalty
            if self.tick_frames:
                frames.append((self._image(obs), logs_now))
            terminated = bool(obs["full"].is_dead)
            capped = self.log_cap is not None and self._logs_chopped >= self.log_cap
            if terminated or capped or self._ticks >= self.episode_ticks:
                break

        truncated = self._ticks >= self.episode_ticks or capped
        if (terminated or truncated) and self.replay:
            self._record_spawn()
        info: dict[str, Any] = {"logs_chopped": self._logs_chopped, "stuck_ticks": self._stuck_ticks,
                                "replay": int(self._replaying is not None)}
        if self.tick_frames:
            info["tick_frames"] = frames
            return frames[-1][0], reward, terminated, truncated, info
        return self._image(obs), reward, terminated, truncated, info


def make_env(port: int = 8023, verbose: bool = False, env_path: Optional[str] = None,
             jump: bool = True, render_distance: int = RENDER_DISTANCE,
             jvm_max_memory: str = JVM_MAX_MEMORY, spots: Optional[list[dict]] = None,
             seed: str = SEED, actions: str = "single", spawn: str = "forest",
             axe: Optional[str] = None, episode_ticks: int = EPISODE_STEPS,
             log_cap: Optional[int] = None, tick_frames: bool = False,
             stuck_penalty: float = 0.0, render_wait: bool = True,
             minerl_ticks: int = minerl.FRAME_SKIP, replay: float = 0.0,
             render_scale: int = 1) -> NaturalChopTreesEnv:
    """env_path: game folder to run from (chop.infra.instances.env_path_for(port)); None = CraftGround's shared one.
    jump: 13 actions with jump (default) or the arena's 11 (for older models).
    actions: "single" or "multi" (see NaturalChopTreesEnv).
    spots: fixed spots to play in order (see load_eval_spots).
    seed: world seed (SEED for training; HELD_OUT_SEED for the held-out evaluation).
    spawn: "forest" (default), "wooded" or "anywhere" (see SPAWN_CHECKS).
    actions="minerl", axe, episode_ticks, log_cap, tick_frames, stuck_penalty, render_wait, minerl_ticks,
    replay, render_scale: see NaturalChopTreesEnv."""
    return NaturalChopTreesEnv(port=port, verbose=verbose, env_path=env_path, jump=jump,
                               render_distance=render_distance, jvm_max_memory=jvm_max_memory, spots=spots,
                               seed=seed, actions=actions, spawn=spawn, axe=axe, episode_ticks=episode_ticks,
                               log_cap=log_cap, tick_frames=tick_frames, stuck_penalty=stuck_penalty,
                               render_wait=render_wait, minerl_ticks=minerl_ticks, replay=replay,
                               render_scale=render_scale)


def load_eval_spots(path: Path = EVAL_SPOTS, seed: Optional[str] = None) -> list[dict]:
    """The fixed evaluation spots, each tagged with its "index" in the file. With seed, refuses a
    file made in a different world: its coordinates would land somewhere else entirely."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if seed is not None and str(data.get("world_seed")) != str(seed):
        raise ValueError(f"{path} was made in world {data.get('world_seed')}, not {seed}")
    return [{**s, "index": i} for i, s in enumerate(data["spots"])]
