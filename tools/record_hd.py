"""Record display-quality videos of a MineRL-mode model in the natural world.

evaluate.py's videos show what the network sees: the 64x64 view, enlarged. This draws Minecraft at
render_scale x 320x180 (default 4 = 1280x720) and records that full frame, HUD and all, while the
network still gets the same 64x64 view shrunk from it. Plays the given evaluation spots a few times
each, streams every episode straight to an MP4, and keeps the --keep best.

    run.bat tools/record_hd.py runs/minerl_finetuned/<run>/model.zip --spot 33 66 63 --tries 3

Videos go to <run>/videos/natural/<time>_hd/. Scores here are not evaluation results (a few
hand-picked spots), so nothing is written to results/.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

import _bootstrap  # noqa: F401  (makes the chop package importable from tools/)
from chop.envs import minerl
from chop.envs import natural as natural_env
from chop.envs.common import AXE
from chop.infra.instances import kill_instance_processes
from chop.infra.vec import clear_stale_loom_locks, game_folder
from chop.reports.agents import minerl_ticks

GAME_FPS = 20


def font(size: int):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def overlay(pov: np.ndarray, logs: int, seconds: float, fnt) -> np.ndarray:
    """A small 'logs N' badge and the episode clock in the top-left corner."""
    img = Image.fromarray(np.ascontiguousarray(pov)).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    text = f"Logs: {logs}    {seconds:4.1f}s"
    pad = fnt.size // 3
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=fnt)
    draw.rounded_rectangle([pad, pad, pad * 3 + x1 - x0, pad * 3 + y1 - y0], radius=pad, fill=(0, 0, 0, 150))
    draw.text((pad * 2 - x0, pad * 2 - y0), text, font=fnt, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(img, layer).convert("RGB"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a MineRL-mode model .zip")
    p.add_argument("--spots", type=Path, default=natural_env.EVAL_SPOTS.with_name("eval_spots_natural_wooded.json"),
                   help="evaluation spots file (default: every biome with trees)")
    p.add_argument("--spot", type=int, nargs="+", required=True, help="spot numbers (0-based) to play")
    p.add_argument("--tries", type=int, default=3, help="episodes per spot (default 3)")
    p.add_argument("--keep", type=int, default=3, help="videos to keep, most logs first (default 3; 0 = all)")
    p.add_argument("--scale", type=int, default=4, help="times 320x180 to draw at (default 4 = 1280x720)")
    p.add_argument("--axe", choices=["instant", "iron"], default="instant", help="held axe (default the one-hit one)")
    p.add_argument("--crf", type=int, default=18, help="x264 quality, lower = better (default 18)")
    p.add_argument("--port", type=int, default=8023)
    args = p.parse_args()

    minerl.register_networks()
    model = PPO.load(args.model, device="cpu")
    if not minerl.is_minerl_model(model):
        sys.exit("record_hd.py is for MineRL-mode models (it relies on their 320x180 -> 64x64 view)")
    ticks = minerl_ticks(args.model)
    all_spots = natural_env.load_eval_spots(args.spots, seed=natural_env.SEED)
    plays = [all_spots[s] for s in args.spot for _ in range(args.tries)]

    run_dir = Path(args.model).parent
    run_dir = run_dir.parent if run_dir.name == "checkpoints" else run_dir
    out_dir = run_dir / "videos" / "natural" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_hd")
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = minerl.RENDER_RES[0] * args.scale, minerl.RENDER_RES[1] * args.scale
    print(f"{len(plays)} episodes at {w}x{h}, {ticks} tick(s) per decision -> {out_dir}")

    kill_instance_processes([args.port], verbose=True)
    clear_stale_loom_locks()
    env = natural_env.make_env(port=args.port, env_path=game_folder(args.port), jump=False, actions="minerl",
                               spots=plays, axe=AXE if args.axe == "instant" else minerl.IRON_AXE,
                               minerl_ticks=ticks, render_scale=args.scale)
    fnt = font(h // 22)
    saved: list[tuple[int, Path]] = []
    try:
        for n, spot in enumerate(plays):
            obs, _ = env.reset()
            tmp = out_dir / f"_recording_{n}.mp4"
            writer = imageio.get_writer(tmp, fps=GAME_FPS / ticks, codec="libx264", quality=None,
                                        pixelformat="yuv420p", macro_block_size=8,
                                        ffmpeg_params=["-crf", str(args.crf), "-preset", "slow"])
            t0, done, step, logs = time.perf_counter(), False, 0, 0
            try:
                writer.append_data(overlay(env.last_pov, 0, 0.0, fnt))
                while not done:
                    action, _ = model.predict(obs, deterministic=False)
                    obs, _, terminated, truncated, info = env.step(action)
                    step += 1
                    logs = info["logs_chopped"]
                    writer.append_data(overlay(env.last_pov, logs, step * ticks / GAME_FPS, fnt))
                    done = terminated or truncated
            finally:
                writer.close()
            path = out_dir / f"spot{spot['index']}_try{n % args.tries + 1}_{logs}logs.mp4"
            tmp.replace(path)
            saved.append((logs, path))
            print(f"episode {n + 1}/{len(plays)} (spot {spot['index']}): {logs} logs "
                  f"[{time.perf_counter() - t0:.0f} s]")
    finally:
        env.close()
        kill_instance_processes([args.port])
        for leftover in out_dir.glob("_recording_*.mp4"):
            leftover.unlink()

    saved.sort(key=lambda s: -s[0])
    if args.keep:
        for _, path in saved[args.keep:]:
            path.unlink()
        saved = saved[:args.keep]
    print("\nKept:")
    for logs, path in saved:
        print(f"  {logs:3d} logs  {path}")


if __name__ == "__main__":
    main()
