# tools/

One-off diagnostics, kept for re-running when something changes. Run them from the
repository root, e.g. `run.bat tools\memtest.py --minutes 20`.

| Script | What it checks |
| --- | --- |
| `record_hd.py` | Display-quality (1280x720, HUD and logs overlay) videos of a MineRL-mode model on chosen spots; nothing goes to `results/` |
| `review_spots.py` | Pictures of every fixed evaluation spot, for reviewing a spot set by eye |
| `smoke_test.py` | CraftGround starts, resets and steps at all (no tree chopping) |
| `check_env.py` | The arena: a scripted agent walks to a tree, chops it, and the tree regrows on reset |
| `check_ground.py` | An arena reset repairs dug-up ground (a pit dug in one episode is gone in the next) |
| `check_multi.py` | The arena's multi actions: turns and looks move the camera by the degrees asked for, and holding attack chops log after log up and down a trunk |
| `check_natural_multi.py` | The natural world's multi actions at real forest spots: turns, looks, jump, forward, and attack still held after a reset |
| `check_timing.py` | On which step an action (turn, look, walk, attack) shows up in what step() returns |
| `check_repeat.py` | `--action-repeat`: with 4 ticks per step, each step's action shows up in that step's observation |
| `check_arena_jump.py` | The arena with `--jump`: same action space as the natural world, jump lifts the player, walls still hold |
| `check_minerl_compat.py` | MineRL mode (`--actions minerl`): the 64x64 view, every turn size and direction, chopping with the iron axe |
| `check_minerl_toasts.py` | MineRL mode: plays a MineRL model and saves frames, to check no pop-ups (recipe toasts) cover the view |
| `check_natural.py` | The natural world: a few resets, saving what the agent sees to `check_frames/` |
| `compare_render_distance.py` | Side-by-side videos of the same spots at two render distances |
| `launch_test.py` | Whether launching many instances at once crashes, and why (`results/launch_test.csv`) |
| `memtest.py` | How much memory natural-world instances use over time (`results/memtest.csv`) |
| `memprobe.py` | Where running instances' memory goes, next to training (`results/memprobe.csv`) |
| `profile_inference.py` | How fast a model's network picks actions (latency, throughput, fp16/bf16, batch sizes) and where the time goes (torch.profiler, cProfile); trace files go to `<run>/profiling/` |
| `wandb_lineage.py` | Sets the W&B group and `lineage:` tags on runs logged before train.py did (`--apply` to write) |

`_bootstrap.py` isn't a tool: the others import it so they can import the `chop` package from `tools/`.
