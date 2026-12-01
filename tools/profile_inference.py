"""Benchmark and profile inference of a trained policy: practice for inference-optimization work.

The loop every inference-optimization job runs: MEASURE (latency p50/p99, throughput) -> PROFILE
(where does the time go?) -> OPTIMIZE (one change at a time) -> VERIFY (same answers? re-measure).

    run.bat tools/profile_inference.py <model.zip>                       # everything
    run.bat tools/profile_inference.py <model.zip> --only bench          # just the latency table
    run.bat tools/profile_inference.py <model.zip> --only torchprof      # torch.profiler + trace file
    run.bat tools/profile_inference.py <model.zip> --only cprofile       # Python-side overhead

Variants benchmarked (each is one "optimization" to compare against the baseline):
  sb3_predict   model.predict(): the path evaluate.py uses. numpy -> tensor -> actor -> a torch
                Categorical distribution per action part -> argmax -> numpy.
  actor_fp32    the same network called directly: no distribution objects, no train/eval toggling.
  actor_fp16    same, autocast to float16 on the GPU.
  actor_bf16    same, bfloat16 (the format Trainium/Inferentia prefer).
  actor_cl      channels_last memory layout (often faster convs on GPUs).
  actor_compile torch.compile (fuses ops; may fail on Windows without triton, then it's skipped).

Every actor variant is checked against sb3_predict: "agree" = % of observations where it picks the
exact same action. Observations are random noise, so this is a sanity check, not an eval score;
the real check is evaluate.py with the optimized model.
"""

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO

import _bootstrap  # noqa: F401  (makes the chop package importable from tools/)
from chop.envs import minerl


class Actor(nn.Module):
    """Just the part of the SB3 policy that picks an action: image -> features -> logits -> argmax.
    Takes uint8 images like the env gives; dividing by 255 is what SB3's preprocessing does."""

    def __init__(self, policy):
        super().__init__()
        self.features = policy.pi_features_extractor
        self.mlp = policy.mlp_extractor.policy_net
        self.head = policy.action_net
        self.splits = [int(n) for n in policy.action_space.nvec]  # MultiDiscrete: one argmax per part

    def forward(self, obs_uint8):
        x = obs_uint8.float() / 255.0
        logits = self.head(self.mlp(self.features(x)))
        return torch.stack([part.argmax(dim=1) for part in logits.split(self.splits, dim=1)], dim=1)


def sync(device):
    # GPU calls return before the GPU finishes. Without this, timers measure "launched", not "done".
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device, warmup, iters):
    """Run fn warmup times (fills caches, cuDNN picks algorithms, compile happens), then time each
    of iters calls. Returns per-call times in milliseconds."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    return np.array(times)


def make_variants(model, device):
    """name -> function(obs_numpy_uint8) -> actions (numpy). Each wraps one optimization."""
    variants = {}

    def sb3_predict(obs):
        return model.predict(obs, deterministic=True)[0]
    variants["sb3_predict"] = sb3_predict

    actor = Actor(model.policy).to(device).eval()

    def run(module, obs, dtype=None, channels_last=False):
        x = torch.from_numpy(obs).to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            if dtype is None:
                out = module(x)
            else:
                with torch.autocast(device_type=device.type, dtype=dtype):
                    out = module(x)
        return out.cpu().numpy()

    variants["actor_fp32"] = lambda obs: run(actor, obs)
    if device.type == "cuda":
        variants["actor_fp16"] = lambda obs: run(actor, obs, torch.float16)
    variants["actor_bf16"] = lambda obs: run(actor, obs, torch.bfloat16)

    actor_cl = Actor(model.policy).to(device).eval().to(memory_format=torch.channels_last)
    variants["actor_cl"] = lambda obs: run(actor_cl, obs, channels_last=True)

    try:
        compiled = torch.compile(Actor(model.policy).to(device).eval())
        run(compiled, np.zeros((1, *model.observation_space.shape), np.uint8))  # compile now, fail fast
        variants["actor_compile"] = lambda obs: run(compiled, obs)
    except Exception as e:  # usually: no triton on Windows
        print(f"  (torch.compile skipped: {type(e).__name__}: {str(e).splitlines()[0][:100]})")
    return variants


def bench(model, device, batches, warmup, iters):
    print(f"\n=== Benchmark on {device} (warmup {warmup}, {iters} timed calls each) ===")
    variants = make_variants(model, device)
    shape = model.observation_space.shape
    rng = np.random.default_rng(0)
    print(f"{'variant':<14} {'batch':>5} {'p50 ms':>8} {'p99 ms':>8} {'obs/s':>10} {'agree':>6}")
    for b in batches:
        obs = rng.integers(0, 256, size=(b, *shape), dtype=np.uint8)
        reference = variants["sb3_predict"](obs)
        for name, fn in variants.items():
            t = time_fn(lambda: fn(obs), device, warmup, iters)
            p50, p99 = np.percentile(t, 50), np.percentile(t, 99)
            agree = (fn(obs) == reference).all(axis=1).mean() * 100
            print(f"{name:<14} {b:>5} {p50:>8.3f} {p99:>8.3f} {b / p50 * 1000:>10.0f} {agree:>5.0f}%")
        print()


def print_op_table(prof, on_gpu, rows):
    """A narrower version of prof.key_averages().table() (that one is ~200 characters wide and wraps
    in a terminal), split in two so nothing is counted twice: the profiler lists each GPU kernel
    under its own name AND under the PyTorch op that launched it. Our record_function labels are
    left out of both (they're markers, not work). Times in ms, summed over all profiled calls."""
    events = [e for e in prof.key_averages() if not getattr(e, "is_user_annotation", False)]

    def gpu_ms(e):  # attribute was renamed from *_cuda_* to *_device_* in newer torch
        return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)) / 1000

    def short(name, width=46):
        return name if len(name) <= width else name[:width - 3] + "..."

    cpu_side = [e for e in events if e.device_type.name == "CPU"]
    kernels = [e for e in events if e.device_type.name == "CUDA"]
    total_cpu = sum(e.self_cpu_time_total for e in cpu_side) / 1000
    total_gpu = sum(gpu_ms(e) for e in kernels)

    ops = sorted((e for e in cpu_side if e.key.startswith("aten::")),
                 key=lambda e: e.cpu_time_total, reverse=True)
    print("PyTorch ops (what the CPU spent its time on):")
    print(f"  {'op':<46} {'CPU ms':>8} {'GPU ms':>8} {'calls':>6}")
    print("  " + "-" * 70)
    for e in ops[:rows]:
        print(f"  {short(e.key):<46} {e.cpu_time_total / 1000:>8.2f} {gpu_ms(e):>8.2f} {e.count:>6}")

    if on_gpu:
        kernels.sort(key=gpu_ms, reverse=True)
        print("\nGPU kernels (the code that actually ran on the GPU):")
        print(f"  {'kernel':<46} {'GPU ms':>8} {'GPU %':>6} {'calls':>6}")
        print("  " + "-" * 70)
        for e in kernels[:rows]:
            print(f"  {short(e.key):<46} {gpu_ms(e):>8.2f} {gpu_ms(e) / (total_gpu or 1) * 100:>5.0f}% "
                  f"{e.count:>6}")

    print(f"\nTotal CPU busy: {total_cpu:.1f} ms" + (f"   Total GPU busy: {total_gpu:.1f} ms" if on_gpu else ""))
    print("  CPU ms = CPU time in the op including the ops it calls (so rows overlap: conv2d contains")
    print("  cudnn_convolution). GPU ms on an op = GPU time of the kernels it launched.")


def torch_profile(model, device, batch, out_dir):
    """Per-op breakdown: which layers/kernels take the time. Also writes a trace file: open it at
    https://ui.perfetto.dev (drag the file in) to see the CPU/GPU timeline and the gaps between kernels."""
    print(f"\n=== torch.profiler, actor_fp32, batch {batch}, {device} ===")
    from torch.profiler import profile, ProfilerActivity, record_function
    actor = Actor(model.policy).to(device).eval()
    x = torch.randint(0, 256, (batch, *model.observation_space.shape), dtype=torch.uint8, device=device)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with torch.inference_mode():
        for _ in range(10):  # warmup outside the profile
            actor(x)
        sync(device)
        with profile(activities=activities, record_shapes=True) as prof:
            for _ in range(20):
                with record_function("actor_forward"):  # shows up as a named block in the trace
                    actor(x)
            sync(device)
    print_op_table(prof, on_gpu=device.type == "cuda", rows=15)
    trace = out_dir / f"trace_{device.type}_b{batch}.json"
    prof.export_chrome_trace(str(trace))
    print(f"Trace written to {trace}  (open at https://ui.perfetto.dev)")


def python_profile(model, iters):
    """cProfile sees Python functions only. At batch 1 the network is tiny, so this shows how much
    of model.predict() is SB3/numpy bookkeeping rather than the network itself."""
    print(f"\n=== cProfile of model.predict(), batch 1, {iters} calls ===")
    obs = np.random.default_rng(0).integers(0, 256, size=(1, *model.observation_space.shape), dtype=np.uint8)
    for _ in range(20):
        model.predict(obs, deterministic=True)
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(iters):
        model.predict(obs, deterministic=True)
    pr.disable()
    # strip_dirs() drops the long folder paths so each line fits; "cumtime" = time including the
    # functions it calls, "tottime" = time in the function's own code only.
    pstats.Stats(pr).strip_dirs().sort_stats("cumtime").print_stats(20)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--only", choices=["bench", "torchprof", "cprofile"])
    p.add_argument("--out", default=None, help="where trace files go (default: next to the model)")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True  # let cuDNN pick the fastest conv algorithm per shape
    minerl.register_networks()
    model = PPO.load(args.model, device=device)
    n_params = sum(p.numel() for p in model.policy.parameters())
    n_actor = sum(p.numel() for p in Actor(model.policy).parameters())
    print(f"Model: {args.model}\n  obs {model.observation_space.shape} {model.observation_space.dtype}, "
          f"actions {model.action_space}, params {n_params:,} total / {n_actor:,} actor-only")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    out_dir = Path(args.out) if args.out else Path(args.model).parent / "profiling"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "bench"):
        bench(model, device, args.batches, args.warmup, args.iters)
    if args.only in (None, "torchprof"):
        torch_profile(model, device, batch=32, out_dir=out_dir)
    if args.only in (None, "cprofile"):
        python_profile(model, iters=500)


if __name__ == "__main__":
    sys.exit(main())
