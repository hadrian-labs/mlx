"""Probes for the Metal SDPA mask change. Used by run.sh.

probe.py sweep OUT.json      correctness, thread limits and kernel routing
probe.py offsets OUT.json    mask offsets past 2^31 (needs 16 GB of memory)
probe.py report RESULTS_DIR  summarise base against patched
"""

import json
import math
import re
import statistics
import sys
from itertools import product
from pathlib import Path

DIMS = ((64, 64), (96, 64), (96, 96), (128, 128), (192, 128), (192, 192), (256, 256))
VARIANTS = ("sinks", "bool", "float", "bool+sinks", "bool+window", "float+window")
ATOL = {"float32": 1e-4, "float16": 2e-3, "bfloat16": 2e-2}
QH, KH, QL, WINDOW = 32, 8, 8, 50


def sdpa(mx, *args, **kwargs):
    return mx.fast.scaled_dot_product_attention(*args, force_fused=True, **kwargs)


def reference(mx, q, k, v, scale, mask, sinks, window):
    q, k, v = (x.astype(mx.float32) for x in (q, k, v))
    k, v = (mx.repeat(x, q.shape[1] // x.shape[1], axis=1) for x in (k, v))
    scores = scale * (q @ k.swapaxes(-1, -2))
    qL, kL = scores.shape[-2:]
    if window > 0:
        pos = mx.arange(kL - qL, kL)[:, None]
        scores = mx.where(mx.abs(pos - mx.arange(kL)) < window, scores, -math.inf)
    if mask is not None and mask.dtype == mx.bool_:
        scores = mx.where(mask, scores, -math.inf)
    elif mask is not None:
        scores = scores + mask.astype(mx.float32)
    if sinks is not None:
        s = sinks.astype(mx.float32).reshape(1, -1, 1, 1)
        s = mx.broadcast_to(s, (*scores.shape[:-1], 1))
        scores = mx.concatenate([s, scores], axis=-1)
    probs = mx.nan_to_num(mx.softmax(scores, axis=-1, precise=True))
    return probs[..., probs.shape[-1] - kL :] @ v


def make_inputs(mx, variant, dtype, dims, B, kL):
    D, V = dims
    q = mx.random.normal((B, QH, QL, D), dtype)
    k = mx.random.normal((B, KH, kL, D), dtype)
    v = mx.random.normal((B, KH, kL, V), dtype)
    mask = None
    if "bool" in variant:
        mask = mx.random.uniform(shape=(B, 1, QL, kL)) < 0.5
    elif "float" in variant:
        mask = mx.random.normal((B, 1, QL, kL), dtype)
    sinks = mx.random.normal((QH,), dtype) if "sinks" in variant else None
    window = WINDOW if "window" in variant else -1
    mx.eval([x for x in (q, k, v, mask, sinks) if x is not None])
    return (q, k, v), mask, sinks, window


def sweep(mx):
    """Every kernel at its largest threadgroup (32 * 4 * 8 = 1024 threads)."""
    results = {}
    for name, dims, variant in product(ATOL, DIMS, VARIANTS):
        dtype, scale = getattr(mx, name), dims[0] ** -0.5
        row = results[f"{name} D={dims[0]} V={dims[1]} {variant}"] = {}

        def call(B, kL):
            qkv, mask, sinks, window = make_inputs(mx, variant, dtype, dims, B, kL)
            active = mx.get_active_memory()
            mx.reset_peak_memory()
            out = sdpa(
                mx, *qkv, scale=scale, mask=mask, sinks=sinks, window_size=window
            )
            mx.eval(out)
            extra = mx.get_peak_memory() - active
            return out, extra, (*qkv, scale, mask, sinks, window)

        for kL in (1000, 4100):
            try:
                out, _, inputs = call(2, kL)
                ref = reference(mx, *inputs)
                error = mx.abs(out.astype(mx.float32) - ref).max().item()
                row[str(kL)] = "ok" if error < ATOL[name] else f"WRONG by {error:.2g}"
            except Exception as e:
                row[str(kL)] = f"ERROR {e}"
        # The 2-pass kernel allocates at least 32 partial outputs, so the peak
        # memory tells which kernel ran. Batch 1 never copies the mask.
        try:
            out, extra, _ = call(1, 1000)
            row["route"] = "2-pass" if extra > 8 * out.nbytes else "1-pass"
        except Exception as e:
            row["route"] = f"ERROR {e}"
    return results


def offsets(mx):
    info = mx.device_info()
    B, H = 2, 32
    # The last head starts past 2^31.
    step = math.ceil(2**31 / (B * H - 1)) + 64
    if info["memory_size"] < 15e9 or info["max_buffer_length"] < B * H * step:
        return {"skipped": "needs 16 GB of memory"}
    results = {}
    for kL in (1000, 4100):
        small = mx.random.uniform(shape=(B * H, kL)) < 0.5
        big = mx.zeros((B * H, step), mx.bool_)
        big[:, :kL] = small
        mx.eval(big, small)
        q = mx.random.normal((B, H, 1, 64))
        k = mx.random.normal((B, KH, kL, 64))
        mask = big.reshape(B, H, 1, step)[..., :kL]
        try:
            out = sdpa(mx, q, k, k, scale=0.125, mask=mask)
            ref = sdpa(mx, q, k, k, scale=0.125, mask=small.reshape(B, H, 1, kL))
            error = mx.abs(out - ref).max(axis=(2, 3)).reshape(-1)
            wrong = [i for i, e in enumerate(error.tolist()) if not e < 1e-4]
            results[str(kL)] = f"WRONG for heads {wrong}" if wrong else "ok"
        except Exception as e:
            results[str(kL)] = f"ERROR {e}"
        del big, mask
    return results


def run(kind, path):
    import mlx.core as mx

    mx.random.seed(0)
    results = {"sweep": sweep, "offsets": offsets}[kind](mx)
    out = {"mlx": mx.__version__, "device": mx.device_info(), "results": results}
    Path(path).write_text(json.dumps(out, indent=1))


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def problems(sweep):
    return {
        f"{kernel} [{case}]": outcome
        for kernel, row in sweep["results"].items()
        for case, outcome in row.items()
        if outcome.startswith(("WRONG", "ERROR"))
    }


BUILDS = ("base", "v1", "v2")


def bench_medians(folder, build, case):
    runs = {}
    for path in sorted(folder.glob(f"bench-{build}-{case}-*.txt")):
        for line in path.read_text().splitlines():
            row = line.split()
            if row and row[0] in ATOL:
                key = f"QH={row[1]} KVH={row[2]} CTX={row[4]} D={row[5]} {row[6]}"
                runs.setdefault(key, []).append(float(row[8]))
    return runs


def report(folder):
    folder = Path(folder)
    lines = ["# M2 check, round 2", ""]
    sweeps = {b: load(folder / f"sweep-{b}.json") for b in BUILDS}
    if sweeps["v2"]:
        d = sweeps["v2"]["device"]
        lines += [
            f"Device: {d.get('device_name')} ({d.get('architecture')}), "
            f"{d.get('memory_size', 0) / 2**30:.0f} GB",
            "",
        ]

    lines.append("## Tests on v2")
    for path in sorted(folder.glob("test-*.log")):
        log = [x for x in path.read_text().splitlines() if x.strip()]
        counts = [x for x in log if re.search(r"\d+ (passed|failed|error|skipped)", x)]
        lines.append(
            f"- {path.stem}: {counts[-1].strip('= ') if counts else 'NO RESULT'}"
        )
        failed = [x for x in log if x.startswith(("FAILED", "ERROR", "SUBFAILED"))]
        lines += [f"    - {x[:200]}" for x in failed[:15]]

    lines += ["", "## Tests that failed in round 1, repeated (failed runs / runs)"]
    names = (folder / "repeat-names.txt").read_text().split()
    for name in names:
        cells = []
        for b in BUILDS:
            logs = [p.read_text() for p in sorted(folder.glob(f"repeat-{b}-*.log"))]
            pattern = rf"^(SUB)?FAILED.*{re.escape(name.split('::')[-1])}\b"
            bad = sum(bool(re.search(pattern, x, re.M)) for x in logs)
            cells.append(f"{b} {bad}/{len(logs)}")
        lines.append(f"- {name.split('::')[-1]}: {', '.join(cells)}")

    lines += ["", "## Kernel sweep"]
    if all(sweeps.values()):
        found = {b: problems(x) for b, x in sweeps.items()}
        for b in BUILDS:
            lines.append(f"- {b}: {len(found[b])} problems")
        for key in sorted(set().union(*found.values())):
            where = "/".join(b for b in BUILDS if key in found[b])
            text = next(found[b][key] for b in BUILDS if key in found[b])
            lines.append(f"    - on {where}: {key}: {text[:110]}")
        for b in ("v1", "v2"):
            old, new = sweeps["base"]["results"], sweeps[b]["results"]
            moved = [
                f"{k}: {old[k]['route'][:60]} -> {row['route'][:60]}"
                for k, row in new.items()
                if row["route"] != old[k]["route"]
            ]
            lines.append(f"- {b} kernels that changed route: {len(moved)}")
            lines += [f"    - {x}" for x in moved]
    else:
        lines.append("- MISSING")

    lines += ["", "## Mask offsets past 2^31"]
    data = load(folder / "offsets-v2.json")
    lines.append(f"- v2: {data['results'] if data else 'CRASHED or not run'}")

    lines += ["", "## Benchmark (us per call: median of runs, [lowest, highest])"]
    for case in ("bool", "none"):
        runs = {b: bench_medians(folder, b, case) for b in BUILDS}
        for key in runs["base"]:
            base = statistics.median(runs["base"][key])
            lines.append(f"- mask={case} {key}")
            for b in BUILDS:
                x = runs[b].get(key)
                if x:
                    m = statistics.median(x)
                    lines.append(
                        f"    - {b:4} {m:8.1f} [{min(x):.1f}, {max(x):.1f}] "
                        f"({100 * (m / base - 1):+.1f}%)"
                    )
    text = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("sweep", "offsets", "report"):
        sys.exit(__doc__)
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2])
