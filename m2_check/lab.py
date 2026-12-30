"""Compare ways of reading the SDPA mask, all in one MLX build. Used by run.sh.

    lab.py check OUT.json     correctness, thread limits and large offsets
    lab.py bench OUT.json     paired timings in random order
    lab.py report RESULTS     write and print summary.md

The switch MLX_SDPA_MASK_LAB is a sum of
    1   the heads share the mask instead of getting a copy each
    2   64-bit math for the start of the mask
    4   loop A: read the mask ahead
    8   loop B: read it ahead, skip the branches if 4 keys in a row are visible
    12  loop C: read it ahead and never branch
    16  64-bit math for the start of the mask only if the mask needs it
"""

import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

import probe

NAMES = {
    0: "original",
    1: "share",
    2: "copy, 64-bit",
    3: "share, 64-bit",
    4: "copy, loop A",
    8: "copy, loop B",
    12: "copy, loop C",
    5: "share, loop A",
    9: "share, loop B",
    13: "share, loop C",
}
# batch, query heads, key heads, keys, head dim, dtype, mask, chained calls
CASES = (
    (8, 32, 8, 1000, 128, "bfloat16", "bool", 8),
    (8, 32, 8, 3000, 128, "bfloat16", "bool", 8),
    (8, 32, 8, 4096, 128, "bfloat16", "bool", 8),
    (8, 32, 8, 8192, 128, "bfloat16", "bool", 4),
    (4, 32, 8, 32768, 128, "bfloat16", "bool", 2),
    (8, 16, 8, 4096, 64, "bfloat16", "bool", 8),
    (8, 32, 32, 2048, 128, "bfloat16", "bool", 4),
    (1, 32, 8, 8192, 128, "bfloat16", "bool", 16),
    (8, 32, 8, 4096, 128, "float16", "bool", 8),
    (8, 32, 8, 1000, 128, "bfloat16", "float", 8),
    (8, 32, 8, 4096, 128, "bfloat16", "float", 8),
    (8, 32, 8, 4096, 128, "bfloat16", "half padded", 8),
)
WARMUP, ROUNDS = 6, 40


def make_mask(mx, kind, B, kL, dtype):
    if kind == "half padded":
        padding = [0 if b % 2 else kL // 2 for b in range(B)]
    else:
        padding = [3 * b for b in range(B)]
    mask = mx.arange(kL) >= mx.array(padding).reshape(B, 1, 1, 1)
    if kind == "float":
        mask = mx.where(mask, mx.array(0, dtype), mx.array(-math.inf, dtype))
    return mask


def bench(mx):
    results = []
    # Time the original twice to measure the noise.
    runs = [(str(x), x, True) for x in NAMES] + [
        ("repeat", 0, True),
        ("none", 0, False),
    ]
    for case in CASES:
        B, qH, kH, kL, D, dtype_name, kind, chain = case
        dtype = getattr(mx, dtype_name)
        q = mx.random.normal((B, qH, 1, D), dtype)
        k = mx.random.normal((B, kH, kL, D), dtype)
        v = mx.random.normal((B, kH, kL, D), dtype)
        mask = make_mask(mx, kind, B, kL, dtype)
        mx.eval(q, k, v, mask)
        times = {name: [] for name, _, _ in runs}
        for r in range(WARMUP + ROUNDS):
            random.shuffle(runs)
            for name, switch, masked in runs:
                with mx.config.scoped_update(MLX_SDPA_MASK_LAB=switch):
                    start = time.perf_counter()
                    out = q
                    for _ in range(chain):
                        out = mx.fast.scaled_dot_product_attention(
                            out, k, v, scale=D**-0.5, mask=mask if masked else None
                        )
                    mx.eval(out)
                    elapsed = time.perf_counter() - start
                if r >= WARMUP:
                    times[name].append(elapsed / chain * 1e6)
        results.append({"case": case, "times": times})
        print(f"{len(results)} of {len(CASES)} cases done", flush=True)
    return results


def check(mx):
    results = {}
    for switch in NAMES:
        with mx.config.scoped_update(MLX_SDPA_MASK_LAB=switch):
            results[str(switch)] = probe.problems({"results": probe.sweep(mx)})
        print(f"checked: {NAMES[switch]}", flush=True)
    offsets = {}
    for switch in (0, 16, 17, 20, 21, 24, 25):
        with mx.config.scoped_update(MLX_SDPA_MASK_LAB=switch):
            offsets[str(switch)] = probe.offsets(mx)
    return {"sweep": results, "offsets": offsets}


def paired(times, name):
    """Median change against the original in the same round, with a 95% interval."""
    ratios = sorted(a / b for a, b in zip(times[name], times["0"], strict=True))
    n = len(ratios)
    spread = 0.98 * math.sqrt(n)
    low, high = max(0, int(n / 2 - spread)), min(n - 1, math.ceil(n / 2 + spread) - 1)
    return [
        100 * (x - 1) for x in (statistics.median(ratios), ratios[low], ratios[high])
    ]


def report(folder):
    folder = Path(folder)
    lines = ["# M2 check, round 3", ""]
    data = probe.load(folder / "bench.json")
    if data:
        d = data["device"]
        lines += [f"Device: {d.get('device_name')} ({d.get('architecture')})", ""]

    lines.append("## Attention tests with each switch")
    for path in sorted(folder.glob("test-*.log")):
        log = path.read_text(errors="replace").splitlines()
        counts = [x for x in log if re.search(r"\d+ (passed|failed|error)", x)]
        lines.append(
            f"- {path.stem}: {counts[-1].strip('= ') if counts else 'NO RESULT'}"
        )
        failed = [x for x in log if x.startswith(("FAILED", "ERROR", "SUBFAILED"))]
        lines += [f"    - {x[:160]}" for x in failed[:5]]

    checks = probe.load(folder / "check.json")
    lines += ["", "## Kernel sweep (126 kernels each)"]
    if checks:
        sweep = checks["results"]["sweep"]
        for switch, found in sweep.items():
            new = {k: x for k, x in found.items() if k not in sweep["0"]}
            lines.append(
                f"- {NAMES[int(switch)]}: {len(found)} problems, {len(new)} new"
            )
            lines += [f"    - {k}: {x[:90]}" for k, x in list(new.items())[:6]]
        lines += ["", "## Mask offsets past 2^31 (switch 0 is expected to fail)"]
        lines += [f"- switch {k}: {x}" for k, x in checks["results"]["offsets"].items()]
    else:
        lines.append("- MISSING")

    lines += ["", "## Timing: change against the original, [95% interval]"]
    if data:
        order = ["repeat", *(str(x) for x in NAMES if x), "none"]
        logs = {name: {"1-pass": [], "2-pass": []} for name in order}
        for row in data["results"]:
            B, qH, kH, kL, D, dtype, kind, _ = row["case"]
            route = "2-pass" if kH < qH and kL >= 4096 else "1-pass"
            base = statistics.median(row["times"]["0"])
            lines.append(
                f"- B={B} heads={qH}/{kH} keys={kL} D={D} {dtype} "
                f"mask={kind} {route}: original {base:.0f} us"
            )
            for name in order:
                mid, low, high = paired(row["times"], name)
                logs[name][route].append(math.log1p(mid / 100))
                title = NAMES.get(int(name)) if name.isdigit() else name
                title = {"repeat": "original again", "none": "no mask"}.get(name, title)
                lines.append(
                    f"    - {title:15} {mid:+6.1f}%  [{low:+.1f}, {high:+.1f}]"
                )
        lines += ["", "## Average over the cases"]
        for name in order:
            title = NAMES.get(int(name)) if name.isdigit() else name
            cells = [
                f"{route} {100 * math.expm1(statistics.mean(x)):+.1f}%"
                for route, x in logs[name].items()
                if x
            ]
            lines.append(f"- {title}: {', '.join(cells)}")
    else:
        lines.append("- MISSING")
    text = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(text)
    print(text)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("check", "bench", "report"):
        sys.exit(__doc__)
    if sys.argv[1] == "report":
        return report(sys.argv[2])
    import mlx.core as mx

    mx.random.seed(0)
    random.seed(0)
    results = {"check": check, "bench": bench}[sys.argv[1]](mx)
    out = {"device": mx.device_info(), "results": results}
    Path(sys.argv[2]).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
