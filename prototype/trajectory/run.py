"""Run bench.py (or, for MDAnalysis, md_occupancy/bench_mdanalysis.py) three times per measurement (fresh processes); keep the fastest time and the largest peak.

    python run.py <python of the environment> <out.jsonl> <route> <trajectory> [topology] [-- test ...]
"""
import json, os, subprocess, sys
py, out, route, traj = sys.argv[1:5]
rest = sys.argv[5:]
tests = ["iter", "stride10", "frame3000", "sel", "load"]
if "--" in rest:
    tests = rest[rest.index("--") + 1:]
    rest = rest[:rest.index("--")]
here = os.path.dirname(os.path.abspath(__file__))
script = (os.path.join(here, "..", "md_occupancy", "bench_mdanalysis.py") if route.startswith("mda")   # the one sketch that may import it
          else os.path.join(here, "bench.py"))
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
for test in tests:
    runs = []
    for _ in range(3):
        p = subprocess.run([py, script, route, test, traj, *rest], capture_output=True, text=True, env=env)
        if p.returncode:
            print(route, test, "FAILED:", p.stderr.strip().splitlines()[-1] if p.stderr.strip() else p.returncode)
            break
        runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    if not runs:
        continue
    best = min(runs, key=lambda r: r["seconds"])
    best["mb_peak"] = max(r["mb_peak"] for r in runs)
    best["mb_extra"] = round(best["mb_peak"] - best["mb_after_import"], 1)
    best["import_s"] = min(r["import_s"] for r in runs)
    with open(out, "a") as f:
        f.write(json.dumps(best) + "\n")
    print(f"{route:16s} {test:10s} {best['file']:38s} {best['seconds']:8.3f} s  +{best['mb_extra']:7.1f} MB (peak {best['mb_peak']:.0f})  "
          f"import {best['import_s']:.2f} s  frames {best['frames']}  sum {best['checksum']}")
