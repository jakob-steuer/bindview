"""How well the contacts' distances tell the poses apart, and what it hangs on:

    python -I check_further.py <testdata/md> <work dir> sortase mdm2 trypsin

For each system: the columns (the contacts drawn, or all that 2 % of the frames make), the way to two axes
(principal components, or their time-lagged kin with a lag of 10 ns), and how much more than two axes hold.
"cells" is ``further.apart``; "nearest group mean" is another count, of a group's frames the share that lie
nearest to that group's mean on k axes, and it does not punish frames of "other" that lie near a group: read it
along k, not against the cells. Prints, draws nothing.

The files of the sets are data from elsewhere: run this with ``python -I``.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent / "src"), str(HERE)]
import further  # noqa: E402
import make_variables  # noqa: E402
import variables  # noqa: E402

np.seterr(invalid="ignore")


def table(d, ks, far=9.0):
    x = np.minimum(np.nan_to_num(d.every[:, ks].astype(float), nan=far, posinf=far), far)
    x = x[:, x.std(axis=0) > 1e-9]
    return (x - x.mean(axis=0)) / x.std(axis=0)


def pca(z):
    value, vector = np.linalg.eigh(z.T @ z / len(z))
    first = np.argsort(-value)
    return z @ vector[:, first], value[first] / value.sum()


def tica(z, runs, lag):
    a, b = np.arange(len(z) - lag), np.arange(lag, len(z))
    ok = runs[a] == runs[b]
    a, b = a[ok], b[ok]
    c0 = (z[a].T @ z[a] + z[b].T @ z[b]) / (2 * len(a))
    ct = (z[a].T @ z[b] + z[b].T @ z[a]) / (2 * len(a))
    w, v = np.linalg.eigh(c0)
    keep = w > 1e-6 * w.max()
    white = v[:, keep] / np.sqrt(w[keep])
    value, vector = np.linalg.eigh(white.T @ ct @ white)
    first = np.argsort(-value)
    return z @ white @ vector[:, first], value[first]


def cells(st, at):
    two = [variables.Variable(f"a{c}", "", "", at[:, c], max(1e-6, (at[:, c].max() - at[:, c].min()) / 36), "{}") for c in (0, 1)]
    return further.apart(st, *two)


def nearest(st, at, k, blocks=20):
    x = at[:, :k] / at[:, :k].std(axis=0)
    half = (np.arange(len(x)) * blocks // len(x)) % 2
    scored = [i for i, n in enumerate(st.names) if n != "other"]
    out = []
    for learnt in (0, 1):
        a, b = half == learnt, half != learnt
        have = [i for i in range(len(st.names)) if (st.of_frame[a] == i).any()]
        means = np.array([x[a][st.of_frame[a] == i].mean(axis=0) for i in have])
        said = np.array(have)[np.argmin(((x[b][:, None, :] - means[None]) ** 2).sum(axis=2), axis=1)]
        out.append(np.mean([float((said[st.of_frame[b] == i] == i).mean()) for i in scored if (st.of_frame[b] == i).any()]))
    return float(np.mean(out))


md, work = Path(sys.argv[1]), Path(sys.argv[2])
for key in sys.argv[3:]:
    d, vs, pose = make_variables.ready(key, md, work)
    st = variables.poses(d, pose, free=True)
    lag = max(1, round(10.0 / d.step_ns))
    print(f"{key}: groups by pose: {len(st.names)}; lag {lag} frames (10 ns)", flush=True)
    drawn = d.rows()
    often = [k for k in range(len(d.contacts)) if d.occ[k] >= 0.02]
    for label, ks in ((f"contacts drawn ({len(drawn)})", drawn), (f"contacts made in 2 % of the frames ({len(often)})", often)):
        z = table(d, ks)
        p, share = pca(z)
        t, slow = tica(z, d.runs, lag)
        print(f"  {label}: PCA cells {100 * cells(st, p):.0f}, variance in two {100 * share[:2].sum():.0f} %; "
              f"time-lagged cells {100 * cells(st, t):.0f} (autocorrelation {slow[0]:.2f}, {slow[1]:.2f}); "
              "nearest group mean on k axes, PCA: " + ", ".join(f"k={k} {100 * nearest(st, p, k):.0f}" for k in (2, 4, 8, min(16, z.shape[1])))
              + "; time-lagged: " + ", ".join(f"k={k} {100 * nearest(st, t, k):.0f}" for k in (2, 4, 8, min(16, t.shape[1]))), flush=True)
    zs = np.column_stack([(v.drawn - v.drawn.mean()) / v.drawn.std() for v in vs if v.drawn.std() > 1e-9])
    p, share = pca(zs)
    print(f"  the {zs.shape[1]} numbers: PCA cells {100 * cells(st, p):.0f}; nearest group mean: " + ", ".join(f"k={k} {100 * nearest(st, p, k):.0f}" for k in (2, 4, zs.shape[1])), flush=True)
