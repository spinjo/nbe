"""Munafo et al. 2014 (arXiv:1305.5268v1) Fig. 1b, the Ne-Ar isochoric relaxation, read exactly from
the figure's vector paths: BESS lines (their spectral solver) and DSMC symbols (Torres). Writes
reference_munafo2014.npz. Needs poppler's pdftocairo. Third-party result: please cite the original
work when using it.
  python paper/noble_gas/reference_munafo2014.py [--pdf 1305.5268v1.pdf]  # default: from arXiv
"""

import argparse
import os
import re
import subprocess
import tempfile
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "reference_munafo2014.npz")
URL = "https://arxiv.org/pdf/1305.5268v1"
PAGE = 14

# Fig. 1b frame in the page's path units: (x, t [s]) and (y, T [K]) at its corners
X_AXIS = ((3386.09375, 0.0), (5091.757812, 3e-7))
Y_AXIS = ((1948.828125, 300.0), (3379.414062, 500.0))
SPECIES = ("Ne", "Ar")  # dashed from 300 K, dash-dotted from 500 K


def _points(d):
    return np.array([float(v) for v in re.findall(r"-?[\d.]+", d)]).reshape(-1, 2)


def _to_data(xy):
    (x0, t0), (x1, t1) = X_AXIS
    (y0, T0), (y1, T1) = Y_AXIS
    t = t0 + (xy[:, 0] - x0) / (x1 - x0) * (t1 - t0)
    T = T0 + (xy[:, 1] - y0) / (y1 - y0) * (T1 - T0)
    return t, T


def _inside(xy):
    (x0, _), (x1, _) = X_AXIS
    (y0, _), (y1, _) = Y_AXIS
    pad = 20.0  # a symbol's radius is ~14
    return (
        (xy[:, 0] > x0 - pad).all()
        and (xy[:, 0] < x1 + pad).all()
        and (xy[:, 1] > y0 - pad).all()
        and (xy[:, 1] < y1 + pad).all()
    )


def extract(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        svg = os.path.join(tmp, "page.svg")
        subprocess.run(
            ["pdftocairo", "-svg", "-f", str(PAGE), "-l", str(PAGE), pdf, svg], check=True
        )
        paths = re.findall(r"<path[^>]*>", open(svg).read())
    lines, symbols = [], []
    for p in paths:
        d = re.search(r' d="([^"]*)"', p)
        if "stroke=" not in p or d is None:
            continue
        xy = _points(d.group(1))
        if not _inside(xy):
            continue
        if "stroke-dasharray" in p and len(xy) > 100:
            lines.append(xy)
        elif d.group(1).count("C") == 4:  # a circle: four Bezier quarters; centre = mean of ends
            symbols.append(xy[[0, 3, 6, 9]].mean(0))
    assert len(lines) == 2 and len(symbols) == 76, (len(lines), len(symbols))
    out = {}
    for xy in lines:
        t, T = _to_data(xy)
        out[f"bess_t_{SPECIES[int(T[0] > 400)]}"], out[f"bess_T_{SPECIES[int(T[0] > 400)]}"] = t, T
    t, T = _to_data(np.array(symbols))
    for k, sp in enumerate(SPECIES):  # one run of symbols per species, in drawing order
        sel = slice(k * 38, (k + 1) * 38)
        assert (T[sel][0] > 400) == bool(k), "symbol runs out of order"
        out[f"dsmc_t_{sp}"], out[f"dsmc_T_{sp}"] = t[sel], T[sel]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=None)
    args = ap.parse_args()
    if args.pdf is None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf = os.path.join(tmp, "munafo2014.pdf")
            urllib.request.urlretrieve(URL, pdf)
            out = extract(pdf)
    else:
        out = extract(args.pdf)
    np.savez_compressed(OUT, **out)


if __name__ == "__main__":
    main()
