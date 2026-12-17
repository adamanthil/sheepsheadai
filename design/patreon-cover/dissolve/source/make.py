# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy==2.5.4", "scipy==1.18.1", "shapely==2.2.0", "fonttools==4.68.0"]
# ///
"""Generate the Patreon cover designs as SVG.

    uv run make.py suits final
    node shot.mjs 1-suits 10-haze-middle

`final` is the chosen cover; `suits` is the version without a wordmark.
Output is seeded, so a rerun reproduces the committed SVGs exactly.
"""

# Shapely is a dependency of this script alone, not of the project's .venv.
# pyright: reportMissingModuleSource=false

import math
import pathlib
import sys

import numpy as np
from engine import CY, FOREST, INK, RED, Scene, mix, pip, ss, text
from shapely import affinity
from shapely.ops import unary_union

OUT = pathlib.Path(__file__).resolve().parents[1]


def out(n, s):
    return (OUT / (n + ".svg")).write_text(s)


def tint3(x):
    return (
        mix(INK, FOREST, ss(900, 1180, x))
        if x < 1250
        else mix(FOREST, RED, ss(1320, 1620, x))
    )


def wave(x):
    return CY + 46 * math.sin((x - 1250) / 190) * math.exp(-(((x - 1250) / 420) ** 2))


def suits():
    s = Scene(
        lambda x, y: ss(560, 1130, x) if x < 1250 else 1 - ss(1370, 1940, x),
        seed=11,
        amp=0.8,
    )
    s.midf = tint3
    for k, x, c in (
        ("C", 340, INK),
        ("S", 800, INK),
        ("H", 1700, RED),
        ("D", 2160, RED),
    ):
        g = pip(k, x, CY, 410)
        s.ghost(g, c)
        s.shape(g, c, step=38, inner=16)

    def hw(x):
        return 62 + 150 * ss(0, 520, abs(x - 1250))

    s.thread(508, 628, 7)
    s.thread(1905, 2005, 6)
    s.thread(-30, 132, 8)
    s.thread(2318, 2530, 10)
    s.band(330, 660, 1840, wave, lambda x: 1.15 * hw(x), gap=14)
    out(
        "1-suits",
        s.svg(
            tint=tint3,
            center=wave,
            half=lambda x: hw(x) * 1.15,
            core=230,
            back=40,
            dust=520,
            fill=0.11,
        ),
    )


def _combo(name, size, hh, xs, waist, seed, n, letters, redo):
    s = Scene(
        lambda x, y: (
            ss(xs[1] - 175, xs[1] + 325, x)
            if x < 1250
            else 1 - ss(xs[2] - 325, xs[2] + 175, x)
        ),
        seed=seed,
        amp=0.8,
    )
    L, x = text("Sheepshead", 0, 0, size)
    L2, x2 = text("AI", x + size * 0.15, 0, size, True, 0)
    b = unary_union(L + L2).bounds
    xh = affinity.translate(
        L[1], 0, 0
    ).bounds  # centre on the ascender-to-baseline band

    def mv(g):
        return affinity.translate(
            g, 1250 - (b[0] + b[2]) / 2, CY - (xh[1] + xh[3]) / 2 + size * 0.03
        )

    L = [mv(g) for g in L]
    L2 = [mv(g) for g in L2]
    U = unary_union(L + L2)
    wl, _, wr, _ = U.bounds

    def tc(x):
        return (
            mix(INK, FOREST, ss(wl - 130, wl + 60, x))
            if x < 1250
            else mix(FOREST, RED, ss(wr - 20, wr + 130, x))
        )

    s.midf = tc
    for k, x, c in zip("CSHD", xs, (INK, INK, RED, RED), strict=True):
        g = pip(k, x, CY, hh)
        s.ghost(g, c)
        s.shape(g, c, step=35, inner=14)
    sd = s.d
    s.d = lambda x, y: 0
    o0 = len(s.over)

    def ink(x):
        return mix(INK, FOREST, ss(wl + 60, wr - 80, x))

    for g in L + L2:
        s.dense(g, ink, **letters)
    # Draw the letters again, denser. The first pass stays only because the
    # network around them was drawn from the random state it leaves behind.
    rng, s.r = s.r, np.random.default_rng(99)
    del s.over[o0:]
    p1 = len(s.P)
    for g in L + L2:
        s.dense(g, ink, **redo)
    for q in (s.P, s.D, s.C, s.sz):
        del q[p1:]
    s.r = rng
    s.d = sd
    k = hh / 410
    s.thread(xs[0] + 172 * k, xs[1] - 176 * k, 6)
    s.thread(xs[2] + 176 * k, xs[3] - 158 * k, 6)

    def hw(x):
        return waist + (hh * 0.39 - waist) * ss(
            (wr - wl) / 2 - 130, (wr - wl) / 2 + 200, abs(x - 1250)
        )

    def cv(x):
        return CY + (26 if x < 1250 else -26) * -math.sin(
            math.pi * min(1, max(0, (abs(x - 1250) - 180) / 420))
        )

    s.band(
        n,
        xs[1] - 110,
        xs[2] + 110,
        cv,
        lambda x: 1.15 * hw(x),
        avoid=U.buffer(15),
        gap=14,
        size=(1.6, 5.8),
    )
    out(
        name,
        s.svg(
            tint=tc,
            center=cv,
            half=lambda x: hw(x) * 1.1,
            avoid=U.buffer(-0.8),
            core=0,
            quiet=U.buffer(16),
            back=38,
            dust=430,
            fill=0.11,
            mesh=0.56,
        ),
    )


G = (162, 372, (284, 668, 1832, 2216), 60)
_haze = dict(
    gap=8,
    rim=9.5,
    r=(1.1, 1.9),
    lw=0.72,
    op=0.6,
    chords=2.6,
    jit=0.5,
    halo=0.55,
    spread=8,
)


def final():
    _combo(
        "10-haze-middle",
        *G,
        n=250,
        seed=8,
        letters=_haze,
        redo=dict(
            gap=6.45,
            rim=7.5,
            r=(1.15, 1.95),
            lw=0.765,
            op=0.69,
            chords=3.2,
            jit=0.425,
            halo=0.315,
            spread=8,
        ),
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
