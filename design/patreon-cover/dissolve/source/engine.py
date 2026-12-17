"""Line art that dissolves into a network and reassembles. One graph: shape
outlines are chains of nodes; `d` (0 crisp .. 1 dissolved) straightens the
curves between nodes, scatters the nodes, and hands them to a shared mesh."""

# Shapely is a dependency of this script alone, not of the project's .venv.
# pyright: reportMissingModuleSource=false

import math
import pathlib

import numpy as np
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont
from scipy.spatial import Delaunay, cKDTree
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

FONTS = str(pathlib.Path(__file__).resolve().parents[4] / "app/web/assets/fonts") + "/"
W, H, CY = 2500, 625, 312
PAPER, INK, RED, FOREST = "#f3f1ea", "#0e0d0a", "#b3331e", "#1f3b2f"


def hexrgb(h):
    return np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], float)


def mix(a, b, t):
    c = hexrgb(a) * (1 - t) + hexrgb(b) * t
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in c)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


_f = {}


def font(n):
    if n not in _f:
        _f[n] = TTFont(FONTS + n)
    return _f[n]


def glyph(fn, ch):
    f = font(fn)
    gs = f.getGlyphSet()
    g = gs[f.getBestCmap()[ord(ch)]]
    p = DecomposingRecordingPen(gs)
    g.draw(p)
    cs = []
    cur = []
    for op, a in p.value:
        if op == "moveTo":
            cur = [a[0]]
        elif op == "lineTo":
            cur.append(a[0])
        elif op == "qCurveTo":
            a = list(a)
            p0 = cur[-1]
            for i in range(len(a) - 1):
                c = a[i]
                e = (
                    a[-1]
                    if i == len(a) - 2
                    else ((a[i][0] + a[i + 1][0]) / 2, (a[i][1] + a[i + 1][1]) / 2)
                )
                for k in range(1, 11):
                    t = k / 10
                    cur.append(
                        tuple(
                            (1 - t) ** 2 * p0[j] + 2 * t * (1 - t) * c[j] + t * t * e[j]
                            for j in (0, 1)
                        )
                    )
                p0 = e
        elif op == "curveTo":
            p0 = cur[-1]
            for k in range(1, 13):
                t = k / 12
                cur.append(
                    tuple(
                        (1 - t) ** 3 * p0[j]
                        + 3 * t * (1 - t) ** 2 * a[0][j]
                        + 3 * t * t * (1 - t) * a[1][j]
                        + t**3 * a[2][j]
                        for j in (0, 1)
                    )
                )
        elif op in ("closePath", "endPath"):
            cs.append(cur)
    # non-zero winding: union outers, subtract holes
    ps = [
        (
            Polygon(c).buffer(0),
            np.sign(
                sum(
                    c[i - 1][0] * c[i][1] - c[i][0] * c[i - 1][1] for i in range(len(c))
                )
            ),
        )
        for c in cs
        if len(c) > 3
    ]
    big = max(ps, key=lambda q: q[0].area)[1]
    g_ = unary_union([q for q, s in ps if s == big])
    for q, s in ps:
        if s != big:
            g_ = g_.difference(q)
    return affinity.scale(g_, 1, -1, origin=(0, 0)), g.width, f["head"].unitsPerEm


def pip(s, cx, cy, h):
    g, _, _ = glyph("SheepsheadSuits-Regular.ttf", dict(C="♣", S="♠", H="♥", D="♦")[s])
    b = g.bounds
    k = h / 1050
    return affinity.affine_transform(
        g, [k, 0, 0, k, cx - (b[0] + b[2]) / 2 * k, cy - (b[1] + b[3]) / 2 * k]
    )


def text(s, x, y, size, italic=False, track=-0.02):
    out = []
    fn = "InstrumentSerif-Italic.ttf" if italic else "InstrumentSerif-Regular.ttf"
    for ch in s:
        if ch == " ":
            x += size * 0.22
            continue
        g, w, u = glyph(fn, ch)
        k = size / u
        out.append(affinity.affine_transform(g, [k, 0, 0, k, x, y]))
        x += w * k + track * size
    return out, x


def rings(g):
    for p in getattr(g, "geoms", [g]):
        if p.is_empty:
            continue
        yield np.array(p.exterior.coords)
        for i in p.interiors:
            yield np.array(i.coords)


class Scene:
    def __init__(self, dissolve, seed=7, mid=FOREST, line=None, amp=1.0):
        self.d0 = dissolve
        self.r = np.random.default_rng(seed)
        self.ph = self.r.uniform(0, 6.28, 12)
        self.mid = mid
        self.amp = amp
        self.P = []
        self.D = []
        self.C = []
        self.sz = []
        self.back = []
        self.lines = []
        self.fills = []
        self.polys = []
        self.free = []
        self.th = set()
        self.over = []
        self.midf = lambda x: mid

    def noise(self, x, y, k=0):
        q = self.ph[k : k + 4]
        return (
            np.sin(x / 83 + q[0] + y / 61)
            + np.sin(y / 47 + q[1] - x / 139)
            + 0.6 * np.sin(x / 37 + q[2])
            + 0.5 * np.sin(y / 29 + q[3] + x / 53)
        ) / 3.1

    def d(self, x, y):
        return float(np.clip(self.d0(x + 55 * self.noise(x, y, 0), y), 0, 1))

    def move(self, x, y, d, jit):
        a = d**1.5 * self.amp
        side = 1 if x < W / 2 else -1
        return np.array(
            [
                x + a * (60 * self.noise(x, y, 2) + jit[0] * 44 + side * 70 * d),
                y
                + a * (62 * self.noise(x, y, 6) + jit[1] * 44)
                - (y - CY) * 0.25 * d * d,
            ]
        )

    def node(self, p, c, size, d):
        self.P.append(p)
        self.C.append(c)
        self.sz.append(size)
        self.D.append(d)
        return len(self.P) - 1

    def shape(
        self,
        g,
        color,
        step=34,
        w=2.6,
        facets=True,
        visible=None,
        nodes=1.0,
        dmul=1.0,
        inner=None,
        register=True,
        corner=32,
    ):
        """visible: polygon that hides this shape'self lines (a card in front)."""
        if register:
            self.polys.append((g, color, facets))
        for ring in rings(g):
            ls = LineString(ring)
            L = ls.length
            # dense resample, then pick nodes: corners first, then even spacing
            n = max(12, int(L / 3))
            Q = np.array(
                [ls.interpolate(i / n, normalized=True).coords[0] for i in range(n)]
            )
            k = 2
            a = Q - np.roll(Q, k, 0)
            b = np.roll(Q, -k, 0) - Q
            ang = np.degrees(
                np.abs(
                    np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
                )
            )
            idx = []
            for i in np.argsort(-ang):
                if ang[i] < corner:
                    break
                if all(
                    min(abs(i - j), n - abs(i - j)) * L / n > max(5, step * 0.3)
                    for j in idx
                ):
                    idx.append(int(i))
            if not idx:
                idx = [0]
            idx.sort()
            full = []
            for a_, b_ in zip(idx, idx[1:] + [idx[0] + n]):
                m = max(1, round((b_ - a_) * L / n / step))
                full += [a_ + (b_ - a_) * q / m for q in range(m)]
            idx = [int(round(i)) % n for i in full]
            info = []
            for i in idx:
                x, y = Q[i]
                d = self.d(x, y) * dmul
                p = self.move(x, y, d, self.r.normal(size=2))
                hid = visible is not None and visible.contains(Point(x, y))
                info.append((i, d, p, hid))
                if not hid or d > 0.45:
                    self.node(
                        p,
                        mix(color, self.midf(x), ss(0.4, 0.95, d)),
                        (3.1 + 1.5 * self.r.random() * d) * nodes,
                        d,
                    )
            for (i, d1, p1, h1), (j, d2, p2, h2) in zip(info, info[1:] + info[:1]):
                if j <= i:
                    j += n
                dm = (d1 + d2) / 2
                flat = ss(0.12, 0.55, dm)
                if dm > 0.62 and self.r.random() < (dm - 0.62) * 1.9:
                    continue
                pts = []
                for q in range(i, j + 1):
                    t = (q - i) / max(1, j - i)
                    o = Q[q % n]
                    disp = (p1 - Q[i % n]) * (1 - t) + (p2 - Q[j % n]) * t
                    ch = Q[i % n] * (1 - t) + Q[j % n] * t
                    pts.append((o * (1 - flat) + ch * flat) + disp)
                if flat >= 1:
                    pts = [pts[0], pts[-1]]
                segs = [np.array(pts)]
                if visible is not None and dm < 0.5 and len(pts) > 1:
                    r_ = LineString(pts).difference(visible)
                    segs = [
                        np.array(q.coords)
                        for q in getattr(r_, "geoms", [r_])
                        if not q.is_empty
                    ]
                elif visible is not None and (h1 or h2):
                    continue
                for sg in segs:
                    self.lines.append(
                        (
                            sg,
                            mix(color, self.midf(Q[i % n][0]), ss(0.4, 0.95, dm)),
                            w * (1 - 0.62 * ss(0.1, 0.85, dm)),
                            1 - 0.35 * ss(0.3, 1, dm),
                        )
                    )
        if inner:
            b = g.bounds
            for _ in range(inner):
                for _ in range(60):
                    x = self.r.uniform(b[0], b[2])
                    y = self.r.uniform(b[1], b[3])
                    if g.buffer(-step * 0.3).contains(Point(x, y)):
                        break
                else:
                    continue
                d = self.d(x, y) * dmul
                p = self.move(x, y, d, self.r.normal(size=2))
                self.node(
                    p,
                    mix(color, self.midf(x), ss(0.4, 0.95, d)),
                    2.2 + 2 * d * self.r.random(),
                    d,
                )

    def thread(self, x0, x1, n, half=34):
        """A thin run of linked nodes between crisp shapes."""
        for k in range(n):
            x = x0 + (x1 - x0) * (k + 0.5) / n + self.r.normal() * 7
            y = (
                CY
                + (1 if k % 2 else -1) * self.r.uniform(0.25, 1) * half
                + 10 * math.sin(x / 60)
            )
            self.th.add(
                self.node(np.array([x, y]), self.midf(x), self.r.uniform(1.8, 4.2), 0.8)
            )

    def ghost(self, g, color, op=0.16):
        for q in rings(g):
            self.over.insert(
                0,
                f'<path d="M{"L".join(f"{a:.1f} {b:.1f}" for a, b in q)}Z" stroke="{color}" stroke-width="1.1" opacity="{op}"/>',
            )

    def dense(
        self,
        g,
        color,
        gap=6,
        rim=7,
        r=(1.1, 1.9),
        lw=0.8,
        op=0.6,
        jit=0.0,
        chords=0,
        hook=24,
        big=0.06,
        reach=2.5,
        halo=0,
        spread=9,
    ):
        """A shape made only of packed graph nodes and the lines between them."""
        lines = []
        dots = []
        for p_ in getattr(g, "geoms", [g]):
            V = []
            for q in rings(p_):
                ls = LineString(q)
                L = ls.length
                if rim:
                    for k in range(max(4, int(L / rim))):
                        z = (
                            np.array(
                                ls.interpolate(
                                    (k + 0.5 * self.r.random()) / max(4, int(L / rim)),
                                    normalized=True,
                                ).coords[0]
                            )
                            + self.r.normal(size=2) * jit
                        )
                        if not V or np.min(np.hypot(*(np.array(V) - z).T)) > rim * 0.45:
                            V.append(z)
                for k in range(
                    int(L / hook)
                ):  # sparse invisible anchors tie the letter to the big mesh
                    z = np.array(
                        ls.interpolate(
                            (k + 0.5) / int(L / hook), normalized=True
                        ).coords[0]
                    )
                    self.node(z, color(z[0]) if callable(color) else color, 0, 0.62)
                    V.append(z)
            b = p_.bounds
            inner = prep(p_.buffer(-0.5 if not rim else -gap * 0.3))
            miss = 0
            while miss < 900:
                z = np.array([self.r.uniform(b[0], b[2]), self.r.uniform(b[1], b[3])])
                if inner.contains(Point(z)) and (
                    not V or np.min(np.hypot(*(np.array(V) - z).T)) > gap * 0.8
                ):
                    V.append(z)
                    miss = 0
                else:
                    miss += 1
            V = np.array(V)
            ok = prep(p_.buffer(1.1 + jit))
            E = set()
            for t in Delaunay(V).simplices:
                for i in range(3):
                    E.add(tuple(sorted((int(t[i]), int(t[i - 1])))))
            for i, j in E:
                if np.hypot(*(V[i] - V[j])) < gap * reach and ok.contains(
                    LineString([V[i], V[j]])
                ):
                    lines.append((V[i], V[j], lw, op * self.r.uniform(0.7, 1.15)))
            n = 0
            tr = 0
            while n < chords * len(V) and tr < chords * len(V) * 25:
                tr += 1
                i, j = self.r.integers(len(V), size=2)
                q = np.hypot(*(V[i] - V[j]))
                if gap * 1.6 < q < gap * 9 and ok.contains(LineString([V[i], V[j]])):
                    lines.append((V[i], V[j], lw * 0.75, op * 0.7))
                    n += 1
            # haze: nodes thinning out with distance, each tied back to the letter
            T = cKDTree(V)
            solid = prep(p_)
            made = 0
            for _ in range(int(halo * len(V) * 8)):
                if made >= halo * len(V):
                    break
                z = V[self.r.integers(len(V))] + self.r.normal(size=2) * spread
                if solid.contains(Point(z)) or T.query(z)[0] < 3:
                    continue
                q, jj = T.query(z, k=int(self.r.integers(2, 5)))
                fade = math.exp(-T.query(z)[0] / (spread * 1.3))
                for u in jj:
                    lines.append((z, V[u], lw * 0.8, op * 0.75 * fade))
                self.over.append(
                    f'<circle cx="{z[0]:.1f}" cy="{z[1]:.1f}" r="{self.r.uniform(0.8, 1.5):.2f}" fill="{color(z[0]) if callable(color) else color}" opacity="{0.35 + 0.5 * fade:.2f}"/>'
                )
                made += 1
            for v in V:
                dots.append(
                    (v, self.r.uniform(*r) if self.r.random() > big else r[1] * 1.55)
                )

        def col(x):
            return color(x) if callable(color) else color

        for a, b, w, o in lines:
            self.over.append(
                f'<path d="M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}" stroke="{col(a[0])}" stroke-width="{w:.2f}" opacity="{min(1, o):.2f}"/>'
            )
        for v, z in dots:
            self.over.append(
                f'<circle cx="{v[0]:.1f}" cy="{v[1]:.1f}" r="{z:.2f}" fill="{col(v[0])}"/>'
            )

    def band(
        self,
        n,
        x0,
        x1,
        center,
        half,
        avoid=None,
        mind=0.3,
        size=(1.8, 6.2),
        gap=17,
        trickle=0,
    ):
        pts = [p for p in self.P]
        tries = 0
        k = 0
        while k < n and tries < n * 60:
            tries += 1
            x = self.r.uniform(x0, x1)
            hw = half(x)
            y = center(x) + self.r.normal() * hw * 0.5
            if not 14 < y < H - 14:
                continue
            d = self.d(x, y)
            if self.r.random() > max(trickle, ss(mind, 0.95, d)):
                continue
            if d < 0.5 and any(
                g.buffer(10).contains(Point(x, y)) for g, _, _ in self.polys
            ):
                continue
            if avoid is not None and avoid.contains(Point(x, y)):
                continue
            p = np.array([x, y])
            if pts and np.min(np.hypot(*(np.array(pts) - p).T)) < gap:
                continue
            pts.append(p)
            big = self.r.random() ** 3.2
            self.free.append(
                self.node(
                    p, self.midf(x), size[0] + big * (size[1] - size[0]), max(d, 0.62)
                )
            )
            k += 1

    def svg(
        self,
        center,
        half,
        bg=PAPER,
        tint=lambda x: None,
        lmax=118,
        mesh=0.62,
        keep=0.9,
        fill=0.13,
        back=46,
        dust=420,
        core=150,
        avoid=None,
        extra="",
        inmesh=0.5,
        light="#f9f8f3",
        edge="#eeebe1",
        under="",
        quiet=None,
    ):
        P = np.array(self.P)
        D = np.array(self.D)
        r = self.r
        o = []

        def f(v):
            return f"{v:.1f}"

        def col(x, base):
            return tint(x) or base

        def ln(a, b, c, w, op):
            o.append(
                f'<path d="M{f(a[0])} {f(a[1])}L{f(b[0])} {f(b[1])}" stroke="{c}" stroke-width="{w:.2f}" opacity="{op:.2f}"/>'
            )

        def hit(a, b):
            return avoid is not None and avoid.intersects(LineString([a, b]))

        # far layer: big pale nodes on long pale lines
        B = []
        for _ in range(back * 20):
            if len(B) >= back:
                break
            x = r.uniform(-20, W + 20)
            y = center(x) + r.normal() * half(x) * 0.95
            d = self.d(x, y)
            if (
                r.random() < ss(0.35, 0.95, d)
                and 24 < y < H - 24
                and not (quiet is not None and quiet.buffer(8).contains(Point(x, y)))
                and (not B or np.min(np.hypot(*(np.array(B) - [x, y]).T)) > 48)
            ):
                B.append((x, y))
        if B:
            T = cKDTree(B)
            for i, b in enumerate(B):
                dd, jj = T.query(b, k=min(4, len(B)))
                for q, j in zip(dd[1:], jj[1:]):
                    if q < 330:
                        ln(b, B[j], mix(bg, col(b[0], self.mid), 0.27), 1.5, 0.8)
                o.append(
                    f'<circle cx="{f(b[0])}" cy="{f(b[1])}" r="{r.uniform(6, 12):.1f}" fill="{mix(bg, col(b[0], self.mid), r.uniform(0.17, 0.3))}"/>'
                )
        # dense core strands
        F = [i for i in range(len(P)) if D[i] > 0.72]
        for _ in range(core * 6):
            if core <= 0 or len(F) < 4:
                break
            i, j = r.choice(F, 2, replace=False)
            q = np.hypot(*(P[i] - P[j]))
            if (
                120 < q < 330
                and abs(P[i][1] - center(P[i][0])) < half(P[i][0]) * 0.62
                and abs(P[j][1] - center(P[j][0])) < half(P[j][0]) * 0.62
                and not hit(P[i], P[j])
            ):
                ln(P[i], P[j], col(P[i][0], self.mid), 0.7, 0.3)
                core -= 1
        # shared mesh
        tri = Delaunay(P)
        E = set()
        polys = [(g.buffer(1.5), c, fc) for g, c, fc in self.polys]

        def inside(m):
            return next(
                (k for k, (g, c, fc) in enumerate(polys) if g.contains(Point(*m))), None
            )

        for t in tri.simplices:
            a = P[t]
            m = a.mean(0)
            dm = D[t].mean()
            L = max(np.hypot(*(a[i] - a[i - 1])) for i in range(3))
            if L < lmax * 1.1:
                k = inside(m)
                pr = (
                    fill * ss(0.4, 0.9, dm)
                    if k is None
                    else (0.22 if polys[k][2] and dm < 0.75 else fill * dm)
                )
                if r.random() < pr and not (
                    avoid is not None and avoid.intersects(Polygon(a))
                ):
                    c = (
                        col(m[0], self.mid)
                        if k is None
                        else mix(polys[k][1], self.midf(m[0]), ss(0.4, 0.95, dm))
                    )
                    o.append(
                        f'<path d="M{" L".join(f(q[0]) + " " + f(q[1]) for q in a)}Z" fill="{c}" opacity="{r.uniform(0.06, 0.2):.2f}"/>'
                    )
            for i in range(3):
                E.add(tuple(sorted((int(t[i]), int(t[i - 1])))))
        for i, j in sorted(E):
            a, b = P[i], P[j]
            L = np.hypot(*(a - b))
            dm = (D[i] + D[j]) / 2
            m = (a + b) / 2
            k = inside(m)
            if k is None and L > lmax * (0.75 + 0.6 * dm):
                continue
            if k is not None and dm < 0.8:
                if not polys[k][2]:
                    continue
                ln(
                    a,
                    b,
                    mix(polys[k][1], self.midf(m[0]), ss(0.4, 0.95, dm)),
                    0.9,
                    inmesh * (1 - 0.1 * dm),
                )
                continue
            v = ss(0.22, 0.62, min(D[i], D[j]) * 0.6 + dm * 0.4)
            if (i in self.th or j in self.th) and L < 95:
                v = 1
            if quiet is not None and quiet.contains(Point(*m)):
                v *= 0.42
            if v < 0.04 or r.random() > keep or hit(a, b):
                continue
            ln(
                a,
                b,
                mix(self.C[i], self.C[j], 0.5) if dm < 0.8 else col(m[0], self.mid),
                1.15,
                mesh * v,
            )
        # outlines
        for sg, c, w, op in self.lines:
            if len(sg) < 2 or (quiet is not None and quiet.intersects(LineString(sg))):
                continue
            cc = c
            o.append(
                f'<path d="M{"L".join(f(q[0]) + " " + f(q[1]) for q in sg)}" stroke="{cc}" stroke-width="{w:.2f}" opacity="{op:.2f}"/>'
            )
        o += self.over
        # dust
        for _ in range(dust * 12):
            if dust <= 0:
                break
            x = r.uniform(0, W)
            y = center(x) + r.normal() * half(x) * 0.72
            d = self.d(x, y)
            if (
                r.random() < ss(0.3, 0.95, d) * 0.8
                and 8 < y < H - 8
                and not (
                    (quiet or avoid) is not None
                    and (quiet or avoid).contains(Point(x, y))
                )
            ):
                o.append(
                    f'<circle cx="{f(x)}" cy="{f(y)}" r="{r.choice([0.9, 1.2, 1.7, 2.3], p=[0.3, 0.35, 0.25, 0.1])}" fill="{col(x, self.mid)}" opacity="{r.uniform(0.3, 0.8):.2f}"/>'
                )
                dust -= 1
        for p, c, z, d in zip(P, self.C, self.sz, D):
            if z > 0:
                o.append(
                    f'<circle cx="{f(p[0])}" cy="{f(p[1])}" r="{z:.1f}" fill="{c if d < 0.8 else col(p[0], c)}"/>'
                )
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" fill="none" stroke-linecap="round" stroke-linejoin="round"><defs><radialGradient id="g" cx=".5" cy=".5" r=".62"><stop offset="0" stop-color="{light}"/><stop offset=".55" stop-color="{bg}"/><stop offset="1" stop-color="{edge}"/></radialGradient></defs><rect width="{W}" height="{H}" fill="url(#g)"/>{under}{"".join(o)}{extra}</svg>'
