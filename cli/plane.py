"""Integer point sets and convex chains with a cyclic area coordinate."""

from dataclasses import asdict, dataclass
from itertools import combinations
from math import comb, gcd, isqrt
from pathlib import Path
from string import Template

from contract import require
from identify import identify, valid_probe
from indexed import Plan
from series_product import prime
from state_summary import samples


def independent(points, x, y):
    directions = set()
    for a, b in points:
        u, v = x - a, y - b
        g = gcd(u, v)
        if not g:
            return False
        if u < 0 or (u == 0 and v < 0):
            g = -g
        direction = (u // g, v // g)
        if direction in directions:
            return False
        directions.add(direction)
    return True


def general_position(points):
    return all(independent(points[:i], x, y) for i, (x, y) in enumerate(points))


def draw_points(n, bx, by, rng, trial):
    x0, x1 = bx
    y0, y1 = by
    width = min(x1 - x0, y1 - y0) + 1
    if trial >= 2 or width < n:
        points = []
        for _ in range(n):
            for _ in range(128):
                x, y = rng.randint(*bx), rng.randint(*by)
                if independent(points, x, y):
                    points.append((x, y))
                    break
            else:
                break
        if len(points) == n:
            return points
    # A parabola over a prime field has no collinear triple. Integer
    # collinearity would imply collinearity after the reduction.
    p = max(2, n)
    while p <= width and any(p % d == 0 for d in range(2, isqrt(p) + 1)):
        p += 1
    require(p <= width or n <= 1, "coordinate bounds too narrow to construct points in general position")
    if trial == 1:
        return [(x1 - i, y1 - i * i % p) for i in range(n)]
    return [(x0 + i, y0 + i * i % p) for i in range(n)]


def determinant(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def hull(points):
    def chain(seq):
        out = []
        for v in seq:
            while len(out) >= 2 and determinant(out[-2], out[-1], v) < 0:
                out.pop()
            out.append(v)
        return out[:-1]

    return chain(points) + chain(reversed(points))


@dataclass(frozen=True)
class HullSeries:
    size: str
    points: str
    x: str
    y: str
    mod: int
    kernel: tuple
    vertex: int
    interior: int

    def describe(self):
        return dict(topology="convex chains", operator="cyclic area sum", **asdict(self))

    def evaluate(self, obj):
        ps = sorted((v[self.x], v[self.y]) for v in obj[self.points])
        ans = 0
        for count in range(3, len(ps) + 1):
            for selected in combinations(ps, count):
                p = hull(selected)
                area = sum(determinant(p[0], p[i - 1], p[i]) for i in range(2, len(p)))
                ans += (
                    self.kernel[area % len(self.kernel)]
                    * pow(self.vertex, len(p) - 3, self.mod)
                    * pow(self.interior, count - len(p), self.mod)
                )
        return ans % self.mod

    def bounded_evaluate(self, obj):
        if obj[self.size] <= 11:
            return self.evaluate(obj)

    def plans(self, s):
        n = s.fields[self.size]["max"]
        d = len(self.kernel)
        spec = s.fields[self.points]["element"]["fields"]
        dx, dy = (spec[key]["max"] - spec[key]["min"] for key in (self.x, self.y))
        if max(dx, dy, 2 * dx * dy) >= 1 << 63 or n >= 1 << 20:
            return
        yield Plan(
            "convex-chains",
            "O(D N⁴)",
            6 * n * comb(n, 3) + (3 * d + 2) * comb(n, 4) + n * n * d,
            (d + 3) * n * n,
            4 * (d + 3) * n * n + 96 * n + s.input_bytes() + 65536,
            "modint",
            (
                "no three points collinear",
                "independent choices inside the convex hull",
            ),
        )

    def cpp(self, plan):
        return Template(Path(__file__).with_name("plane.cpp.in").read_text()).substitute(
            mod=self.mod,
            d=len(self.kernel),
            kernel=", ".join(map(str, self.kernel)),
            n=self.size,
            points=self.points,
            x=self.x,
            y=self.y,
            inner=(self.interior + 1) % self.mod,
            vertex=self.vertex,
        )


def infer_hull(s, oracle, seed, log):
    rule = next((r for r in s.domain.constraints if r["kind"] == "noncollinear"), None)
    if not rule or len(s.fields) != 2 or s.kind != "modular" or s.shifted:
        return []
    a, x, y = (rule[k] for k in ("array", "x", "y"))
    f = s.fields[a]
    mod = s.output["modulus"]
    n = f["length"]
    lo, hi = s.small_bounds(n)
    if len(f["element"]["fields"]) != 2 or lo > 3 or not 5 <= hi <= 13 or mod >= 1 << 31 or not prime(mod):
        return []

    bx, by = (s.small_bounds(a + "[$i]." + k) for k in (x, y))
    if bx[1] - bx[0] < 2 or by[1] - by[0] < 6:
        return []

    def point(ps):
        return {n: len(ps), a: [{x: bx[0] + i, y: by[0] + j} for i, j in ps]}

    # A triangle isolates one coefficient of the cyclic area kernel.
    values = []
    for t in range(1, min(16, by[1] - by[0]) + 1):
        obj = point([(0, 0), (1, 0), (0, t)])
        if not valid_probe(s, obj):
            return []
        values.append(oracle.ask(obj))
    d = next((i for i in range(1, len(values) // 2 + 1) if values[:-i] == values[i:]), None)
    if not d or not any(values):
        return []
    kernel = (values[d - 1], *values[: d - 1])
    t = next((j for j in range(3, len(values) + 1) if kernel[j % d]), None)
    if t is None:
        return []

    def isolate(ps):
        obj = point(ps)
        if not valid_probe(s, obj):
            return
        # Subtract all proper nonzero subsets. The two configurations
        # have the same doubled area, but different hull sizes.
        sub = sum(kernel[abs(determinant(*tri)) % d] for tri in combinations(ps, 3))
        return (oracle.ask(obj) - sub) * pow(kernel[t % d], -1, mod) % mod

    vertex = isolate([(0, 0), (1, 0), (1, 1), (0, t - 1)])
    interior = isolate([(0, 0), (1, 0), (2, t), (1, 1)])
    if vertex is None or interior is None:
        return []
    model = HullSeries(n, a, x, y, mod, kernel, vertex, interior)
    if not any(model.plans(s)):
        return []
    return identify(s, oracle, [model], samples(s, seed), log)
