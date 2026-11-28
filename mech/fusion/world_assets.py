"""Autodesk Fusion script: the object kit for the Monitor's 3D world (docs/monitor/), see PLAN_MONITOR_WORLD.md 3b.

Run inside Fusion through its local MCP server (or Utilities > Scripts and Add-Ins with a shim that calls run()).
It builds, in a new direct-modelling design, one component per part and one body per role, then writes:
  docs/models/world/<part>_<role>.stl   binary STL, Fusion document units (the page scales by size_m)
  docs/models/world/manifest.json       parts, roles, files, real size in metres, triangle count per file and the
                                        triangle budget, the object group and what decides each part in the data
  mech/fusion/world_assets.f3d          the design

Parts: overhead poles (3, 2 and 1 phase, dead-end with guy, tap with two crossarms, riser to cable), underground
kit (pad-mount transformer, pad-mounted switchgear, cable pit cover), substation fence panel, gate and gantry,
six building kinds (rural house, house, shop, apartment, office, factory), trees (broadleaf, conifer, bush), bird
(body and two separate wings so the page can flap them), street light, car and small truck.

Every dimension is a round illustrative value for presentation, not a study number and not a model of any real
product. Up axis is z. Windows are continuous glazing strips, not single panes, and round parts are faceted
(octagonal prisms and frusta, an 18-face ball) so that every part stays inside its triangle budget.
"""
import json
import math
import os

import adsk.core
import adsk.fusion

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (mech/fusion/ -> ..)
OUT = os.path.join(ROOT, "docs", "models", "world")
SRC = os.path.join(ROOT, "mech", "fusion", "world_assets.f3d")
CM = 100.0  # Fusion's internal unit is the centimetre; parts are written in metres
OCT = 45.0  # facet step for round parts: two square sections 45 degrees apart give an octagon

tbm = None

# Round parts are built faceted on purpose: Fusion's STL mesher splits true cylinders and spheres into hundreds or
# thousands of triangles even at its coarsest settings (measured 28/11: 3 spheres -> 15,764 triangles), which breaks
# the triangle budget. Octagonal prisms, octagonal frusta and a three-cube "ball" keep every part inside it.


def _v(*a):
    return adsk.core.Vector3D.create(*a)


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = math.sqrt(_dot(a, a)) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def _rot(v, axis, deg):
    """Rotate vector v about unit axis by deg degrees (Rodrigues)."""
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return _add(_add(_mul(v, c), _mul(_cross(axis, v), s)), _mul(axis, _dot(axis, v) * (1 - c)))


def _basis(a):
    """Two unit vectors perpendicular to unit vector a and to each other."""
    h = (0.0, 0.0, 1.0) if abs(a[2]) < 0.9 else (1.0, 0.0, 0.0)
    e1 = _norm(_cross(a, h))
    return e1, _cross(a, e1)


def obox(c, u, v, lu, lv, lw):
    """Box centred at c (metres) with edges along unit vectors u, v and u x v."""
    return tbm.createBox(adsk.core.OrientedBoundingBox3D.create(adsk.core.Point3D.create(c[0] * CM, c[1] * CM, c[2] * CM),
                                                                _v(*u), _v(*v), lu * CM, lv * CM, lw * CM))


def P(x, y, z):
    return adsk.core.Point3D.create(x * CM, y * CM, z * CM)


def box(cx, cy, z0, lx, ly, lz, rot_x=0.0):
    """Box with its base centre at (cx, cy, z0); rot_x tilts it about the X axis (degrees)."""
    a = math.radians(rot_x)
    up = (0.0, -math.sin(a), math.cos(a))
    return obox(_add((cx, cy, z0), _mul(up, lz / 2)), (1.0, 0.0, 0.0), (0.0, math.cos(a), math.sin(a)), lx, ly, lz)


def union(bodies):
    acc = bodies[0]
    for b in bodies[1:]:
        tbm.booleanOperation(acc, b, adsk.fusion.BooleanTypes.UnionBooleanType)
    return acc


def cut(target, tool):
    tbm.booleanOperation(target, tool, adsk.fusion.BooleanTypes.DifferenceBooleanType)
    return target


def inter(target, tool):
    tbm.booleanOperation(target, tool, adsk.fusion.BooleanTypes.IntersectionBooleanType)
    return target


def _square_frustum(p0, p1, r0, r1, e1, e2):
    """Square-section frustum from p0 (half-width r0) to p1 (half-width r1); sides face +-e1, +-e2."""
    ax = _sub(p1, p0); L = math.sqrt(_dot(ax, ax)); a = _norm(ax)
    rm = max(r0, r1)
    body = obox(_mul(_add(p0, p1), 0.5), a, e1, L, 2 * rm, 2 * rm)
    if abs(r0 - r1) < 1e-9:
        return body
    big = 10 * (L + rm)
    for d, other in ((e1, e2), (_mul(e1, -1), e2), (e2, e1), (_mul(e2, -1), e1)):
        q0, q1 = _add(p0, _mul(d, r0)), _add(p1, _mul(d, r1))
        side = _norm(_sub(q1, q0))
        n = _norm(_add(_mul(d, L), _mul(a, r0 - r1)))            # outward normal of this slanted side
        cut(body, obox(_add(_mul(_add(q0, q1), 0.5), _mul(n, big / 2)), side, other, big, big, big))
    return body


def rod(p0, p1, r0, r1=None):
    """Octagonal prism (or frustum when r1 differs) between two points in metres, any direction."""
    r1 = r0 if r1 is None else max(r1, 0.002)
    a = _norm(_sub(p1, p0)); e1, e2 = _basis(a)
    f1 = _square_frustum(p0, p1, r0, r1, e1, e2)
    g1, g2 = _rot(e1, a, OCT), _rot(e2, a, OCT)
    return inter(f1, _square_frustum(p0, p1, r0, r1, g1, g2))


def cyl(x, y, z0, z1, r0, r1=None):
    return rod((x, y, z0), (x, y, z1), r0, r1)


def sphere(x, y, z, r):
    """Faceted ball: a cube cut by the same cube turned 45 degrees about z, about x and about y (26 faces)."""
    c, X, Y, Z = (x, y, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    b = obox(c, X, Y, 2 * r, 2 * r, 2 * r)
    inter(b, obox(c, _rot(X, Z, 45), _rot(Y, Z, 45), 2 * r, 2 * r, 2 * r))
    inter(b, obox(c, X, _rot(Y, X, 45), 2 * r, 2 * r, 2 * r))
    inter(b, obox(c, _rot(X, Y, 45), Y, 2 * r, 2 * r, 2 * r))
    return b


def gable(cx, cy, z0, lx, ly, rise):
    """Triangular roof prism along X: a block with both slopes cut away."""
    blk = box(cx, cy, z0, lx, ly, rise)
    ang = math.degrees(math.atan2(rise, ly / 2))
    big = 4 * max(ly, rise)
    for s in (1, -1):
        cut(blk, box(cx, cy + s * ly / 4, z0 + rise / 2, lx * 1.5, big, big, rot_x=-s * ang))
    return blk


def glazing(cx, cy, lx, ly, z, h, depth=0.06, inset=0.6):
    """Continuous glass strip just proud of all four walls of a lx by ly block (4 thin boxes)."""
    return union([box(cx, cy - ly / 2 - depth / 2, z, lx - 2 * inset, depth, h), box(cx, cy + ly / 2 + depth / 2, z, lx - 2 * inset, depth, h),
                  box(cx - lx / 2 - depth / 2, cy, z, depth, ly - 2 * inset, h), box(cx + lx / 2 + depth / 2, cy, z, depth, ly - 2 * inset, h)])


def pin_insulator(x, y, z):
    """Pin insulator on a crossarm: square stem and one octagonal shed (small on screen, so kept light)."""
    return union([box(x, y, z, 0.06, 0.06, 0.26), cyl(x, y, z + 0.1, z + 0.14, 0.08)])


def strain_insulator(x, y0, y1, z):
    """Horizontal strain (dead-end) insulator string along y, with three sheds."""
    parts = [box(x, (y0 + y1) / 2, z - 0.025, 0.05, abs(y1 - y0), 0.05)]
    for k in range(2):
        y = y0 + (y1 - y0) * (k + 1) / 3
        parts.append(rod((x, y - 0.015, z), (x, y + 0.015, z), 0.075))
    return union(parts)


def pole_wood(h=12.0):
    return cyl(0, 0, 0, h, 0.15, 0.11)


def neutral_spool(z=9.4):
    return union([box(0, -0.13, z, 0.06, 0.12, 0.08), box(0, -0.2, z - 0.05, 0.08, 0.08, 0.17)])


def build_parts():
    """{name: (roles {role: temp body}, size_m [x, y, z], group, kind, rule, budget triangles)}"""
    parts = {}

    # ---------- overhead ----------
    parts["pole_3ph"] = ({"wood": union([pole_wood(), box(0, 0, 11.1, 2.4, 0.09, 0.11), box(-0.45, 0, 10.35, 0.05, 0.05, 0.9), box(0.45, 0, 10.35, 0.05, 0.05, 0.9)]),
                          "ins": union([pin_insulator(dx, 0, 11.21) for dx in (-1.05, 0.0, 1.05)] + [neutral_spool()])},
                         [2.4, 0.4, 12.0], "overhead", "data", "edge_phases = 3", 400)
    parts["pole_2ph"] = ({"wood": union([pole_wood(), box(0, 0, 11.1, 1.5, 0.09, 0.11)]),
                          "ins": union([pin_insulator(dx, 0, 11.21) for dx in (-0.6, 0.6)] + [neutral_spool()])},
                         [1.5, 0.4, 12.0], "overhead", "data", "edge_phases = 2", 300)
    parts["pole_1ph"] = ({"wood": union([pole_wood(), box(0, 0.12, 11.7, 0.08, 0.2, 0.08)]),
                          "ins": union([pin_insulator(0, 0.18, 11.78), neutral_spool()])},
                         [0.4, 0.5, 12.05], "overhead", "data", "edge_phases = 1", 250)
    parts["pole_deadend"] = ({"wood": union([pole_wood(), box(0, -0.11, 11.1, 2.4, 0.09, 0.11), box(0, 0.11, 11.1, 2.4, 0.09, 0.11)]),
                              "ins": union([strain_insulator(dx, 0.16, 0.9, 11.16) for dx in (-1.05, 0.0, 1.05)]),
                              "guy": union([rod((0, -0.1, 10.9), (0, -6.0, 0.2), 0.012), box(0, -6.0, -0.05, 0.4, 0.4, 0.25)])},
                             [2.4, 7.0, 12.0], "overhead", "derived", "end of a line (bus with one branch) or a turn of more than 30 degrees", 500)
    parts["pole_tap"] = ({"wood": union([pole_wood(), box(0, 0, 11.1, 2.4, 0.09, 0.11), box(0, 0, 10.2, 0.09, 2.4, 0.11)]),
                          "ins": union([pin_insulator(dx, 0, 11.21) for dx in (-1.05, 0.0, 1.05)] + [pin_insulator(0, dy, 10.31) for dy in (-1.05, 1.05)])},
                         [2.4, 2.4, 12.0], "overhead", "derived", "bus with three or more branches", 500)
    parts["pole_riser"] = ({"wood": union([pole_wood(), box(0, 0, 11.1, 2.4, 0.09, 0.11), box(0, -0.35, 9.3, 1.4, 0.08, 0.1)]),
                            "ins": union([pin_insulator(dx, 0, 11.21) for dx in (-1.05, 0.0, 1.05)]
                                         + [union([box(dx, -0.35, 9.4, 0.08, 0.08, 0.4), cyl(dx, -0.35, 9.55, 9.59, 0.09)]) for dx in (-0.5, 0.0, 0.5)]),
                            "conduit": union([cyl(0, -0.25, 0, 8.6, 0.07), rod((0, -0.25, 8.6), (0, -0.35, 9.3), 0.07)])},
                           [2.4, 0.6, 12.0], "underground", "derived", "bus joining an overhead section to a cable section (line code with 'ug')", 500)

    # ---------- underground ----------
    parts["padmount_tx"] = ({"pad": box(0, 0, 0, 2.3, 2.1, 0.15),
                             "cab": union([box(0, 0, 0.15, 1.8, 1.6, 1.3), box(0, 0, 1.45, 1.9, 1.7, 0.06), box(0, -0.81, 0.3, 1.5, 0.03, 0.9)])},
                            [2.3, 2.1, 1.51], "underground", "derived", "edge_kind T on a cable section", 200)
    parts["ug_switchgear"] = ({"pad": box(0, 0, 0, 2.9, 1.7, 0.15),
                               "cab": union([box(0, 0, 0.15, 2.6, 1.4, 1.45), box(0, 0, 1.6, 2.7, 1.5, 0.06), box(-0.62, -0.71, 0.3, 1.1, 0.03, 1.05), box(0.62, -0.71, 0.3, 1.1, 0.03, 1.05)])},
                              [2.9, 1.7, 1.66], "underground", "derived", "edge_kind S on a cable section", 200)
    parts["cable_pit"] = ({"cover": union([cyl(0, 0, 0, 0.05, 0.55), cyl(0, 0, 0.05, 0.08, 0.45)])},
                          [1.1, 1.1, 0.08], "underground", "illustration", "spaced along cable sections", 120)

    # ---------- source: substation surroundings (the transformer itself is substation.glb) ----------
    parts["sub_fence"] = ({"fence": union([box(-1.5, 0, 0, 0.07, 0.07, 2.4), box(1.5, 0, 0, 0.07, 0.07, 2.4), box(0, 0, 0.1, 3.0, 0.02, 2.0), box(0, 0, 2.3, 3.0, 0.05, 0.05)])},
                          [3.1, 0.1, 2.4], "source", "illustration", "repeated around head_bus", 100)
    parts["sub_gate"] = ({"fence": union([cyl(-3.0, 0, 0, 2.5, 0.07), cyl(3.0, 0, 0, 2.5, 0.07), box(-1.5, 0, 0.1, 2.9, 0.03, 2.0), box(1.5, 0, 0.1, 2.9, 0.03, 2.0)])},
                         [6.2, 0.2, 2.5], "source", "illustration", "one gate on the side facing the feeder", 150)
    parts["sub_gantry"] = ({"steel": union([box(-6, 0, 0, 0.45, 0.45, 10.0), box(6, 0, 0, 0.45, 0.45, 10.0), box(0, 0, 9.5, 12.45, 0.4, 0.5)]),
                            "ins": union([union([box(dx, 0, 8.2, 0.07, 0.07, 1.3)] + [cyl(dx, 0, 8.4 + 0.35 * k, 8.45 + 0.35 * k, 0.12) for k in range(3)]) for dx in (-3.0, 0.0, 3.0)])},
                           [12.5, 0.5, 10.0], "source", "illustration", "busbar gantry beside the substation transformer", 600)

    # ---------- loads: one building per load point ----------
    parts["rural_house"] = ({"wall": box(0, 0, 0, 7, 6, 3.2), "roof": gable(0, 0, 3.2, 7.6, 6.6, 2.2),
                             "trim": box(1.8, 1.2, 3.2, 0.6, 0.6, 2.6), "win": glazing(0, 0, 7, 6, 1.0, 1.1, inset=1.0)},
                            [7.6, 6.6, 5.8], "load", "derived", "load kW in the lowest band of its feeder", 300)
    parts["house"] = ({"wall": box(0, 0, 0, 10, 8, 5.5), "roof": gable(0, 0, 5.5, 10.8, 8.8, 3.0),
                       "trim": union([box(2.5, 1.6, 5.5, 0.8, 0.8, 3.6), box(0, -4.03, 0, 1.1, 0.08, 2.2)]),
                       "win": union([glazing(0, 0, 10, 8, 1.2, 1.3), glazing(0, 0, 10, 8, 3.7, 1.1)])},
                      [10.8, 8.8, 9.1], "load", "derived", "load kW in the second band", 600)
    parts["shop"] = ({"wall": box(0, 0, 0, 14, 10, 4.2), "trim": union([box(0, 0, 4.2, 14.2, 10.2, 0.6), box(0, -5.6, 2.9, 12, 1.4, 0.15, rot_x=-12)]),
                      "win": union([box(0, -5.04, 0.4, 11, 0.08, 2.2), glazing(0, 0, 14, 10, 2.8, 0.8)])},
                     [14.2, 11.6, 4.8], "load", "derived", "load kW in the third band (mixed with apartments)", 600)
    parts["apartment"] = ({"wall": box(0, 0, 0, 18, 12, 15),
                           "trim": union([box(0, 0, 15, 18.3, 12.3, 0.8)] + [box(0, -6.6, 3 * f - 0.15, 16, 1.2, 0.18) for f in range(1, 5)]),
                           "win": union([glazing(0, 0, 18, 12, 3 * f + 0.9, 1.4) for f in range(5)])},
                          [18.3, 13.2, 15.8], "load", "derived", "load kW in the third band", 600)
    parts["office"] = ({"wall": union([box(0, 0, 0, 22, 22, 30), box(0, 0, 30, 16, 16, 8), box(0, 0, 38, 10, 10, 6)]),
                        "trim": union([box(2, 1, 44, 4, 3, 2.2), box(0, 0, 30, 22.2, 22.2, 0.4), box(0, 0, 38, 16.2, 16.2, 0.4)]),
                        "win": union([glazing(0, 0, 22, 22, 1.0, 28.5, inset=1.2), glazing(0, 0, 16, 16, 30.8, 6.6, inset=1.0), glazing(0, 0, 10, 10, 38.8, 4.6, inset=0.8)])},
                       [22.2, 22.2, 46.2], "load", "derived", "load kW in the top band (commercial)", 600)
    teeth = []
    for k in range(4):
        y0 = -11 + k * 5.5
        t = box(0, y0 + 2.75, 8, 34, 5.5, 3.2)
        b = math.degrees(math.atan2(3.2, 5.5))   # slope rises from y0 (eave) to y0 + 5.5 (vertical glazed face)
        teeth.append(cut(t, box(0, y0 + 2.75, 8 + 1.6, 40, 12, 12, rot_x=b)))
    parts["factory"] = ({"wall": box(0, 0, 0, 34, 22, 8), "roof": union(teeth),
                         "trim": union([cyl(13, 8, 0, 22, 0.9, 0.7), box(-10, -11.04, 0, 5, 0.08, 4.5)]),
                         "win": union([box(0, -11 + k * 5.5 + 5.5 + 0.04, 8.3, 32, 0.06, 2.6) for k in range(4)] + [box(4, -11.04, 4.5, 20, 0.08, 1.6)])},
                        [34.0, 22.2, 22.0], "load", "derived", "load kW in the top band (industrial, largest loads)", 600)

    # ---------- nature, street, traffic (illustration) ----------
    parts["tree_broadleaf"] = ({"trunk": cyl(0, 0, 0, 3.2, 0.25, 0.18), "leaf": union([sphere(0, 0, 5.6, 2.6), sphere(1.2, 0.6, 4.6, 1.8), sphere(-1.1, -0.5, 4.8, 1.9)])},
                               [5.6, 5.2, 8.2], "nature", "illustration", "free ground cells (Poisson-disk), not on roads or lots", 200)
    parts["tree_conifer"] = ({"trunk": cyl(0, 0, 0, 2.0, 0.2, 0.15), "leaf": union([cyl(0, 0, 1.6, 5.4, 2.0, 0.6), cyl(0, 0, 4.2, 7.6, 1.5, 0.4), cyl(0, 0, 6.6, 10.0, 1.0, 0.0001)])},
                             [4.0, 4.0, 10.0], "nature", "illustration", "free ground cells, more on the hills", 150)
    parts["bush"] = ({"leaf": sphere(0, 0, 0.65, 0.7)}, [1.4, 1.4, 1.35], "nature", "illustration", "lot edges and park strips", 60)
    parts["bird"] = ({"body": rod((-0.16, 0, 0), (0.2, 0, 0), 0.02, 0.05),
                      "wing_l": box(0.0, 0.2, -0.004, 0.14, 0.34, 0.008), "wing_r": box(0.0, -0.2, -0.004, 0.14, 0.34, 0.008)},
                     [0.36, 0.74, 0.1], "nature", "illustration", "a few flocks circling; wings rotate about the body", 60)
    parts["street_light"] = ({"pole": union([cyl(0, 0, 0, 8.0, 0.09, 0.06), rod((0, 0, 7.9), (1.6, 0, 8.2), 0.04)]),
                              "lamp": box(1.75, 0, 8.05, 0.6, 0.25, 0.14)},
                             [2.1, 0.3, 8.2], "city", "illustration", "along roads, lit at night", 120)
    wheels = lambda xs, r, w, y: union([rod((x, -y, r), (x, -y + w, r), r) for x in xs] + [rod((x, y - w, r), (x, y, r), r) for x in xs])
    parts["car"] = ({"body": union([box(0, 0, 0.3, 4.4, 1.8, 0.75), box(-0.2, 0, 1.05, 2.4, 1.62, 0.12)]),
                     "glass": box(-0.2, 0, 1.05, 2.3, 1.64, 0.5),
                     "wheel": wheels((-1.4, 1.4), 0.33, 0.22, 0.9)},
                    [4.4, 1.8, 1.6], "traffic", "illustration", "moving along roads (small and medium feeders only)", 300)
    parts["truck"] = ({"body": union([box(-2.2, 0, 0.45, 1.9, 2.0, 1.9), box(1.0, 0, 0.6, 4.2, 2.1, 2.3), box(-0.2, 0, 0.35, 6.4, 1.2, 0.25)]),
                       "glass": box(-3.12, 0, 1.45, 0.06, 1.7, 0.75),
                       "wheel": wheels((-2.3, 0.4, 1.9), 0.45, 0.3, 1.0)},
                      [6.4, 2.1, 2.9], "traffic", "illustration", "moving along roads (small and medium feeders only)", 300)
    return parts


def build_and_export(app):
    """Build every part in a new design, export the STL files, the archive and the manifest. Returns the manifest."""
    global tbm
    tbm = adsk.fusion.TemporaryBRepManager.get()
    app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    design = adsk.fusion.Design.cast(app.activeProduct)
    design.designType = adsk.fusion.DesignTypes.DirectDesignType
    root = design.rootComponent
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.dirname(SRC), exist_ok=True)
    em = design.exportManager
    manifest = {"what": "Object kit for the Monitor's 3D world, built by mech/fusion/world_assets.py in Autodesk Fusion. "
                        "Illustrative presentation parts with round dimensions: not real equipment, not real buildings, no study numbers. "
                        "'kind' says whether the page places the part from data, from a fixed rule on data (derived) or as illustration.",
                "up_axis": "z", "stl_units": "Fusion document units; scale each part to size_m", "parts": {}}
    x_off = 0.0
    for name, (roles, size_m, group, kind, rule, budget) in build_parts().items():
        mat = adsk.core.Matrix3D.create()
        mat.translation = adsk.core.Vector3D.create(x_off * CM, 0, 0)   # spread the parts out in the Fusion window only
        occ = root.occurrences.addNewComponent(mat)
        comp = occ.component
        comp.name = name
        files, tris = {}, {}
        for role, tb in roles.items():
            body = comp.bRepBodies.add(tb)
            body.name = f"{name}_{role}"
            fn = os.path.join(OUT, f"{name}_{role}.stl")
            opt = em.createSTLExportOptions(body, fn)
            opt.isBinaryFormat = True
            opt.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementLow
            em.execute(opt)
            files[role] = f"{name}_{role}.stl"
            tris[role] = (os.path.getsize(fn) - 84) // 50          # binary STL: 84-byte header, 50 bytes per triangle
        manifest["parts"][name] = {"group": group, "kind": kind, "rule": rule, "roles": files, "size_m": size_m,
                                   "triangles": tris, "triangles_total": sum(tris.values()), "budget": budget}
        x_off += max(size_m[0], 3.0) + 6.0
    em.execute(em.createFusionArchiveExportOptions(SRC, root))
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    app.activeViewport.fit()
    return manifest


def run(context):
    """Entry point for Utilities > Scripts and Add-Ins (shows a message box). The MCP route calls build_and_export."""
    import traceback
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        m = build_and_export(app)
        ui.messageBox("World assets: {} parts exported to {} and saved as {}".format(len(m["parts"]), OUT, SRC))
    except Exception:
        if ui:
            ui.messageBox("World assets failed: " + traceback.format_exc())
