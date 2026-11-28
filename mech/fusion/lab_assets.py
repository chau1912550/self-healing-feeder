"""Autodesk Fusion script: scenery parts for the Feeder lab 3D view (docs/lab/).

Run inside Fusion (Utilities > Scripts and Add-Ins). It builds, in a new direct-modelling design:
  pole      wood distribution pole: tapered pole, crossarm, braces, three pin insulators
  house     detached house: walls, gable roof (block cut by two slopes), chimney, window bands
  shop      low shop: walls, parapet, awning, shop window
  apartment five-storey block: walls, floor slabs and balconies, window bands, parapet
  office    office tower with two setbacks and a roof unit, glass bands
  factory   factory hall with a sawtooth roof and a stack
  tree      trunk and canopy (cone plus sphere)
Each part is split by role (wall, roof, trim, win, wood, ins, trunk, leaf) so the web page can colour
the roles and switch the windows on and off. Every role body is exported as binary STL to
docs/models/lab/<part>_<role>.stl, the design is saved as mech/fusion/lab_assets.f3d, and
docs/models/lab/manifest.json lists the parts, roles and real sizes in metres (the STL unit is the
Fusion document unit, so the page scales each part to these sizes).

These are generic presentation parts, not models of real equipment or real buildings. Dimensions are
round illustrative values; none of them is a study number.
"""
import json
import math
import os
import traceback

import adsk.core
import adsk.fusion

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root (mech/fusion/ -> ..)
OUT = os.path.join(ROOT, "docs", "models", "lab")
SRC = os.path.join(ROOT, "mech", "fusion", "lab_assets.f3d")
CM = 100.0  # Fusion's internal length unit is the centimetre; parts below are written in metres

tbm = None


def P(x, y, z):
    return adsk.core.Point3D.create(x * CM, y * CM, z * CM)


def box(cx, cy, z0, lx, ly, lz, rot_x=0.0):
    """Box with its base centre at (cx, cy, z0); rot_x tilts it about the X axis (degrees)."""
    a = math.radians(rot_x)
    length = adsk.core.Vector3D.create(1, 0, 0)
    width = adsk.core.Vector3D.create(0, math.cos(a), math.sin(a))
    up = adsk.core.Vector3D.create(0, -math.sin(a), math.cos(a))
    c = adsk.core.Point3D.create(cx * CM + up.x * lz / 2 * CM, cy * CM + up.y * lz / 2 * CM, z0 * CM + up.z * lz / 2 * CM)
    obb = adsk.core.OrientedBoundingBox3D.create(c, length, width, lx * CM, ly * CM, lz * CM)
    return tbm.createBox(obb)


def cyl(x, y, z0, z1, r0, r1=None):
    return tbm.createCylinderOrCone(P(x, y, z0), r0 * CM, P(x, y, z1), (r0 if r1 is None else r1) * CM)


def sphere(x, y, z, r):
    return tbm.createSphere(P(x, y, z), r * CM)


def union(bodies):
    acc = bodies[0]
    for b in bodies[1:]:
        tbm.booleanOperation(acc, b, adsk.fusion.BooleanTypes.UnionBooleanType)
    return acc


def cut(target, tool):
    tbm.booleanOperation(target, tool, adsk.fusion.BooleanTypes.DifferenceBooleanType)
    return target


def gable(cx, cy, z0, lx, ly, rise):
    """Triangular roof prism along X: a block with both slopes cut away."""
    blk = box(cx, cy, z0, lx, ly, rise)
    ang = math.degrees(math.atan2(rise, ly / 2))
    big = 4 * max(ly, rise)
    # cutters: large boxes tilted to the roof pitch, sitting on each slope
    for s in (1, -1):
        # a big box whose base face lies on the slope (base centre at the slope's midpoint), pointing outward
        cut(blk, box(cx, cy + s * ly / 4, z0 + rise / 2, lx * 1.5, big, big, rot_x=-s * ang))
    return blk


def windows_band(cx, cy, lx, ly, z, h, depth=0.06, pitch=2.2, w=1.2):
    """Window panes just proud of all four walls of a lx by ly block at height z."""
    panes = []
    n = max(1, int(lx / pitch))
    for i in range(n):
        x = cx - lx / 2 + (i + 0.5) * lx / n
        panes.append(box(x, cy - ly / 2 - depth / 2, z, w, depth, h))
        panes.append(box(x, cy + ly / 2 + depth / 2, z, w, depth, h))
    m = max(1, int(ly / pitch))
    for j in range(m):
        y = cy - ly / 2 + (j + 0.5) * ly / m
        panes.append(box(cx - lx / 2 - depth / 2, y, z, depth, w, h))
        panes.append(box(cx + lx / 2 + depth / 2, y, z, depth, w, h))
    return union(panes)


def build_parts():
    parts = {}
    X = 0.0

    # pole: 12 m wood pole, 2.4 m crossarm, three pin insulators
    wood = union([cyl(X, 0, 0, 12, 0.15, 0.11), box(X, 0, 11.1, 2.4, 0.1, 0.12),
                  box(X - 0.45, 0, 10.35, 0.06, 0.06, 0.95, rot_x=0), box(X + 0.45, 0, 10.35, 0.06, 0.06, 0.95)])
    ins = union([union([cyl(X + dx, 0, 11.22, 11.42, 0.035), cyl(X + dx, 0, 11.27, 11.30, 0.08), cyl(X + dx, 0, 11.34, 11.37, 0.065)])
                 for dx in (-1.05, 0.0, 1.05)])
    parts["pole"] = ({"wood": wood, "ins": ins}, [2.4, 0.3, 12.0])
    X += 20

    # house: 10 x 8 m, 5.5 m walls, 3 m roof rise, chimney
    wall = box(X, 0, 0, 10, 8, 5.5)
    roof = gable(X, 0, 5.5, 10.8, 8.8, 3.0)
    trim = union([box(X + 2.5, 1.6, 5.5, 0.8, 0.8, 3.6), box(X, -4.03, 0, 1.1, 0.08, 2.2)])
    win = union([windows_band(X, 0, 10, 8, 1.2, 1.3), windows_band(X, 0, 10, 8, 3.7, 1.1)])
    parts["house"] = ({"wall": wall, "roof": roof, "trim": trim, "win": win}, [10.8, 8.8, 8.5])
    X += 30

    # shop: 14 x 10 m, 4.2 m, parapet, awning, shop window
    wall = box(X, 0, 0, 14, 10, 4.2)
    trim = union([box(X, 0, 4.2, 14.2, 10.2, 0.6), box(X, -5.6, 2.9, 12, 1.4, 0.15, rot_x=-12)])
    win = union([box(X, -5.04, 0.4, 11, 0.08, 2.2), windows_band(X, 0, 14, 10, 2.8, 0.8, pitch=3.0, w=1.6)])
    parts["shop"] = ({"wall": wall, "trim": trim, "win": win}, [14.2, 11.6, 4.8])
    X += 30

    # apartment: 18 x 12 m, five storeys of 3 m, balconies, parapet
    wall = box(X, 0, 0, 18, 12, 15)
    trims = [box(X, 0, 15, 18.3, 12.3, 0.8)]
    for f in range(1, 5):
        trims.append(box(X, -6.6, 3 * f - 0.15, 16, 1.2, 0.18))
    win = union([windows_band(X, 0, 18, 12, 3 * f + 0.9, 1.4, pitch=2.0, w=1.1) for f in range(5)])
    parts["apartment"] = ({"wall": wall, "trim": union(trims), "win": win}, [18.3, 13.2, 15.8])
    X += 35

    # office: 22 x 22 m to 30 m, 16 x 16 m to 38 m, 10 x 10 m to 44 m, roof unit
    wall = union([box(X, 0, 0, 22, 22, 30), box(X, 0, 30, 16, 16, 8), box(X, 0, 38, 10, 10, 6)])
    trim = union([box(X + 2, 1, 44, 4, 3, 2.2), box(X, 0, 30, 22.2, 22.2, 0.4), box(X, 0, 38, 16.2, 16.2, 0.4)])
    bands = [windows_band(X, 0, 22, 22, 1.0 + 3.2 * k, 1.9, pitch=1.6, w=1.3) for k in range(9)]
    bands += [windows_band(X, 0, 16, 16, 30.9 + 3.2 * k, 1.9, pitch=1.6, w=1.3) for k in range(2)]
    bands += [windows_band(X, 0, 10, 10, 38.9 + 3.2 * k, 1.9, pitch=1.6, w=1.3) for k in range(1)]
    parts["office"] = ({"wall": wall, "trim": trim, "win": union(bands)}, [22.2, 22.2, 46.2])
    X += 40

    # factory: 34 x 22 m hall, 8 m walls, four sawtooth bays, 22 m stack
    wall = box(X, 0, 0, 34, 22, 8)
    teeth = []
    for k in range(4):
        y0 = -11 + k * 5.5
        t = box(X, y0 + 2.75, 8, 34, 5.5, 3.2)
        b = math.degrees(math.atan2(3.2, 5.5))   # slope rises from y0 (eave) to y0 + 5.5 (vertical glazed face)
        cutter = box(X, y0 + 2.75, 8 + 1.6, 40, 12, 12, rot_x=b)
        teeth.append(cut(t, cutter))
    roof = union(teeth)
    trim = union([cyl(X + 13, 8, 0, 22, 0.9, 0.7), box(X - 10, -11.04, 0, 5, 0.08, 4.5)])
    win = union([box(X - 17 + 4 * i + 2, -11.04, 4.5, 2.6, 0.08, 1.6) for i in range(8)])
    parts["factory"] = ({"wall": wall, "roof": roof, "trim": trim, "win": win}, [34.0, 22.0, 22.0])
    X += 40

    # tree: 2.5 m trunk, cone and sphere canopy
    trunk = cyl(X, 0, 0, 2.6, 0.22, 0.16)
    leaf = union([cyl(X, 0, 2.0, 7.5, 2.0, 0.15), sphere(X, 0, 3.2, 1.9)])
    parts["tree"] = ({"trunk": trunk, "leaf": leaf}, [4.0, 4.0, 7.5])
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
    manifest = {"what": "Generic scenery parts for the Feeder lab 3D view, built by mech/fusion/lab_assets.py in Autodesk Fusion. "
                        "Illustrative presentation parts: not real equipment, not real buildings, no study numbers.",
                "up_axis": "z", "parts": {}}
    for name, (roles, size_m) in build_parts().items():
        occ = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        comp = occ.component
        comp.name = name
        files = {}
        for role, tb in roles.items():
            body = comp.bRepBodies.add(tb)
            body.name = f"{name}_{role}"
            fn = os.path.join(OUT, f"{name}_{role}.stl")
            opt = em.createSTLExportOptions(body, fn)
            opt.isBinaryFormat = True
            opt.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementLow
            em.execute(opt)
            files[role] = f"{name}_{role}.stl"
        manifest["parts"][name] = {"roles": files, "size_m": size_m}
    em.execute(em.createFusionArchiveExportOptions(SRC, root))
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    app.activeViewport.fit()
    return manifest


def run(context):
    """Entry point for Utilities > Scripts and Add-Ins (shows a message box). The MCP route calls build_and_export."""
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        m = build_and_export(app)
        ui.messageBox("Lab assets: {} parts exported to {} and saved as {}".format(len(m["parts"]), OUT, SRC))
    except Exception:
        if ui:
            ui.messageBox("Lab assets failed: " + traceback.format_exc())
