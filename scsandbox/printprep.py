"""Make game meshes printable.

Game models are built for rendering, not printing: hundreds of separate open
shells, overlapping panels, zero-thickness decals, LOD and collision copies,
interiors, and details (antennas, gun barrels, fins) that end up one or two
nozzle widths wide once a 20 m ship is scaled to 150 mm. This module runs the
routine a person would run by hand in Blender/Meshmixer and writes a file a
slicer accepts.

The routine (solid mode)
  1. Clean    drop LOD/collision/damage/shield/decal nodes (`exclude_nodes`)
              and parts the user chose to remove.
  2. Fix up   thicken parts the user picked to a set size (radial scale about
              the part's long axis, so a barrel gets fatter, not longer).
  3. Pose     Y-up -> Z-up, optional display tilt, scale to the target size.
  4. Fuse     voxelize every surface at print resolution, seal hairline gaps,
              fill enclosed space and drop floating specks. The result is one
              closed, manifold body no matter how broken the source was.
  5. Thicken  find slender features thinner than the minimum (default four
              nozzle widths) by morphological opening, keep the ones that stick
              out (antennas, barrels; not the edges of the hull) and grow them
              about their medial axis until they reach the minimum. Fins and
              other flat parts grow in step 8, evenly on all sides (thicken.py).
              Loose pieces near the model (a gun beside its turret, held by a
              gimbal the game leaves out) get a strut to the main body.
  6. Hollow   optional, for resin: keep a wall of `hollow_mm`.
  7. Stand    optional: a display stand, either a separate piece with a peg
              that fits a socket cut into the model, or fused to the model.
  8. Mesh     the surface is the source geometry offset by SKIN_MM (unsigned
              distance, so flipped game normals don't matter) unioned with the
              filled core; marching cubes, light smoothing, crumbs dropped,
              decimated to `max_faces`, placed on the bed.

Parts mode keeps each part as its own body (for kits and painting), repairs
it, thickens slender parts to the minimum and can add a separate stand.

Game units are meters, glTF is Y-up; output is millimeters, Z-up, sitting on
the bed (z = 0) and centered on the origin.
"""

from __future__ import annotations

import copy
import json
import math
import re
from functools import partial
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import trimesh

from . import bambu, figureprint, finemesh, hoses, models, paintcut, paints, panellines, parallel, patterns, progress, relief, split, thicken
from .glbscene import load_scene

Y_UP_TO_Z_UP = trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])
# The ship on its stand: nose to +x (the right, seen from the stand's front, the -y
# side with the name plate), right wing toward the front (-y), top up (+z). The export
# has the nose along +y once turned Z-up.
NOSE_RIGHT = trimesh.transformations.rotation_matrix(-math.pi / 2, [0, 0, 1])
PRINT_FORMATS = ("3mf", "stl", "obj", "ply")
# Gaps in the hull up to about twice this (at print scale) are sealed before filling.
SEAL_MM = 0.8
# Not on missile racks: there the gaps are what tells one missile from the next. On them only
# what is narrower than a nozzle is sealed, about twice this.
RACK_SEAL_MM = 0.2
# Parts of a rack slimmer than this many nozzles get no panel details: a line as wide as the
# nozzle goes around a third of a small missile, and cutting several in crumples it.
SLIM = 8.0
# Blur (in voxels) applied to the occupancy grid before meshing; removes staircase
# artefacts while keeping anything at least ~3 voxels across.
SMOOTH_SIGMA_VOXELS = 1.0
# The printed surface is the source geometry offset outward by this much (also gives
# zero-thickness panels some body).
SKIN_MM = 0.15
# Resin holds far finer detail, so there the finished surface settles back onto the model,
# to this distance, and into gaps the grid had to close, up to this deep.
RESIN_SKIN_MM = 0.05
RESIN_DEEP_MM = 0.8
# The grid then only has to get the shapes right: about this many voxels, of this size (mm).
RESIN_VOXELS = 60_000_000
RESIN_PITCH_MM = (0.08, 0.3)
# Panel details in filament: one nozzle wide and this many nozzles deep. In machinery that is
# all of them, elsewhere only the main lines, and shallower ones. Where the surface lies flat,
# the print goes down in steps of up to half a nozzle, and a line has to go through one.
DETAIL_DEPTH, FLAT_DETAIL_DEPTH = 0.6, 1.0
LINE_DEPTH, FLAT_LINE_DEPTH = 0.4, 0.6
# What stays between details cut into both sides of a thin part, in nozzle widths: two lines
# of plastic, one for each side when they have different colors.
LINES_LEFT = 2.1
# In resin: everything, one resin line wide and this share of it deep, but deep enough (mm)
# to still show under paint.
RESIN_LINE_DEPTH = 0.6
RESIN_LINE_DEPTH_MM = 0.1
# How thick the material under the surface is gets measured up to this much, in steps.
THICK_MM = 2.0
THICK_STEP_MM = 0.08
# How far (mm) the finished surface may be off: this share of the detail, but nothing finer
# than a resin printer's pixels.
TOLERANCE = 0.1
TOLERANCE_MM = 0.02
# Work on the finished surface keeps to about this many triangles.
FINE_FACES = 8_000_000
# Loose pieces (a gun beside its turret) up to this far from the model, or this share of
# the print size if that is more, get a strut to the main body.
JOIN_GAP_MM = 3.0
JOIN_GAP_SHARE = 0.03
# Disconnected pieces smaller than this many triangles are dropped after meshing.
MIN_PIECE_FACES = 400
# Always skipped, on top of exclude_nodes (older settings.json files pin an outdated list):
# texture-only overlay sheets floating just above the hull, which the surface skin would
# otherwise turn into rows of bumps. dec_* = decals, *_pom = parallax-occlusion layers,
# glow/screen = emissive and display planes.
# Not damage parts named *_2D_dmg / *_broken: on ships like the Eclipse those are the
# wing sections the game can shear off, not copies of them.
OVERLAY_NODES = [r"(?i)^dec_", r"(?i)(^|_)poms?(_|$)", r"(?i)^(linked)?glow", r"(?i)^screen_"]
# "helper" nodes are usually empty pivots, but some carry real hull geometry (the
# Eclipse's canopy frame hangs on helper_canopy_rotation_*). Those are kept when their
# material is a real surface material; helper/proxy/no-draw materials still go.
HELPER_PATTERN = re.compile(r"(?i)helper")
NOT_A_SURFACE = re.compile(r"(?i)helper|proxy|nodraw|no_draw|invisible|physics|collision")
# The same overlays as material layers inside ordinary parts (needs material names in
# the export, so the print export keeps them). fx_transparent* is the haze around a thruster,
# which nobody sees in the viewer: as a solid it buried the Nox Kue in a black lump.
OVERLAY_MATERIAL = re.compile(r"(?i)(pom|decal|glow|rtt_|emissive|^fx_transparent)")
# Glow and emissive parts are usually flat light sheets, but some are solid trim: the
# Alpha Wolf's thruster nozzle rims are "glow_thruster_main" / "Glow_Trim" parts. Those
# are kept unless they are flat: thinner than this share of their length, or than
# GLOW_MIN_M (game meters; overlays sit a few millimeters off the hull).
GLOW = re.compile(r"(?i)glow|emissive")
FLAT_SHARE = 0.03
GLOW_MIN_M = 0.02


def _is_flat(m: trimesh.Trimesh) -> bool:
    """A sheet (decal, light strip) rather than a solid shape."""
    try:
        ext = np.sort(m.bounding_box_oriented.primitive.extents)
    except Exception:
        ext = np.sort(m.extents)
    return ext[-1] <= 0 or ext[0] <= max(FLAT_SHARE * ext[-1], GLOW_MIN_M)


MATERIALS = ("filament", "resin")


@dataclass
class PrintOptions:
    material: str = "filament"      # filament | resin: resin printers show much finer detail
    size_mm: float = 150.0
    scale: float = 0.0              # N of a 1:N scale; when set it wins over size_mm
    mode: str = "solid"
    voxel_mm: float = 0.2           # finest detail of the surface
    max_voxels: int = 250_000_000
    max_faces: int = 4_000_000
    format: str = "3mf"
    exclude_nodes: list[str] = field(default_factory=list)
    smooth: bool = True
    panel_details: bool = True      # cut panel lines, bolts and vents into the surface
    # strength: features thinner than nozzle_mm * min_feature_nozzles get thickened
    nozzle_mm: float = 0.4
    min_feature_nozzles: float = 4.0
    thicken: bool = True
    # per-part choices from the "find thin parts" list: {part name: {"action": "remove"|"thicken"|"auto", "mm": 1.5}}
    part_overrides: dict = field(default_factory=dict)
    hollow_mm: float = 0.0          # 0 = solid; resin prints usually use 1.5-2.5
    tilt_deg: float = 0.0           # incline: nose up (+) or down (-)
    roll_deg: float = 0.0           # tilt: right wing down (+, toward the stand's front) or left (-)
    stand: str = "none"             # none | peg (separate stand, socket in model) | attached
    stand_height_mm: float = 30.0   # gap between the stand's base and the model
    stand_shape: str = "round"      # round | rect (rectangular base with a text plate)
    stand_text: str = ""            # raised text on the rect base's front strip
    stand_text2: str = ""           # optional second, smaller line under it
    stand_scale: bool = False       # add the print scale (1:85) to the plate's second line
    stand_logo: str = ""            # PNG mask of a logo embossed beside the text
    stand_posts: int = 1            # 1, or 2 posts (fore and aft) for long or heavy prints
    stand_base_w_mm: float = 0.0    # base width along the ship (round: its diameter); 0 = auto
    stand_base_d_mm: float = 0.0    # rectangular base depth (front to back); 0 = auto
    stand_base_color: str = ""      # painted 3MF: base filament (#rrggbb); "" = filament 1
    stand_post_color: str = ""      # painted 3MF: filament of the post and its pin; "" = the base's
    stand_logo_color: str = ""      # painted 3MF: logo filament
    stand_text_color: str = ""      # painted 3MF: first plate line filament
    stand_text2_color: str = ""     # painted 3MF: second plate line filament
    stand_forward_mm: float = 0.0   # move the stand peg toward the nose (+) or tail (-)
    stand_side_mm: float = 0.0      # move the stand peg to the right (+) or left (-)
    stand_at: list = field(default_factory=list)   # where the viewer shows the posts (stand_spots); empty: picked here
    paint_colors: int = 0           # 3MF only: paint the model in this many filament colors (Bambu Studio)
    paint_detail_mm: float = 0.5    # painted 3MF: color patches and slivers smaller than this take the color around them
    figure: bool = False            # character figure: stands on the base with its feet, no post
    # printing in pieces (split.py; solid mode)
    pieces: str = "one"             # one | turrets | guns (single guns too) | kit (racks, tools and gear too)
    engines: bool = False           # large engines on the outside print on their own
    item_choices: dict = field(default_factory=dict)   # {item id: separate|keep|remove|auto}, over the mode's own pick
    mount_kinds: dict = field(default_factory=dict)    # what the ship's records say is on each mount (loadout.mount_kinds)
    fit_printer: bool = False       # cut the hull into pieces that fit the build volume
    print_pose: str = "flat"        # flat | nose_up | nose_down | nose_up_45 | nose_down_45
    printer: str = "Bambu Lab X1 Carbon"   # whose settings the project file carries; "" = another printer
    bed_w_mm: float = 256.0         # build volume
    bed_d_mm: float = 256.0
    bed_h_mm: float = 256.0

    def __post_init__(self):
        if self.figure:     # stands on its feet: leaning, it would touch the base with the toes only
            self.tilt_deg = self.roll_deg = 0.0
            self.stand_post_color = ""      # no post: a color for it would only take up a filament

    @classmethod
    def from_settings(cls, s: dict, **override) -> "PrintOptions":
        p = dict(s.get("print", {}))
        chosen = {k: v for k, v in override.items() if v is not None}
        if chosen.get("material", p.get("material")) == "resin":
            p.update(p.get("resin") or {})
        p.update(chosen)
        return cls(**{k: p[k] for k in cls.__dataclass_fields__ if k in p})

    @property
    def min_feature_mm(self) -> float:
        return max(0.0, self.nozzle_mm * self.min_feature_nozzles)


# --- loading, per-part fixes, pose --------------------------------------------

# the material file of something worn: its name says nothing about its materials (all of a
# flight jacket's are in a file named ..._decal, and the jacket was missing from prints)
WORN_FILE = re.compile(r"(?i)^[mf]_\w+?_mtl_")


def load_parts(glb: Path, exclude: list[str], mount_kinds: dict | None = None) -> list[tuple[str, trimesh.Trimesh]]:
    scene = load_scene(glb)
    soft = [re.compile(p) for p in exclude if HELPER_PATTERN.search(p)]
    skip = [re.compile(p) for p in [*exclude, *OVERLAY_NODES] if not HELPER_PATTERN.search(p)
                and not GLOW.search(p)]
    glow_nodes = [re.compile(p) for p in [*exclude, *OVERLAY_NODES] if GLOW.search(p)]
    painted = paints.painted_materials(glb)
    see_through, effects = _see_through_materials(Path(glb)), _effect_materials(Path(glb))
    looks = models.true_colors(Path(glb))
    parts = []
    for node in scene.graph.nodes_geometry:
        try:
            transform, geom_name = scene.graph[node]
        except ValueError:  # node not reachable from the scene root
            continue
        if relief.left_out(skip, node, geom_name):
            continue
        geom = scene.geometry.get(geom_name)
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        mat = getattr(getattr(geom.visual, "material", None), "name", None) or ""
        if any(p.search(node) or p.search(geom_name) for p in soft) and (not mat or NOT_A_SURFACE.search(mat)):
            continue
        glowing = any(p.search(node) or p.search(geom_name) for p in glow_nodes) or bool(mat and GLOW.search(mat))
        if mat and OVERLAY_MATERIAL.search(WORN_FILE.sub("", mat)) and not GLOW.search(mat):
            continue  # decal / parallax layer inside an otherwise normal part
        if mat in effects:
            continue
        m = geom.copy()
        # glTF primitives often share one vertex buffer; trimesh keeps the whole buffer
        # on each part, and those foreign vertices would land all over the model.
        m.remove_unreferenced_vertices()
        if glowing and _is_flat(m):
            continue  # a light sheet; solid glowing trim (nozzle rims) stays
        m.apply_transform(transform)
        m.metadata["rgb"] = _part_color(geom, mat, models.color_on(looks.get(mat), geom_name))  # for painted 3MF exports
        m.metadata["material"] = mat
        m.metadata["grille"] = getattr(getattr(geom.visual, "material", None), "alphaMode", None) == "MASK"
        m.metadata["kind"] = (panellines.GLASS if is_glass(mat, see_through)
                              else panellines.PAINTED if mat in painted or not mat else panellines.BARE)
        pattern = patterns.of_part(geom)
        uv = m.vertex_attributes.pop(paints.PATTERN_UV, None)
        if pattern is not None:
            m.metadata["pattern"] = pattern
            m.vertex_attributes[patterns.UV] = np.asarray(uv, np.float32)
        m.visual = trimesh.visual.ColorVisuals(m)
        parts.append((node, m))
    if not parts:
        raise ValueError(f"No printable geometry in {glb.name} (everything was empty or excluded)")
    split.tag_items(scene, parts, mount_kinds)
    return parts + _fill_glassless_canopies(scene, dict(parts))


# Windows by name, for materials that don't say they are see-through; not what goes around
# or on them (the painted border of a window is its "frits")
GLASS_NAME = re.compile(r"(?i)(?<!fiber)(?<!fibre)glass|windshield|windscreen|(^|[_ ])windows?([_ ]|$)")
NOT_GLASS = re.compile(r"(?i)frit|frame|trim|seal|rubber|decal|glassfib|around|paint")
# drawn as glass, but a mirror or a display
NOT_WINDOW = re.compile(r"(?i)mirror|(?<!wind)screen|holo|(^|_)hud(_|$)|monitor|rtt_")


def _materials(glb: Path) -> list[dict]:
    try:
        with open(glb, "rb") as f:
            f.seek(12)
            return json.loads(f.read(int.from_bytes(f.read(8)[:4], "little"))).get("materials") or []
    except (OSError, ValueError):
        return []


def _shader(m: dict) -> str:
    return str(((m.get("extras") or {}).get("semantic") or {}).get("shader_family") or "").lower()


def _see_through_materials(glb: Path) -> set[str]:
    """Names of the materials the game draws with its glass shader."""
    return {m.get("name") or "" for m in _materials(glb)
            if "glass" in _shader(m) or "KHR_materials_transmission" in (m.get("extensions") or {})}


def _effect_materials(glb: Path) -> set[str]:
    """Names of the materials that are only an effect in the air: energy shields. The
    Railen's air shield printed as solid walls around its cargo bay."""
    return {m["name"] for m in _materials(glb) if m.get("name") and "vfx_transparent" in _shader(m)}


def is_glass(mat_name: str, see_through=()) -> bool:
    """A window, canopy or lamp cover, by its material."""
    if NOT_WINDOW.search(mat_name):
        return False
    return mat_name in see_through or bool(GLASS_NAME.search(mat_name) and not NOT_GLASS.search(mat_name))


NEUTRAL_RGB = (138, 140, 142)   # textured parts whose color lives in the texture
# surfaces nobody sees on an intact ship: the hull's inside, damage and interior layers
HIDDEN_SURFACE = re.compile(r"(?i)internal|internals|interior|(^|[_\s])dmg|damage|_int_|/int_|cockpit_int")
# ...except that an outside window can be made of a "glass_int" material
HIDDEN_GLASS = re.compile(r"(?i)internal|internals|interior|(^|[_\s])dmg|damage")


def _part_color(geom, mat_name: str, look=None) -> tuple[int, int, int]:
    """A part's paint color in sRGB 0-255: its material's base color (stored linear by
    glTF). Plain white is a textured material whose color is in its texture: the average of
    a camo Meshyard painted (what a pattern too fine to print shows), or neutral grey if
    nothing tells. look: the color from models.true_colors, where the base color isn't it."""
    mat = getattr(geom.visual, "material", None)
    f = getattr(mat, "baseColorFactor", None)
    if f is None:
        f = getattr(mat, "diffuse", None)
    if f is None:
        return NEUTRAL_RGB
    lin = np.asarray(f[:3], float) / 255.0
    tone = (getattr(getattr(mat, "baseColorTexture", None), "info", None) or {}).get(paints.PATTERN_TONE)
    if tone:
        lin = lin * [float(v) for v in tone.split()]   # a camo: its average
    elif look is not None:
        lin = np.asarray(look, float)
    elif np.all(lin > 0.99) and "white" not in mat_name.lower():
        return NEUTRAL_RGB
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return tuple(int(round(v * 255)) for v in np.clip(srgb, 0, 1))


# A printed point shows the outermost source surface it sits right over: sideways offset
# within this of the least (mm, print scale), and no farther away than OVER_MAX_MM.
OVER_TOLERANCE_MM = 0.02
OVER_MAX_MM = 1.5
# How deep under the print's skin the surface that shows there may be, below the nearest one (mm).
LOOK_IN_MM = 0.7
# A pattern whose patches are narrower than this on average (mm, print scale) is too fine
# to print. A camo mixes big and small patches, so its big ones still show down to here.
PATTERN_MIN_MM = 0.6


def _printable_patterns(parts, min_mm: float = PATTERN_MIN_MM) -> dict:
    """The patterns (by key) coarse enough to print, judged on all the panels that wear
    each, so that neighboring panels agree."""
    wearers: dict = {}
    for _, m in parts:
        p = m.metadata.get("pattern")
        if p is not None and patterns.UV in m.vertex_attributes:
            wearers.setdefault(p.key, (p, []))[1].append(m)
    out = {}
    for key, (p, ms) in wearers.items():
        tri = np.vstack([np.asarray(m.triangles) for m in ms])
        uv = np.vstack([m.vertex_attributes[patterns.UV][m.faces] for m in ms])
        if len(p.colors) > 1 and p.patch_mm(tri, uv) >= min_mm:
            out[key] = p
    return out


class SurfacePaint:
    """The original model's paint as a dense cloud of surface samples, reduced to a few
    filament colors, that any point on the printed surface can be looked up in. Panels in
    a camo show its pattern, or its average color when it is too fine to print."""

    def __init__(self, parts, budget: int = 4_000_000):
        pts, nrm, cols, fids, tris = [], [], [], [], []
        uvs, worn, used = [], [], []          # per triangle: uvs, pattern number; the patterns
        # the hull's inside faces and damage layers sit right behind the skin: leave them out
        seen = [(n, m) for n, m in parts if not (HIDDEN_GLASS if m.metadata.get("kind") == panellines.GLASS else HIDDEN_SURFACE)
                .search(f"{n} {m.metadata.get('material', '')}")] or parts
        # Sample every surface evenly by area, not at its triangles' centers: a big panel made
        # of a few large triangles had almost no samples, so the dense small parts beside and
        # behind it won (the Stingray's red wings came out in ragged red and grey blotches).
        rng = np.random.default_rng(7)
        total_area = sum(float(m.area) for _, m in seen) or 1.0
        first = 0
        self.of_part = []                         # (part, how many samples it has)
        shown = _printable_patterns(seen)
        for _, m in seen:
            area = np.asarray(m.area_faces, float)
            if not len(area) or area.sum() <= 0:
                continue
            tris.append(np.asarray(m.triangles, float))
            pattern = m.metadata.get("pattern")
            pattern = shown.get(pattern.key) if pattern is not None else None
            uv = np.zeros((len(area), 3, 2), np.float32)
            if pattern is not None:
                uv = m.vertex_attributes[patterns.UV][m.faces]
                if pattern not in used:
                    used.append(pattern)
            uvs.append(uv)
            worn.append(np.full(len(area), used.index(pattern) if pattern is not None else -1, np.int16))
            k = int(max(8, round(budget * area.sum() / total_area)))
            fi = rng.choice(len(area), size=k, p=area / area.sum())
            tri = np.asarray(m.triangles)[fi]
            u, v = rng.random(k), rng.random(k)
            flip = u + v > 1
            u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
            pts.append(tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0]))
            nrm.append(np.asarray(m.face_normals)[fi])
            glass = m.metadata.get("kind") == panellines.GLASS
            if pattern is not None:
                w = np.stack([1 - u - v, u, v], axis=1)
                col = pattern.colors[pattern.at(np.einsum("ij,ijk->ik", w, uv[fi]))]
            else:
                col = np.tile(np.array(m.metadata.get("rgb", NEUTRAL_RGB), float), (k, 1))
            # glass is a color of its own even where the hull has the very same one
            cols.append(np.column_stack([col, np.full(k, float(glass))]))
            fids.append(fi + first)
            first += len(area)
            self.of_part.append((m, k))
        self.pts, self.nrm = np.vstack(pts), np.vstack(nrm)
        self.face_of = np.concatenate(fids)       # source triangle of each sample
        self.tris = np.vstack(tris)
        self.uvs, self.worn, self.patterns = np.vstack(uvs), np.concatenate(worn), used
        cols = np.vstack([*cols, *(np.column_stack([p.colors, np.zeros(len(p.colors))]) for p in used)])
        cols, color_of = np.unique(cols, axis=0, return_inverse=True)
        self.colors, self.glass = cols[:, :3], cols[:, 3] > 0
        color_of = color_of.ravel()
        self.color_of = color_of[:len(self.pts)]
        # each pattern's own color numbers -> ours
        ends = np.cumsum([len(self.pts)] + [len(p.colors) for p in used])
        self.pattern_colors = [color_of[a:b] for a, b in zip(ends[:-1], ends[1:])]
        self.ids = np.arange(len(self.pts))       # the samples it looks in
        self._tree = self._worn_tree = None
        self.slot = None      # filament index (0-based) of each distinct source color
        self.odd = np.zeros(len(self.colors), bool)     # those that print as quite another color
        self.around = None    # what shows beside parts in those: see blended
        self.hexes: list[str] = []

    def only(self, takes) -> "SurfacePaint":
        """The same paint, looked up only on the surface that takes(part, points) picks."""
        ends = np.cumsum([0] + [k for _, k in self.of_part])
        on = np.concatenate([takes(m, self.pts[a:b]) for (m, _), a, b in zip(self.of_part, ends[:-1], ends[1:])])
        if not on.any():
            return self
        view = copy.copy(self)
        view.ids = np.nonzero(on)[0]
        view._tree = view._worn_tree = None
        return view

    @property
    def tree(self):
        from scipy.spatial import cKDTree
        if self._tree is None:
            self._tree = cKDTree(self.pts[self.ids])
        return self._tree

    def nearest(self, points: np.ndarray, normals: np.ndarray, exact: bool = False) -> np.ndarray:
        """Index of the source color seen at each point (one per row of points). With
        exact, distances are measured to the source triangles themselves instead of to
        the nearest samples, which puts paint lines exactly on the source part's edge
        (sample spacing made them wander by half a millimeter or so)."""
        points, normals = np.asarray(points, float), np.asarray(normals, float)
        if not len(points):
            return np.zeros(0, int)
        if exact:
            return self._in_steps(self._pick_exact, points, normals)
        return self.color_of[self.nearest_sample(points, normals)]

    def nearest_sample(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        k, tree = min(8, len(self.ids)), self.tree

        def look(points, normals):
            dist, idx = tree.query(points, k=k)
            dist, idx = dist.reshape(-1, k), self.ids[idx.reshape(-1, k)]
            near = self._pick(points, normals, dist, self.pts[idx], self.nrm[idx])
            return idx[np.arange(len(idx)), near]
        return self._in_steps(look, points, normals)

    def _pick_exact(self, points, normals):
        sample, spot = self._what_shows(points, normals, True)
        return self._color_on(self.face_of[sample], spot, self.color_of[sample])

    def _what_shows(self, points, normals, inside: bool, k: int = 16):
        """(a sample of the surface that shows at each point, the spot on it). inside: a panel's
        pattern counts, not only that it has one."""
        ids, tree = self.ids, self.tree
        k = min(k, len(ids))
        far, near = (x.reshape(-1, k) for x in tree.query(points, k=k))
        deep = tree.query(points - LOOK_IN_MM / 2 * normals, k=min(8, len(ids)))[1].reshape(len(points), -1)
        idx = ids[np.hstack([near, deep])]
        # in the middle of a color, all the surfaces around have that one: no need to tell
        # which of them it is
        kind = self.color_of[idx] if self.slot is None else self.look(idx)
        if self.around is not None:
            kind[self.odd[self.color_of[idx]]] = -1
        sample, spot = idx[:, 0].copy(), points.copy()
        some = (kind != kind[:, :1]).any(axis=1)
        if inside:
            some |= self._wears_pattern(idx)
        some = np.flatnonzero(some)
        if len(some):
            faces, spot[some] = self._seen_from_outside(points[some], normals[some], idx[some], far[some, 0])
            sample[some] = self._sample_of_face(faces)
        if self.around is not None:
            some = np.flatnonzero(self.odd[self.color_of[sample]])
            if len(some):
                sample[some] = self._beside(points[some], normals[some])
                spot[some] = self.pts[sample[some]]
        return sample, spot

    def _seen_from_outside(self, points, normals, idx, near):
        """(source triangle, the spot on it) that one sees looking straight in at each point. The
        print's skin lies a bit outside of the model and rounds it off: by what is nearest, the
        plates beside a slot got wider and the slot too narrow. idx: samples near each point,
        near: how far the nearest one is."""
        out, hit = np.full(len(points), -1, np.int64), np.zeros(points.shape)
        rows = np.arange(len(points))
        for more in ((), (0.15, -0.2, -0.75)):
            P, N = points[rows], normals[rows]
            look = idx[rows]
            if more:
                look = np.hstack([look] + [self._candidates(P + s * N, 12) for s in more])
            faces, side, high = self._on_the_way_in(P, N, look)
            ok = np.isfinite(side) & (high < LOOK_IN_MM / 2) & (-high < near[rows, None] + LOOK_IN_MM / 2) & (-high < 2 * LOOK_IN_MM)
            side = np.where(ok, side, np.inf)
            least = side.min(axis=1)
            top = np.argmax(np.where(ok & (side <= least[:, None] + OVER_TOLERANCE_MM), high, -np.inf), axis=1)
            at = np.arange(len(rows))
            done = least <= (OVER_TOLERANCE_MM if not more else LOOK_IN_MM)
            out[rows[done]] = faces[at, top][done]
            hit[rows[done]] = (P + high[at, top][:, None] * N)[done]
            rows = rows[~done]
            if not len(rows):
                return out, hit
        out[rows], hit[rows], _ = self._surface_under(points[rows], normals[rows], idx=idx[rows])
        return out, hit

    def _on_the_way_in(self, points, normals, idx):
        """For the source triangles of the samples idx (a row for each point): how far each lies
        beside the line through the point along its normal (0 where that goes through it, inf for
        one seen edge-on), and how high above the point it is there. (triangles, that, that)"""
        faces = np.sort(self.face_of[idx], axis=1)
        new = np.ones(faces.shape, bool)
        new[:, 1:] = faces[:, 1:] != faces[:, :-1]
        row, col = np.nonzero(new)          # most triangles have several of the samples
        x_way = np.cross(normals, np.where(np.abs(normals[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]]))
        x_way /= np.maximum(np.linalg.norm(x_way, axis=1), 1e-12)[:, None]
        y_way = np.cross(normals, x_way)
        t = self.tris[faces[row, col]] - points[row][:, None]
        x, y, h = (np.einsum("ijk,ik->ij", t, way[row]) for way in (x_way, y_way, normals))
        i, j = [1, 2, 0], [2, 0, 1]
        part = x[:, i] * y[:, j] - x[:, j] * y[:, i]        # (twice the area of each corner's share)
        size = part.sum(axis=1)
        full = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        flat = np.abs(size) > 0.15 * full
        inside = flat & (part * np.sign(size)[:, None] >= 0).all(axis=1)
        side, high = np.full(faces.shape, np.inf), np.full(faces.shape, -np.inf)
        s = np.where(inside, 0.0, np.inf)
        z = (part * h).sum(axis=1) / np.where(inside, size, 1.0)
        o = np.nonzero(flat & ~inside)[0]
        if len(o):
            dx, dy = x[o][:, i] - x[o], y[o][:, i] - y[o]
            along = np.clip(-(x[o] * dx + y[o] * dy) / np.maximum(dx ** 2 + dy ** 2, 1e-18), 0, 1)
            d = np.hypot(x[o] + along * dx, y[o] + along * dy)
            best = np.argmin(d, axis=1), np.arange(len(o))
            s[o] = d[best[1], best[0]]
            z[o] = (h[o] + along * (h[o][:, i] - h[o]))[best[1], best[0]]
        side[row, col], high[row, col] = s, z
        return faces, side, high

    def _wears_pattern(self, idx) -> np.ndarray:
        """Which rows have a sample on a patterned panel among them."""
        if not self.patterns:
            return np.zeros(len(idx), bool)
        return (self.worn[self.face_of[idx]] >= 0).any(axis=1)

    def _candidates(self, points, k: int = 16, tree=None, ids=None) -> np.ndarray:
        """The k samples nearest to each point."""
        if tree is None:
            tree, ids = self.tree, self.ids
        k = min(k, len(ids))
        return ids[tree.query(points, k=k)[1].reshape(-1, k)]

    def _surface_under(self, points, normals, k: int = 16, tree=None, ids=None, idx=None):
        """(source triangle each point shows, the spot on it, a sample of it), looked for
        in all the samples, or only in those of `tree` (numbered `ids`), or in those listed
        for each point in idx."""
        if idx is None:
            idx = self._candidates(points, k, tree, ids)
        k = idx.shape[1]
        faces = np.sort(self.face_of[idx], axis=1)              # candidate source triangles
        dup = np.zeros(faces.shape, bool)
        dup[:, 1:] = faces[:, 1:] == faces[:, :-1]
        hit = np.zeros((*faces.shape, 3))       # most triangles have several of the samples
        row, col = np.nonzero(~dup)
        hit[row, col] = trimesh.triangles.closest_point(self.tris[faces[row, col]], points[row])
        dist = np.linalg.norm(hit - points[:, None, :], axis=2)
        dist[dup] = np.inf
        sample = self._sample_of_face(faces)
        nrm = self.nrm[sample]
        near = self._pick(points, normals, dist, hit, nrm)
        # A point shows the outermost surface it lies right over: the closest point on that
        # triangle is straight below it along the triangle's own normal (no sideways
        # offset). Beside a panel's edge the offset grows, so the panel's paint stops
        # exactly at its edge. Distances alone let two nearly touching layers trade places
        # back and forth along the edge (the Stingray's cockpit trim came out ragged).
        d = points[:, None, :] - hit
        along = np.einsum("ikj,ikj->ik", d, nrm)
        side = np.linalg.norm(d - along[..., None] * nrm, axis=2)
        facing = np.abs(np.einsum("ij,ikj->ik", normals, nrm))
        valid = (facing > 0.5) & np.isfinite(dist) & (dist < OVER_MAX_MM)
        side = np.where(valid, side, np.inf)
        # where no surface is right below (a rounded edge), the least sideways ones count
        over = valid & (side <= side.min(axis=1, keepdims=True) + OVER_TOLERANCE_MM)
        outward = np.einsum("ikj,ij->ik", hit - points[:, None, :], normals)
        top = np.argmax(np.where(over, outward, -np.inf), axis=1)
        near = np.where(over.any(axis=1), top, near)
        rows = np.arange(len(points))
        return faces[rows, near], hit[rows, near], sample[rows, near]

    def _color_on(self, faces, spots, plain):
        """The color at spots on source triangles: the pattern's where one is worn,
        otherwise the plain one given."""
        out = plain.copy()
        worn = self.worn[faces]
        for i, p in enumerate(self.patterns):
            on = np.nonzero(worn == i)[0]
            if len(on):
                f = faces[on]
                w = trimesh.triangles.points_to_barycentric(self.tris[f], spots[on])
                uv = np.einsum("ij,ijk->ik", np.nan_to_num(w), self.uvs[f])
                out[on] = self.pattern_colors[i][p.at(uv)]
        return out

    def region(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Like filament, but one number past the last filament on every patterned panel."""
        return self._in_steps(lambda p, n: self.look(self._what_shows(p, n, False)[0]), points, normals)

    def look(self, sample: np.ndarray) -> np.ndarray:
        """Filament of each sample, or one number past the last on a patterned panel."""
        return np.where(self.worn[self.face_of[sample]] >= 0, len(self.hexes), self.slot[self.color_of[sample]])

    def pattern_filament(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Filament index of the pattern at each point, from the patterned panels alone."""
        from scipy.spatial import cKDTree
        if self._worn_tree is None:
            ids = self.ids[self.worn[self.face_of[self.ids]] >= 0]
            self._worn_tree = cKDTree(self.pts[ids]), ids

        def look(p, n):
            faces, hit, sample = self._surface_under(p, n, 16, *self._worn_tree)
            return self.slot[self._color_on(faces, hit, self.color_of[sample])]
        return self._in_steps(look, points, normals)

    def _in_steps(self, look, points, normals, step: int = 25_000):
        """look(points, normals) in batches, to keep memory down, several at a time."""
        if not len(points):
            return np.zeros(0, int)
        for made_on_first_use in (lambda: self.tree, lambda: self._sample_of_face(0)):
            made_on_first_use()     # and not by several threads at once
        return np.concatenate(list(parallel.in_order(lambda s: look(points[s], normals[s]), parallel.slices(len(points), step))))

    def _sample_of_face(self, faces):
        """A sample on each source triangle (they share the triangle's color and normal)."""
        if not hasattr(self, "_one_sample"):
            one = np.full(len(self.tris), -1, np.int64)
            one[self.face_of[::-1]] = np.arange(len(self.face_of))[::-1]
            self._one_sample = one
        return self._one_sample[faces]

    @staticmethod
    def _pick(points, normals, dist, cand_pts, cand_nrm):
        """Which of each point's candidate surfaces it shows (column index)."""
        # Of the nearest original surfaces, take the closest one facing the same way: on a
        # thin wing the panel on the far side is about as near, and would speckle the paint.
        facing = np.abs(np.einsum("ij,ikj->ik", normals, cand_nrm))   # game panels face either way
        score = dist * (1.6 - facing)                                  # nearer and better aligned wins
        # Hull layers often lie on top of each other (the Stingray's red paint panels over its
        # light metal ones); of the candidates about as near as the best, take the outermost,
        # the one you see. Picking by distance alone flipped between them triangle by triangle.
        best = np.min(score, axis=1, keepdims=True)
        close = (score <= best * 1.5 + 0.05) & (facing > 0.6)
        close[np.arange(len(dist)), np.argmin(score, axis=1)] = True
        outward = np.einsum("ikj,ij->ik", cand_pts - points[:, None, :], normals)
        return np.argmax(np.where(close, outward, -np.inf), axis=1)

    def choose_filaments(self, seen: np.ndarray, area: np.ndarray, colors: int, points: np.ndarray | None = None) -> None:
        """Reduce the source colors to `colors` filaments (k-means over the colors,
        weighted by the printed area they cover), most used first. Glass gets a filament
        that differs from everything around it, so that windows show on any hull; points
        are where the seen colors are, to tell what lies around the glass."""
        weight = np.bincount(seen, weights=area, minlength=len(self.colors))
        every = np.where(self.glass, 0.0, weight)
        gone = self._dots(every)
        weight = np.where(gone, 0.0, weight)
        hull = np.where(self.glass, 0.0, weight)
        glass = colors > 1 and hull.sum() > 0 and weight[self.glass].sum() >= GLASS_MIN_MM2
        if not glass:
            centers, lab, k = self._reduce(weight, colors)
        else:
            around = self._around_glass(seen, area, points) if points is not None else hull
            # (at 2 mm a large print shows little more than the window's frame)
            size = float(np.ptp(points, axis=0).max()) if points is not None else 0.0
            reach = GLASS_AROUND_SIZE * size
            wider = self._around_glass(seen, area, points, reach) if reach > GLASS_AROUND_MM else around
            centers, lab, k = self._reduce(hull, colors)
            centers, lab, _ = self._use_slots(centers, lab, hull, 0)       # (the glass comes before free filaments)
            k = len(centers)
            tone, slot = self._glass_filament(centers, lab, weight, around, wider)
            if slot is None and k == colors:
                # no room: the hull makes do with one color less. Where that would cost it its
                # looks, any of its colors not near the glass will do for the glass
                pairs = self._pattern_pairs(hull)
                i, j, differ, lost = _least_missed(centers, lab, hull, pairs)
                # (a little glass isn't worth it either: for its headlights or canopy the F7A Mk II's
                # two dark greys, three quarters of the ship, came out as one)
                small = weight[self.glass].sum() < GLASS_WORTH * lost
                if colors <= 3 or (lost >= HULL_SHARE * hull.sum() and (differ >= GLASS_DE or small)):
                    slot = self._glass_filament(centers, lab, weight, around, wider, any_color=True)[1]
                    if slot is None and small:      # nothing stands out: the one that does most
                        share = np.bincount(lab, weights=around, minlength=k)
                        slot = int(np.argmax(np.linalg.norm(_lab(centers) - _lab(centers[np.argmax(share)]), axis=1)))
                if slot is None:
                    # colors picked anew fit better than two of them mixed (the Asgard's grey
                    # engines went into its beige hull), unless a pattern would lose one
                    fewer = self._reduce(hull, colors - 1)
                    if any(lab[a] != lab[b] and fewer[1][a] == fewer[1][b] for a, b in pairs):
                        fewer = _join(centers, lab, hull, i, j)
                    centers, lab, k = fewer
                    tone, slot = self._glass_filament(centers, lab, weight, around, wider)
            if slot is None:
                centers, slot, k = np.vstack([centers, tone]), k, k + 1
            lab = np.where(self.glass, slot, lab)
        for _ in range(3):
            centers, lab, slot = self._use_slots(centers, lab, hull if glass else weight, colors, slot if glass else None)
            k = len(centers)
            centers, lab, slot = self._unmixed(centers, lab, hull if glass else weight, slot)
            if len(centers) == k:
                break           # (else there is a filament to spare again)
        if glass:
            centers, lab = self._with_glass(centers, lab, weight, around, slot)
        centers, lab, slot = self._colors_first(centers, lab, hull, slot if glass else None, colors)
        k = len(centers)
        centers, self.odd = self._untinted(centers, lab, every)
        order = np.argsort(-np.bincount(lab, weights=weight, minlength=k))   # most area first
        rank = np.empty(k, int)
        rank[order] = np.arange(k)
        self.slot = rank[lab]
        self.hexes = ["#%02X%02X%02X" % tuple(int(round(v)) for v in centers[j]) for j in order]
        self.glass_filament = int(rank[slot]) if glass else None

    def _dots(self, weight) -> np.ndarray:
        """Which source colors there is next to nothing of, with all that look about like them:
        the 600i's red lamps, 1 mm2 in all, had the sixth filament and none of them was printed."""
        L, used = _lab(self.colors), np.flatnonzero(weight > 0)
        alike = np.linalg.norm(L[used, None] - L[None, used], axis=2) < OTHER_DE
        gone = np.zeros(len(L), bool)
        gone[used] = alike @ weight[used] < min(BLENDED_MIN_MM2, DOT_SHARE * weight.sum())
        for ids in self.pattern_colors:
            gone[ids] = False
        return gone

    def _reduce(self, weight: np.ndarray, colors: int):
        """(filament colors, filament of each source color, how many) by k-means."""
        uniq = self.colors
        k = int(max(1, min(colors, int(np.count_nonzero(weight)))))
        pairs = self._pattern_pairs(weight)
        rng = np.random.default_rng(1)
        best, least = None, np.inf
        # One start can settle on poor colors (the Asgard's grey engines went into its beige
        # hull while a few light bits kept a filament), so take the closest of several.
        for _ in range(COLOR_STARTS if k > 1 else 1):
            # k-means++ seeding then Lloyd, on the few distinct colors (area-weighted)
            centers = [uniq[np.argmax(weight)]]
            for _ in range(1, k):
                d = np.min([np.sum((uniq - c) ** 2, axis=1) for c in centers], axis=0) * weight
                centers.append(uniq[rng.choice(len(uniq), p=d / d.sum())] if d.sum() > 0 else uniq[0])
            centers = np.array(centers, float)
            for _ in range(50):
                lab = np.argmin(((uniq[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
                new = np.array([np.average(uniq[lab == j], axis=0, weights=weight[lab == j])
                                if weight[lab == j].sum() > 0 else centers[j] for j in range(k)])
                if np.allclose(new, centers):
                    break
                centers = new
            lab = np.argmin(((uniq[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            # Colors nobody could tell apart share a filament: the Stingray's black matte metal and
            # its dark secondary panels lie on top of each other, and as two filaments the wings
            # came out blotched in both.
            found = _merge_close_colors(centers, lab, weight, k, pairs)
            off = float((((uniq - found[0][found[1]]) ** 2).sum(1) * weight).sum())
            if off < least * (1 - 1e-9):
                best, least = found, off
        return best

    def _use_slots(self, centers, lab, weight, colors: int, glass_slot: int | None = None):
        """Give two colors that share a filament one each when both cover HULL_SHARE of the
        model and anyone could tell them apart: out of a free filament, else out of one that
        covers next to nothing (SPECK_SHARE). A few light bolts kept a filament while the
        PTV's brown seats were printed in its green. An accent goes before a second shade
        too, and with colors 0 that is all it does. Returns (centers, labels, glass slot)."""
        L, total = _lab(self.colors), weight.sum()
        for _ in range(max(colors, len(centers))):
            best = None
            for f in range(len(centers)):
                ids = np.nonzero((lab == f) & (weight > 0))[0]
                if f == glass_slot or len(ids) < 2 or weight[ids].sum() < 2 * HULL_SHARE * total:
                    continue
                gap = _apart(L[ids][:, None], L[ids][None])
                big = weight[ids] >= HULL_SHARE * total / 4      # (what a split starts from isn't a speck)
                gap[~big] = gap[:, ~big] = 0.0
                a, b = np.unravel_index(np.argmax(gap), gap.shape)
                if gap[a, b] < SPLIT_DE:
                    continue
                second = _apart(L[ids], L[ids[b]]) < _apart(L[ids], L[ids[a]])
                w = weight[ids]
                sides = [w[~second].sum(), w[second].sum()]
                if min(sides) < HULL_SHARE * total:
                    continue
                new = np.array([np.average(self.colors[ids[side]], axis=0, weights=w[side]) for side in (~second, second)])
                rest = np.delete(centers, f, axis=0)
                if len(rest) and _apart(_lab(new)[:, None], _lab(rest)[None]).min() < SLOT_DE:
                    continue        # (it would only double a filament there is)
                near = float(_apart(*_lab(new)))
                if near >= SPLIT_DE and (best is None or min(sides) * near > best[0]):
                    best = (min(sides) * near, f, ids[second], new)
            if best is None:
                break
            _, f, moved, new = best
            if len(centers) >= colors:
                gone = self._speck(centers, lab, weight, (f, glass_slot)) if colors else None
                if gone is None:
                    # an accent (the Apollo's red stripes) is worth more than two shades apart
                    swapped = self._swap_shades(centers, lab, weight, f, moved, new, glass_slot)
                    if swapped is None:
                        break
                    centers, lab, glass_slot = swapped
                    continue
                lab, centers = lab.copy(), centers.copy()
                d = np.linalg.norm(_lab(centers) - _lab(centers[gone]), axis=1)
                d[[i for i in (gone, glass_slot) if i is not None]] = np.inf
                lab[lab == gone] = int(np.argmin(d))
                spare = gone
            else:
                lab, spare = lab.copy(), len(centers)
                centers = np.vstack([centers, new[1:]])
            centers[f], centers[spare] = new
            lab[moved] = spare
        return centers, lab, glass_slot

    def _unmixed(self, centers, lab, weight, glass_slot):
        """Colors in a filament that is off in hue go to one of their own kind, if there is one
        about as light: the Redeemer's black guns had one together with its dark red trim, and
        its turrets came out dark red. What a filament has most of stays in it. Returns
        (centers, labels, glass slot)."""
        L, lab, centers = _lab(self.colors), lab.copy(), centers.copy()
        on = np.nonzero((weight > 0) & ~self.glass)[0]
        on = np.setdiff1d(on, np.concatenate([np.asarray(p, int) for p in self.pattern_colors] or [[]]))
        used = np.unique(lab[on])
        for _ in range(8):
            F = _lab(self._untinted(centers, lab, weight)[0])
            off = np.hypot(*(L[on, None] - F[None])[..., 1:].T).T          # color, filament
            light = np.abs(L[on, None, 0] - F[None, :, 0])
            now = off[np.arange(len(on)), lab[on]]
            fits = (now >= TINT_DE)[:, None] & (off < now[:, None] / 2) & (light < SHADE_L) & np.isin(np.arange(len(F)), used)
            far = np.where(fits, np.hypot(off, light), np.inf)
            move = np.isfinite(far.min(axis=1)) if len(on) else np.zeros(0, bool)
            for f in np.unique(lab[on[move]]):
                ids = np.nonzero(lab[on] == f)[0]
                hue = L[on[ids], 1:]
                alike = np.hypot(*(hue[:, None] - hue[None]).T) < TINT_DE
                move[ids[alike[np.argmax(alike @ weight[on[ids]])]]] = False
            if not move.any():
                break
            lab[on[move]] = far.argmin(axis=1)[move]
            for f in used:
                w = np.where(lab == f, weight, 0.0)
                if w.sum() > 0:
                    centers[f] = np.average(self.colors, axis=0, weights=w)
        rest = np.union1d(np.unique(lab[weight > 0]), [] if glass_slot is None else [glass_slot]).astype(int)
        if len(rest) == len(centers):
            return centers, lab, glass_slot
        d = np.linalg.norm(_lab(centers)[:, None] - _lab(centers[rest])[None], axis=2)
        to = d.argmin(axis=1)
        return centers[rest], to[lab], None if glass_slot is None else int(to[glass_slot])

    def _with_glass(self, centers, lab, weight, around, glass_slot: int):
        """Colors that no filament comes near share the one of the windows, if that is about
        theirs and the windows don't lie among them: at four colors the tan panels of a Gladius
        had none, though its amber windows did. Returns (centers, labels)."""
        near = _apart(_lab(self.colors), _lab(centers[glass_slot])) < GLASS_ALIKE_DE
        some = self._other_colors(centers, lab, np.where(self.glass, 0.0, weight), all_of_it=True) & near
        if not some.any() or around[some].sum() >= GLASS_AROUND_SHARE * around.sum():
            return centers, lab
        centers, own = centers.copy(), weight[lab == glass_slot].sum()
        centers[glass_slot] = (centers[glass_slot] * own + weight[some] @ self.colors[some]) / (own + weight[some].sum())
        return centers, np.where(some, glass_slot, lab)

    def _colors_first(self, centers, lab, weight, glass_slot, colors: int):
        """A color that no filament comes near gets a free one, or takes the one of a mere shade,
        if that is close to another one (SHADES_DE) or there is little of it (HULL_SHARE), and
        less is lost by it: the Colossus bomb has red ribs and two dark grays, and at four colors
        the ribs came out black. Returns (centers, labels, glass slot)."""
        L, total = _lab(self.colors), weight.sum()
        for _ in range(max(colors, len(centers))):
            some = np.nonzero(self._other_colors(centers, lab, weight, all_of_it=True))[0]
            if not len(some):
                break
            # (each filament as it is without them: the 600i's blue tinted the gray one it was in,
            # so that gray didn't pass for a shade of the others and kept the blue from a filament)
            plain, others = centers.copy(), np.isin(np.arange(len(lab)), some)
            for f in np.unique(lab[some]):
                rest = np.where((lab == f) & ~others, weight, 0.0)
                if rest.sum() > 0:
                    plain[f] = np.average(self.colors, axis=0, weights=rest)
            F, w = _lab(plain), np.bincount(lab, weights=weight, minlength=len(centers))
            alike = np.linalg.norm(L[some, None] - L[None, some], axis=2) < OTHER_DE
            # (one sees a wrong color sooner than a wrong shade, even where little of it blends in)
            size = alike @ weight[some]
            worth = size * (np.where(size < HULL_SHARE * total, 1.5, 2) * _apart(L[some], F[lab[some]])) ** 2
            free = len(centers) < colors
            if free:
                worth[size < BLENDED_MIN_MM2] = 0.0
                if not worth.any():
                    break
            kin = some[alike[np.argmax(worth)]]
            if free:
                centers = np.vstack([centers, np.average(self.colors[kin], axis=0, weights=weight[kin])])
                lab = lab.copy()
                lab[kin] = len(centers) - 1
                continue
            gap = _apart(F[:, None], F[None])
            shade = (np.hypot(*(F[:, None] - F[None])[..., 1:].T) < TINT_DE) & (w[:, None] <= w[None]) & (w[:, None] > 0)
            shade &= (gap < SHADES_DE) | (w[:, None] < HULL_SHARE * total)
            lost = gap ** 2 * w[:, None] * w[None] / np.maximum(w[:, None] + w[None], 1e-9)
            lost[~shade | np.eye(len(F), dtype=bool)] = np.inf
            if glass_slot is not None:
                lost[glass_slot] = lost[:, glass_slot] = np.inf
            for a, b in self._pattern_pairs(weight):
                lost[lab[a], lab[b]] = lost[lab[b], lab[a]] = np.inf
            i, j = np.unravel_index(np.argmin(lost), lost.shape)
            if lost[i, j] >= worth.max():
                break
            centers, lab, k = _join(centers, lab, weight, i, j)
            if glass_slot is not None:
                glass_slot -= glass_slot > max(i, j)
            centers = np.vstack([centers, np.average(self.colors[kin], axis=0, weights=weight[kin])])
            lab[kin] = k
        return centers, lab, glass_slot

    def _swap_shades(self, centers, lab, weight, f: int, moved, new, glass_slot):
        """Filament f as the two colors in `new`, where those are as different as ACCENT_DE,
        by printing the two filaments nearest to each other in their mix. None if they
        aren't, or if any two left are easy to tell apart or belong to a pattern."""
        if _apart(*_lab(new)) < ACCENT_DE:
            return None
        k = len(centers)
        centers, lab = np.vstack([centers, new[1:]]), lab.copy()
        centers[f] = new[0]
        lab[moved] = k
        gap = _apart(_lab(centers)[:, None], _lab(centers)[None])
        np.fill_diagonal(gap, np.inf)
        if glass_slot is not None:
            gap[glass_slot] = gap[:, glass_slot] = np.inf
        for a, b in self._pattern_pairs(weight):
            gap[lab[a], lab[b]] = gap[lab[b], lab[a]] = np.inf
        i, j = sorted(int(v) for v in np.unravel_index(np.argmin(gap), gap.shape))
        if gap[i, j] >= SHADES_DE:
            return None
        centers, lab, _ = _join(centers, lab, weight, i, j)
        return centers, lab, glass_slot - (glass_slot > j) if glass_slot is not None else None

    def _speck(self, centers, lab, weight, keep) -> int | None:
        """The filament that covers least, if that is under SPECK_SHARE and no pattern needs it."""
        w = np.bincount(lab, weights=weight, minlength=len(centers))
        for a, b in self._pattern_pairs(weight):
            if lab[a] != lab[b]:
                w[[lab[a], lab[b]]] = np.inf
        w[[i for i in keep if i is not None]] = np.inf
        least = int(np.argmin(w))
        return least if w[least] < SPECK_SHARE * weight.sum() else None

    def _around_glass(self, seen, area, points, reach: float | None = None) -> np.ndarray:
        """The printed area of each source color within `reach` (GLASS_AROUND_MM) of glass."""
        from scipy.spatial import cKDTree
        pane = self.glass[seen]
        dist, _ = cKDTree(points[pane]).query(points[~pane], distance_upper_bound=reach or GLASS_AROUND_MM, workers=-1)
        near = np.isfinite(dist)
        return np.bincount(seen[~pane][near], weights=area[~pane][near], minlength=len(self.colors))

    def _glass_filament(self, centers, lab, weight, around, wider, any_color: bool = False):
        """(color for the glass, the hull filament that already serves or None). The ship's
        own glass color when it stands out from what surrounds it, else the first of
        GLASS_COLORS that does. any_color: take the hull filament nearest to it that
        stands out, or a near black one, whatever its color. wider: like around, but farther
        out on a large print."""
        share = np.bincount(lab, weights=around, minlength=len(centers))
        hull = _lab(centers)
        beside = share >= GLASS_AROUND_SHARE * max(share.sum(), 1e-9)
        if share.sum() <= 0:
            beside[:] = True
        # (clear glass is plain white in the files and says nothing)
        own = self.glass & (np.abs(self.colors - NEUTRAL_RGB).max(axis=1) > 1) & (weight > 0)
        # (a missile's seeker or a lamp doesn't set the color of a whole ship's clear windows)
        own &= weight[own].sum() >= GLASS_OWN_SHARE * weight[self.glass].sum()
        own = [np.average(self.colors[own], axis=0, weights=weight[own])] if own.any() else []
        tones = np.array([*own, *GLASS_COLORS], float)
        apart = np.linalg.norm(_lab(tones)[:, None] - hull[None, beside], axis=2).min(axis=1)
        clear = np.nonzero(apart[:-1] >= GLASS_DE)[0]
        pick = int(clear[0]) if len(clear) else int(np.argmax(apart[:-1]))
        pick = pick if apart[pick] >= GLASS_DE_MIN else int(np.argmax(apart))
        tone = tones[pick]
        # a filament the hull uses elsewhere will do if it is about that color
        alike = np.linalg.norm(hull - _lab(tone), axis=1)
        apart = np.linalg.norm(hull[:, None] - hull[None, beside], axis=2).min(axis=1)
        if any_color and not (apart >= GLASS_DE).any() and share.sum() > 0:
            # all of them touch the glass: at least not the one there is most of
            apart = np.linalg.norm(hull - hull[np.argmax(share)], axis=1)
            apart[apart >= GLASS_DE_MIN] += GLASS_DE
        differ = np.linalg.norm(hull[:, None] - hull[None], axis=2) >= GLASS_DE
        served = np.where(apart < GLASS_DE, np.inf, alike)
        best = int(np.argmin(served))
        gray = max(np.hypot(*hull[best][1:]), np.hypot(*_lab(tone)[1:]) if pick < len(own) else 0) < GLASS_TINT
        # Dark glass isn't to share the hull's accent color: it passed for steel blue on the 600i,
        # and the blue panel in front of its roof window ran into the window.
        smoke = bool(len(own)) and pick >= len(own) and np.linalg.norm(hull - _lab(own[0]), axis=1).min() < GLASS_DE_MIN
        if any_color or ((gray or smoke) and served[best] < GLASS_ALIKE_DE):
            # nothing reads as a window like the hull's own black: with the frame around it a
            # canopy is one dark shape, as long as there is another color outside. (Light gray
            # is about the color of clear glass, and the Apollo Triage's windows went pale with it.)
            black = np.linalg.norm(hull - _lab(np.array(GLASS_COLORS[0], float)), axis=1)
            dark = int(np.argmin(black))
            outside = np.bincount(lab, weights=wider, minlength=len(centers))
            if black[dark] < GLASS_DE_MIN and differ[dark] @ outside >= GLASS_DARK_SHARE * outside.sum() > 0:
                return tone, dark
        if any_color:
            # windows in the Apollo's stripe red look wrong: rather a color like glass, though a
            # little of what's around them is about the same
            odd = np.linalg.norm(hull[:, None] - _lab(np.array(GLASS_COLORS, float))[None], axis=2).min(axis=1) > GLASS_ODD_DE
            clear_of = differ @ share
            fit = ~odd & (clear_of >= GLASS_CLEAR_SHARE * share.sum())
            if fit.any() and not (~odd & (apart >= GLASS_DE)).any():
                return tone, int(np.argmax(np.where(fit, clear_of, -1.0)))
        return tone, best if served[best] < (np.inf if any_color else GLASS_ALIKE_DE) else None

    def _pattern_pairs(self, weight) -> list[tuple[int, int]]:
        """Pairs of colors that lie side by side in a pattern and can be told apart: a
        camo's black and dark green are close, but merged the camo loses a color."""
        L = _lab(self.colors)
        return [(a, b) for ids in self.pattern_colors for i, a in enumerate(ids) for b in ids[:i]
                if weight[a] > 0 and weight[b] > 0 and np.linalg.norm(L[a] - L[b]) >= PATTERN_COLOR_DE]

    def _untinted(self, centers, lab, weight):
        """(the filament colors without the tint of small parts in quite another color, which
        source colors those are)."""
        L, F, centers, odd = _lab(self.colors), _lab(centers), centers.copy(), self._other_colors(centers, lab, weight)
        for f in np.unique(lab[odd]):
            ids = np.nonzero((lab == f) & (weight > 0))[0]
            alike = np.hypot(*(L[ids, None] - L[None, ids])[..., 1:].T) < OTHER_DE
            # it is for what would look worst in the others: a 315p has as much dark gray as
            # blue, and only the gray is about right in black
            other = _apart(L[ids, None], np.delete(F, f, axis=0)[None]).min(axis=1, initial=100.0)
            need = weight[ids] * (1 + other ** 2)
            most = alike[np.argmax(alike @ need)]
            # (tinted enough, it is none of its colors: the blue stripes of a white 315p, with
            # some brown in the same filament, all blended in and left it without any use)
            keep = ids[~odd[ids]] if need[~odd[ids]].sum() >= need[most].sum() / 2 else ids[most]
            centers[f] = np.average(self.colors[keep], axis=0, weights=weight[keep])
        return centers, self._other_colors(centers, lab, weight)

    def _other_colors(self, centers, lab, weight, all_of_it: bool = False) -> np.ndarray:
        """Which source colors print as quite another color, for want of a filament. What there
        is a lot of only counts with all_of_it: it makes the ship's looks, in whatever comes
        nearest."""
        L = _lab(self.colors)
        odd = (np.hypot(*(L - _lab(centers)[lab])[:, 1:].T) >= OTHER_DE) & (weight > 0)
        for ids in self.pattern_colors:
            odd[ids] = False
        if all_of_it:
            return odd
        some = np.nonzero(odd)[0]
        alike = np.linalg.norm(L[some, None] - L[None, some], axis=2) < OTHER_DE
        odd[some] = alike @ weight[some] < HULL_SHARE * weight.sum()
        return odd

    def blended(self, mesh, seen) -> "SurfacePaint":
        """The same paint for one shape of a print, where small parts that would come out in
        quite another color take the color around them: the Gladius has a red hose on its green
        side, and with four filaments it was tan. seen: the sample each face of the mesh shows."""
        from scipy.spatial import cKDTree
        from .paintcut import whole_panels
        small = self.odd[self.color_of[seen]]
        if small.all() or not small.any():
            return self
        P, N, view = mesh.triangles_center, np.asarray(mesh.face_normals), copy.copy(self)
        rest, seen = np.flatnonzero(~small), seen.copy()
        hull = cKDTree(P[rest]), N[rest], seen[rest]
        seen[small], deep = _facing_alike(*hull, P[small], N[small])
        nearest = self.look(seen)
        whole = whole_panels(mesh, nearest, small, deep)
        for color in np.unique(whole[whole != nearest]):
            there, moved = rest[nearest[rest] == color], np.flatnonzero((whole == color) & (nearest != color))
            seen[moved] = seen[there[cKDTree(P[there]).query(P[moved])[1]]]
        reach = BLEND_REACH * np.sqrt(np.median(mesh.area_faces[small]))
        view.around = hull, (cKDTree(P[small]), N[small], seen[small], reach)
        return view

    def _beside(self, points, normals) -> np.ndarray:
        """What each point on the print shows instead of a small part in quite another color:
        what that part of it takes, or the nearest there is."""
        hull, panels = self.around
        out, _ = _facing_alike(*panels[:3], points, normals, panels[3])
        rows = np.flatnonzero(out < 0)
        if len(rows):
            out[rows], _ = _facing_alike(*hull, points[rows], normals[rows])
        return out

    def filament(self, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Filament index (0-based) of each point, measured exactly."""
        return self.slot[self.nearest(points, normals, exact=True)]


def paint_faces(mesh: trimesh.Trimesh, parts, colors: int, log=print) -> tuple[np.ndarray, list[str]]:
    """Paint the printed surface from the original model: each output triangle takes the
    color of the nearest original surface, and the colors are reduced to `colors`
    filaments. Returns (filament number 1..colors per face, filament colors as #RRGGBB,
    most used first). paint_mesh cuts the triangles along the paint lines instead."""
    sp = SurfacePaint(parts)
    seen = sp.nearest(mesh.triangles_center, mesh.face_normals)
    sp.choose_filaments(seen, np.asarray(mesh.area_faces), colors, mesh.triangles_center)
    faces = _smooth_labels(mesh, sp.slot[seen] + 1, len(sp.hexes))
    log(f"  painted in {len(sp.hexes)} color(s): {', '.join(sp.hexes)}")
    return faces.astype(np.int32), sp.hexes


def paint_mesh(mesh: trimesh.Trimesh, parts, colors: int, log=print, detail_mm: float = 0.0, nozzle_mm: float = 0.4):
    """Paint the printed surface with crisp color lines: the triangles along each paint
    line are refined and then cut exactly where the color changes, so the line runs
    through the triangles instead of zigzagging along their edges. Returns (cut mesh,
    filament number 1..colors per face, filament colors as #RRGGBB, most used first).
    detail_mm: color patches narrower than about this, or smaller than its square, take
    the color around them (0 keeps everything a nozzle can print)."""
    meshes, labels, hexes = paint_meshes([(mesh, None)], parts, colors, log, detail_mm, nozzle_mm)
    return meshes[0], labels[0], hexes


def paint_meshes(meshes: list[tuple], parts, colors: int, log=print, detail_mm: float = 0.0, nozzle_mm: float = 0.4,
                 middle=None, report: dict | None = None):
    """paint_mesh for the shapes of a model in pieces, in the same filaments: [(mesh, takes)],
    where takes(part, points) says which points on the model's surface a shape shows (None:
    all of them). middle: see voxelize. report: gets the colors that small parts would have
    with more filaments ("blended"). Returns (cut meshes, filament numbers per face of each,
    filament colors)."""
    from .paintcut import cut_paint_lines, cut_pattern
    paint = SurfacePaint(parts)
    looks = [paint.only(takes) if takes is not None else paint for _, takes in meshes]
    area = np.concatenate([np.asarray(m.area_faces) for m, _ in meshes])
    points = np.vstack([m.triangles_center for m, _ in meshes])
    seen = [sp.nearest_sample(m.triangles_center, m.face_normals) for sp, (m, _) in zip(looks, meshes)]
    paint.choose_filaments(paint.color_of[np.concatenate(seen)], area, colors, points)
    seen, thin = hoses.paint_over(paint, looks, [m for m, _ in meshes], seen, nozzle_mm)
    if thin:
        paint.choose_filaments(paint.color_of[np.concatenate(seen)], area, colors, points)
        log(f"  {thin} hose(s) too thin for a color of their own take the one they lie on")
    figure = figureprint.keep_features(paint, colors, lambda n: paint.choose_filaments(paint.color_of[np.concatenate(seen)], area, n, points), log)
    k = len(paint.hexes)
    out, labels = [], []
    for sp, (mesh, _), sample in zip(looks, meshes, seen):
        sp.slot, sp.hexes, sp.odd = paint.slot, paint.hexes, paint.odd
        if not figure:
            sp = sp.blended(mesh, sample)
        if (sp.worn[sp.face_of[sp.ids]] >= 0).any():
            # the panels in a camo count as one color first, so that their outlines come out
            # as smooth as any other paint line; then the camo is cut inside them
            m, faces = cut_paint_lines(mesh, sp.region, k + 1, detail_mm=detail_mm, log=log, nozzle_mm=nozzle_mm, middle=middle)
            m, faces = cut_pattern(m, faces, k, sp.pattern_filament, k, log=log,
                                   **(figureprint.FINE if figure else {"detail_mm": detail_mm}))
        else:
            m, faces = cut_paint_lines(mesh, sp.filament, k, detail_mm=detail_mm, log=log, nozzle_mm=nozzle_mm, middle=middle)
        out.append(m)
        labels.append((faces + 1).astype(np.int32))
    log(f"  painted in {k} color(s): {', '.join(paint.hexes)}")
    few = [] if figure else _blended_names(paint, np.bincount(paint.color_of[np.concatenate(seen)], area, len(paint.colors)))
    if few:
        log(f"  small parts in {', '.join(few)} take the color around them: more colors would show theirs")
    if report is not None:
        report["blended"] = few
    if paint.glass_filament is not None:
        log(f"  windows and other glass in {paint.hexes[paint.glass_filament]}")
    return out, labels, paint.hexes


def _blended_names(paint, size) -> list[str]:
    """The colors of small parts that take the one around them, most of it first: the name of
    the nearest spool and the color itself. size: how much of each source color there is (mm^2)."""
    out = {}
    for i in np.argsort(-size):
        if paint.odd[i] and size[i] >= BLENDED_MIN_MM2:
            color = "#%02X%02X%02X" % tuple(int(round(v)) for v in paint.colors[i])
            out.setdefault(closest_filament(color), color)
    return [f"{name} {color}" for name, color in out.items()]


# Filament colors closer than this (CIE76 delta E) are merged into one
SAME_COLOR_DE = 12.0
# ...except a pattern's own colors, down to this
PATTERN_COLOR_DE = 4.0


# Glass on a print is opaque, and most of it is near black in the game files, like many
# hulls. It gets the first of these colors (after its own) that is at least GLASS_DE away
# from every filament covering GLASS_AROUND_SHARE of the surface within GLASS_AROUND_MM.
GLASS_COLORS = [(28, 32, 38), (74, 104, 132), (150, 190, 215), (200, 140, 50)]   # smoke, steel blue, pale blue, amber
GLASS_DE = 25.0
GLASS_DE_MIN = 15.0      # near enough to that to pass over amber, which looks least like glass
GLASS_AROUND_MM = 2.0
GLASS_AROUND_SIZE = 0.02 # ...or, for black windows, within this much of a large print's size
GLASS_AROUND_SHARE = 0.1
GLASS_ALIKE_DE = 20.0    # a hull filament this close to the glass color can serve for both
GLASS_ODD_DE = 35.0      # a hull color this far from all of GLASS_COLORS looks odd as a window
GLASS_CLEAR_SHARE = 0.8  # ...so one that shows against this much of the surroundings goes first
GLASS_TINT = 10.0        # glass and hull colors with less color than this are gray
GLASS_DARK_SHARE = 0.4   # a black window does with less: frames are black too
HULL_SHARE = 0.05        # a hull color covering this much isn't given up for glass while another way is left
SPLIT_DE = 11.0          # two colors sharing a filament get one each from this far apart (the PTV's
                         # brown seats and green hull are 11.7, grays that pass for one color 10)
ACCENT_DE = 25.0         # a color this far from the one it shares a filament with is an accent...
SHADES_DE = 15.0         # ...and gets the filament of one of two shades nearer to each other than this
SLOT_DE = 8.0            # a color given a filament of its own is at least this far from the others
SPECK_SHARE = 0.01       # a filament for less than this can go to a color the hull shows more of
TINT_DE = 10.0           # a color in a filament this far off in hue or depth (a and b of Lab) goes...
SHADE_L = 25.0           # ...to one of its own kind that isn't lighter or darker than it by more than this
OTHER_DE = 20.0          # this far off it is another color, not another shade: small parts blend in instead
BLENDED_MIN_MM2 = 2.0    # ...and with this much of it all together that is worth telling
DOT_SHARE = 1e-4         # ...less than this share of the model gets no filament at all
BLEND_REACH = 4.0        # ...as far as this many times the size of a triangle around them
COLOR_STARTS = 24        # tries at picking the filament colors, the closest one is kept
GLASS_OWN_SHARE = 0.1    # tinted glass sets the glass color from this share of all the glass up
GLASS_WORTH = 0.04       # glass covering less than this much of a hull color never costs the hull that color
GLASS_MIN_MM2 = 4.0      # less glass than this (a lamp or two) isn't worth a filament


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 to CIE L*a*b* (D65)."""
    c = np.asarray(rgb, float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How different two L*a*b* colors look: CIE76 or CIEDE2000, whichever says more. The
    first makes little of a brown next to a dark green, the second of two dark grays."""
    from skimage.color import deltaE_ciede2000
    a, b = np.broadcast_arrays(a, b)
    return np.maximum(np.linalg.norm(a - b, axis=-1), deltaE_ciede2000(a, b))


def _merge_close_colors(centers: np.ndarray, lab: np.ndarray, weight: np.ndarray, k: int, apart=()):
    """Merge the two nearest filament colors while they're within SAME_COLOR_DE; the
    merged color is their area-weighted mix. apart: pairs of source colors that keep
    filaments of their own when they have them. Returns (centers, labels, k)."""
    centers = np.array(centers, float)
    lab = lab.copy()
    while k > 1:
        L = _lab(centers)
        d = np.sqrt(((L[:, None] - L[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        for a, b in apart:
            d[lab[a], lab[b]] = d[lab[b], lab[a]] = np.inf
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= SAME_COLOR_DE:
            break
        centers, lab, k = _join(centers, lab, weight, i, j)
    return centers, lab, k


def _facing_alike(tree, facing, sample, points, normals, reach: float = np.inf):
    """(the sample nearest to each point, how far it is; -1 and inf where none is within reach).
    What faces the other way, like the far side of a wing, only counts when there is nothing else."""
    out, far, rows = np.full(len(points), -1, np.int64), np.full(len(points), np.inf), np.arange(len(points))
    for k in (8, 64, 512):
        dist, i = (x.reshape(len(rows), -1) for x in tree.query(points[rows], k=min(k, tree.n), distance_upper_bound=reach))
        there = np.isfinite(dist)
        i = np.where(there, i, 0)
        ok = there & (np.einsum("ij,ikj->ik", normals[rows], facing[i]) > -0.2)
        found, pick = ok.any(axis=1) | (there[:, 0] if reach == np.inf else False), (np.arange(len(rows)), ok.argmax(axis=1))
        out[rows[found]], far[rows[found]] = sample[i[pick]][found], dist[pick][found]
        rows = rows[~ok.any(axis=1)]
        if not len(rows):
            break
    return out, far


def _join(centers, lab, weight, i: int, j: int):
    """Filaments i and j as one, in their area-weighted mix: (centers, labels, k)."""
    i, j = min(i, j), max(i, j)
    centers, lab = centers.copy(), lab.copy()
    wi, wj = weight[lab == i].sum(), weight[lab == j].sum()
    centers[i] = (centers[i] * wi + centers[j] * wj) / max(wi + wj, 1e-9)
    lab[lab == j] = i
    lab[lab > j] -= 1
    return np.delete(centers, j, axis=0), lab, len(centers) - 1


def _least_missed(centers, lab, weight, apart=()):
    """The two filaments that change the model least as one: alike, or one of them hardly
    used. (By likeness alone the Railen lost its dark grey panels while a few thin cyan
    strips kept a filament.) Returns (i, j, how different they are, the area of the smaller)."""
    L = _lab(centers)
    d = np.sqrt(((L[:, None] - L[None]) ** 2).sum(-1))
    w = np.bincount(lab, weights=weight, minlength=len(centers))
    cost = d ** 2 * (w[:, None] * w[None]) / np.maximum(w[:, None] + w[None], 1e-9)
    for a, b in apart:
        if lab[a] != lab[b]:
            cost[lab[a], lab[b]] = cost[lab[b], lab[a]] = cost[lab[a], lab[b]] + 1e12   # last to go
    np.fill_diagonal(cost, np.inf)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return int(i), int(j), float(d[i, j]), float(min(w[i], w[j]))


def _smooth_labels(mesh: trimesh.Trimesh, labels: np.ndarray, k: int, passes: int = 5) -> np.ndarray:
    """Clear specks: a triangle takes the color most of its neighbours share when its own
    is shared by at most one of them (stray triangles and thin strands shrink away)."""
    adj = np.asarray(mesh.face_adjacency)
    if len(adj) == 0:
        return labels
    lab = labels.copy()
    n = len(lab)
    for _ in range(passes):
        votes = np.zeros((n, k + 1), np.int32)
        np.add.at(votes, (adj[:, 0], lab[adj[:, 1]]), 1)
        np.add.at(votes, (adj[:, 1], lab[adj[:, 0]]), 1)
        own = votes[np.arange(n), lab]
        best = np.argmax(votes, axis=1)
        # a triangle sharing its color with at most one neighbour, while two or more share
        # another, takes theirs (stray specks and one-triangle strands both go)
        flip = (own <= 1) & (votes.max(axis=1) >= 2) & (best != lab)
        if not flip.any():
            break
        lab[flip] = best[flip]
    return lab


# Bambu Lab PLA Basic colors (approximate), to say which spool suits each painted slot
BAMBU_PLA_BASIC = {
    "Jade White": "#FFFFFF", "Light Gray": "#D1D3D5", "Silver": "#A6A9AA", "Gray": "#8E9089",
    "Dark Gray": "#545454", "Black": "#000000", "Blue Gray": "#5B6579", "Beige": "#F7E6DE",
    "Gold": "#E4BD68", "Bronze": "#847D48", "Brown": "#9D432C", "Cocoa Brown": "#6F5034",
    "Red": "#C12E1F", "Maroon Red": "#9D2235", "Magenta": "#EC008C", "Pink": "#F55A74",
    "Orange": "#FF6A13", "Pumpkin Orange": "#FF9016", "Yellow": "#F4EE2A",
    "Sunflower Yellow": "#FEC600", "Bright Green": "#BECF00", "Bambu Green": "#00AE42",
    "Mistletoe Green": "#3F8E43", "Turquoise": "#00B1B7", "Cyan": "#0086D6",
    "Cobalt Blue": "#0056B8", "Blue": "#0A2989", "Purple": "#5E43B7", "Indigo Purple": "#482960",
}


# Clear filament, for the stand. A color of its own, so it never shares a slot with the
# model's white; Bambu Studio shows it as this pale blue.
CLEAR = "#EAF4F8"


def closest_filament(hex_color: str) -> str:
    """The Bambu PLA Basic color that looks nearest to hex_color (CIEDE2000: by plain RGB
    distance near-black and dark green came out as Indigo Purple)."""
    from skimage.color import deltaE_ciede2000
    if hex_color.upper() == CLEAR:
        return "Clear"

    def rgb(h):
        h = h.lstrip("#")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    spools = _lab([rgb(h) for h in BAMBU_PLA_BASIC.values()])
    lab = np.broadcast_to(_lab(rgb(hex_color)), spools.shape)
    return list(BAMBU_PLA_BASIC)[int(np.argmin(deltaE_ciede2000(lab, spools)))]


def write_bambu_3mf(out: Path, bodies: list[tuple[str, trimesh.Trimesh]], faces: dict[str, np.ndarray],
                    colors: list[str], title: str = "model") -> Path:
    """A 3MF that Bambu Studio opens in its colors: each triangle carries its color as a
    standard 3MF color group entry, which Bambu Studio offers to match to filaments when
    it opens the file. (Bambu's own paint_color marks only filament slots, and Bambu
    drops the filament colors of a 3MF it didn't write itself, so a Stingray came out in
    whatever filaments the printer had loaded.) Bodies without painting stay uncolored."""
    import io
    import zipfile
    from xml.sax.saxutils import escape
    out = Path(out)
    objects, items = [], []
    group = len(bodies) + 1   # the color group's resource id, after the objects
    for k, (name, m) in enumerate(bodies, start=1):
        v = np.asarray(m.vertices, float)
        f = np.asarray(m.faces, int)
        paint = faces.get(name)
        buf = io.StringIO()
        # the 3MF spec wants an object-level property when its triangles carry their own
        props = f' pid="{group}" pindex="0"' if paint is not None and colors else ""
        buf.write(f'  <object id="{k}" type="model" name="{escape(name)}"{props}>\n   <mesh>\n    <vertices>\n')
        buf.writelines(f'     <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n' for x, y, z in v)
        buf.write('    </vertices>\n    <triangles>\n')
        for i, (a, b, c) in enumerate(f):
            n = int(paint[i]) if paint is not None else 0
            extra = f' pid="{group}" p1="{n - 1}"' if 0 < n <= len(colors) else ""
            buf.write(f'     <triangle v1="{a}" v2="{b}" v3="{c}"{extra}/>\n')
        buf.write('    </triangles>\n   </mesh>\n  </object>\n')
        objects.append(buf.getvalue())
        items.append(f'  <item objectid="{k}" printable="1"/>\n')
    palette = (f'  <m:colorgroup id="{group}">\n' + "".join(f'   <m:color color="{c.upper()}FF"/>\n' for c in colors)
               + '  </m:colorgroup>\n') if colors else ""
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
             ' xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n'
             f' <metadata name="Title">{escape(title)}</metadata>\n'
             ' <metadata name="Application">Meshyard</metadata>\n'
             ' <metadata name="LicenseTerms">Personal use only. Not for sharing or sale.</metadata>\n'
             ' <resources>\n' + palette + "".join(objects) + ' </resources>\n <build>\n' + "".join(items) + ' </build>\n</model>\n')
    # Only the model: with Meshyard's own settings files beside it, Bambu Studio skipped
    # the colors and opened the ship all grey.
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
                     ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
                     ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n</Types>\n')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
            '</Relationships>\n')
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
    return out


CANOPY_SINK_M = 0.02
CANOPY_MIN_M = 0.6      # smaller "canopies" are fittings on one (the Alpha Wolf's air intake), not windows


def _fill_glassless_canopies(scene, by_node: dict) -> list[tuple[str, trimesh.Trimesh]]:
    """Some exports leave a canopy's glass out (F7C-M Mk II pilot canopy), which prints
    as an open frame showing the cockpit. Glass prints opaque anyway, so close each
    canopy that has no glass part with the convex hull of its frame."""
    g = scene.graph
    children: dict[str, list] = {}
    parent: dict[str, str] = {}
    for a, b, *_ in g.to_edgelist():
        children.setdefault(a, []).append(b)
        parent[b] = a
    is_canopy = lambda n: "canopy" in n.lower() and not re.search(r"(?i)btn|button|switch|hinge|glow|^dec_", n)

    def canopy_above(n):
        while n in parent:
            n = parent[n]
            if is_canopy(n):
                return True
        return False

    out = []
    # an assembly = the topmost canopy node (often a pivot) and everything under it;
    # trimesh splits each mesh into one node per material, so test the whole subtree
    for node in [n for n in g.nodes if is_canopy(n) and not canopy_above(n)]:
        stack, names = [node], []
        while stack:
            n = stack.pop()
            names.append(n)
            stack.extend(children.get(n, []))
        if any("glass" in n.lower() or "glass" in _material(scene, n) for n in names):
            continue
        frame = [by_node[n] for n in names if n in by_node]
        if not frame or sum(len(m.vertices) for m in frame) < 4:
            continue
        pts = np.vstack([m.vertices for m in frame])
        try:
            hull = trimesh.convex.convex_hull(pts)
        except Exception:
            continue
        # a touch smaller, so that the frame's own paint stays on top where the two meet
        size = float(np.max(hull.extents))
        middle = hull.bounds.mean(axis=0)
        hull.vertices = middle + (hull.vertices - middle) * (1 - 2 * CANOPY_SINK_M / max(size, 4 * CANOPY_SINK_M))
        hull.metadata["kind"] = panellines.GLASS if size >= CANOPY_MIN_M else panellines.BARE
        hull.metadata["rgb"] = frame[0].metadata.get("rgb", NEUTRAL_RGB)
        out.append((f"{node}_glass", hull))
    return out


def _material(scene, node: str) -> str:
    """Lower-case material name of a node's mesh ('' if none)."""
    try:
        geom = scene.geometry.get(scene.graph[node][1])
    except (ValueError, KeyError, TypeError):
        return ""
    return (getattr(getattr(getattr(geom, "visual", None), "material", None), "name", None) or "").lower()


def real_size(parts) -> list[float]:
    """The model's own size in game meters, Z-up: length/width along X and Y, height on Z."""
    lo, hi = _bounds(parts)
    ex = hi - lo
    return [float(ex[0]), float(ex[2]), float(ex[1])]  # Y-up input


def _orient_and_scale(parts, size_mm: float, tilt_deg: float = 0.0, ratio: float = 0.0,
                      roll_deg: float = 0.0, nose_right: bool = True, sheets=None) -> tuple[float, np.ndarray]:
    """Turn the model Z-up with its nose to +x (see NOSE_RIGHT), tilt it (roll_deg about
    its length, right wing down for positive) and incline it (tilt_deg, nose up for
    positive), then size it. ratio is the N of a 1:N scale; without one the longest side
    becomes size_mm. Characters (nose_right False) keep facing the stand's front. The
    detail sheets (relief.Relief) come along. Returns the scale in mm per game meter, and
    the whole move from the model file to the print (4x4)."""
    turn = NOSE_RIGHT @ Y_UP_TO_Z_UP if nose_right else Y_UP_TO_Z_UP
    for _, m in parts:
        m.apply_transform(turn)
    if sheets is not None:
        sheets.move(turn)
    lo, hi = _bounds(parts)
    c = (lo + hi) / 2
    rot = np.eye(4)
    if roll_deg:   # about the nose axis: +x
        rot = trimesh.transformations.rotation_matrix(math.radians(roll_deg), [1, 0, 0], c) @ rot
    if tilt_deg:   # about the stand's left-right axis: nose (+x) up for positive
        rot = trimesh.transformations.rotation_matrix(math.radians(-tilt_deg), [0, 1, 0], c) @ rot
    if roll_deg or tilt_deg:
        for _, m in parts:
            m.apply_transform(rot)
        if sheets is not None:
            sheets.move(rot)
        lo, hi = _bounds(parts)
    extent = float(np.max(hi - lo))
    if extent <= 0:
        raise ValueError("Model has zero size")
    scale = 1000.0 / ratio if ratio > 0 else size_mm / extent
    for _, m in parts:
        m.apply_scale(scale)
    if sheets is not None:
        sheets.move(np.eye(4), scale)
    move = np.diag([scale, scale, scale, 1.0]) @ rot @ turn
    split.move_joints(parts, move)
    return scale, move


def _bounds(parts):
    return (np.min([m.bounds[0] for _, m in parts], axis=0),
            np.max([m.bounds[1] for _, m in parts], axis=0))


def _obb(mesh: trimesh.Trimesh):
    """(transform, extents) of the oriented bounding box, extents sorted with axis indices."""
    try:
        obb = mesh.bounding_box_oriented
        return obb.primitive.transform, np.asarray(obb.primitive.extents, float)
    except Exception:  # degenerate (flat or tiny) geometry
        lo, hi = mesh.bounds
        return trimesh.transformations.translation_matrix((lo + hi) / 2), hi - lo


def thicken_part(mesh: trimesh.Trimesh, target_mm: float) -> float:
    """Scale a slender part across its long axis so its cross-section is at least target_mm.
    Returns the factor used (1.0 = unchanged)."""
    T, ext = _obb(mesh)
    order = np.argsort(ext)
    thick = ext[order[1]]  # the larger of the two minor dimensions
    if thick <= 1e-9 or thick >= target_mm:
        return 1.0
    k = min(target_mm / thick, 50.0)
    s = np.ones(3)
    s[order[0]] = min(k, target_mm / max(ext[order[0]], 1e-9))
    s[order[1]] = k
    M = T @ np.diag([*s, 1.0]) @ np.linalg.inv(T)
    mesh.apply_transform(M)
    return float(k)


def slender_parts(parts, min_mm: float, limit: int = 60) -> list[dict]:
    """Parts that are rod- or blade-like and thinner than min_mm at print scale
    (antennas, barrels, pitot tubes, fins). Used for the per-part list in the app."""
    out = []
    for name, m in parts:
        _, ext = _obb(m)
        a, b, c = sorted(ext)
        rod = b < max(min_mm * 2, 0.5) and c > 4 * max(b, 1e-6)
        if rod and b < min_mm * 1.5:
            out.append({"name": name, "length_mm": round(float(c), 1), "thickness_mm": round(float(b), 2),
                        "too_thin": bool(b < min_mm)})
    out.sort(key=lambda d: (not d["too_thin"], -d["length_mm"]))
    return out[:limit]


def analyze(glb: Path, opts: PrintOptions) -> dict:
    """What the print would look like before running it: size, scale and the slender parts."""
    parts = load_parts(Path(glb), opts.exclude_nodes, opts.mount_kinds)
    real = real_size(parts)
    scale, _ = _orient_and_scale(parts, opts.size_mm, opts.tilt_deg, opts.scale, opts.roll_deg,
                                 not opts.figure)
    lo, hi = _bounds(parts)
    return {"parts": len(parts), "scale": _scale_text(scale), "size_mm": [round(float(x), 1) for x in hi - lo],
            "real_m": [round(x, 2) for x in real],
            "min_feature_mm": round(opts.min_feature_mm, 2), "slender": slender_parts(parts, opts.min_feature_mm),
            "items": split.list_items(parts)}


def apply_overrides(parts, opts: PrintOptions, log=print):
    """Remove or thicken the parts the user picked; auto-thicken slender parts in parts mode."""
    kept = []
    for name, m in parts:
        o = opts.part_overrides.get(name) or {}
        action = o.get("action", "auto")
        if action == "remove":
            log(f"  removed {name}")
            continue
        if action == "thicken" and float(o.get("mm") or 0) > 0:
            k = thicken_part(m, float(o["mm"]))
            if k > 1:
                log(f"  thickened {name} x{k:.1f} to {float(o['mm']):g} mm")
        kept.append((name, m))
    if not kept:
        raise ValueError("Every part was removed")
    return kept


_parts_cache: dict = {}


def _cached_parts(glb: Path, exclude: list[str], mount_kinds: dict | None = None):
    """load_parts, kept for the last couple of models: moving the peg asks again and
    again about the same model. Returns copies (posing and scaling change them)."""
    key = (str(glb), glb.stat().st_mtime_ns, tuple(exclude or ()), json.dumps(mount_kinds or {}, sort_keys=True, default=str))
    if key not in _parts_cache:
        if len(_parts_cache) >= 2:
            _parts_cache.pop(next(iter(_parts_cache)))
        _parts_cache[key] = load_parts(glb, exclude, mount_kinds)
    return [(n, m.copy()) for n, m in _parts_cache[key]]


# the peg is placed on a coarser grid than the print's: seconds, not minutes
PEG_PREVIEW_VOXEL_MM = 0.5
PEG_PREVIEW_FIGURE_VOXEL_MM = 0.2    # legs and feet are thin: a coarse grid picks another spot
PEG_PREVIEW_MAX_VOXELS = 24_000_000


def _preview_grid(parts, opts: PrintOptions) -> Grid:
    least = PEG_PREVIEW_FIGURE_VOXEL_MM if opts.figure else PEG_PREVIEW_VOXEL_MM
    coarse = replace(opts, voxel_mm=max(opts.voxel_mm, least),
                     max_voxels=min(opts.max_voxels, PEG_PREVIEW_MAX_VOXELS))
    return voxelize(parts, coarse, extra_mm=0.0, log=lambda *_: None)


def _shown_stand(parts, opts: PrintOptions) -> tuple[StandSpec, Grid]:
    """The stand as the viewer shows it, and the grid it was planned on. What comes off the
    hull for printing is left out: no post goes into a turret that is a piece of its own."""
    if split.wanted(opts) and opts.mode == "solid" and not opts.figure:
        split.take_engines(parts, opts)
        off = {i["id"] for i in split.items_of(parts).values() if split.choice(i, opts) != "keep"}
        parts = [(n, m) for n, m in parts if (m.metadata.get("item") or [None])[0] not in off] or parts
    g = _preview_grid(parts, opts)
    return plan_stand(g, opts, log=lambda *_: None, soles=_soles(g, parts)), g


def stand_spots(glb: Path, opts: PrintOptions) -> list[list[float]]:
    """Where the viewer shows the stand's posts on its model, in that model's coordinates."""
    parts = _cached_parts(Path(glb), opts.exclude_nodes, opts.mount_kinds)
    scale, move = _orient_and_scale(parts, opts.size_mm, opts.tilt_deg, opts.scale, opts.roll_deg, not opts.figure)
    if opts.scale > 0:
        lo, hi = _bounds(parts)
        opts = replace(opts, size_mm=float(np.max(hi - lo)))
    opts = _scale_on_plate(opts, scale)
    spec, _ = _shown_stand(apply_overrides(parts, opts, lambda *_: None), opts)
    tops = np.array([[x, y, z] for x, y, z, _ in all_posts(spec)])
    if not len(tops):
        return []
    return trimesh.transform_points(tops, np.linalg.inv(move)).tolist()


def _shown_spots(parts, opts: PrintOptions, move: np.ndarray) -> list[tuple[float, float]] | None:
    """Where the viewer shows the posts, in the print. Picked anew on the print's own model and
    finer grid they ended up elsewhere: 22 mm away under the MOLE."""
    if opts.figure and not opts.stand_at:
        return None         # its pins are out of sight in the feet
    if opts.stand_at:
        return [(x, y) for x, y, _ in trimesh.transform_points(np.array(opts.stand_at, float), move)]
    return [(x, y) for x, y, _, _ in all_posts(_shown_stand(parts, opts)[0])]


def peg_preview(glb: Path, opts: PrintOptions, log=print) -> dict:
    """Where the stand's peg will go, in the model's own coordinates (the viewer's), for
    the current print settings: picked on a coarser grid. The print takes the same spot (stand_spots).
    Returns {"top": [x, y, z] where the post meets the model, "peg_r", "post_r", "depth"
    (meters), "stand"}, or {"stand": "none"}."""
    if opts.stand == "none":
        return {"stand": "none"}
    parts = _cached_parts(Path(glb), opts.exclude_nodes, opts.mount_kinds)
    # a marker inside the model's box, carried through the same turn and scaling, gives
    # the print-to-model transform without re-deriving it
    lo, hi = _bounds(parts)
    c = (lo + hi) / 2
    probe = np.array([c, c + [0.01, 0, 0], c + [0, 0.01, 0], c + [0, 0, 0.01]])
    marker = trimesh.Trimesh(vertices=probe.copy(), faces=[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], process=False)
    parts.append(("__peg_probe__", marker))
    scale, _ = _orient_and_scale(parts, opts.size_mm, opts.tilt_deg, opts.scale, opts.roll_deg,
                                 not opts.figure)
    moved = np.asarray(parts.pop()[1].vertices, float)
    if opts.scale > 0:
        plo, phi = _bounds(parts)
        opts = replace(opts, size_mm=float(np.max(phi - plo)))
    opts = _scale_on_plate(opts, scale)
    parts = apply_overrides(parts, opts, log)
    spec, g = _shown_stand(parts, opts)
    if opts.figure:
        opts = replace(opts, stand_height_mm=_figure_height(opts))
    # model = A @ (print - t): solve the linear part from the probe's three edges
    A_print = (moved[1:] - moved[0]).T          # print-space edges
    A_model = (probe[1:] - probe[0]).T          # model-space edges
    to_model = A_model @ np.linalg.inv(A_print)
    def model(p):
        return probe[0] + to_model @ (np.asarray(p, float) - moved[0])

    def r4(v):
        return [round(float(x), 4) for x in v]
    top = model([spec.x, spec.y, spec.top_z])
    mm = float(np.linalg.norm(to_model @ np.array([1.0, 0, 0])))  # meters per print mm
    # the whole stand as the export builds it (base, post up to the model), in the same
    # model coordinates: the post runs straight down in print space, so on a tilted
    # model it leans in the model's own frame
    post_bottom_z = spec.top_z - opts.stand_height_mm
    base_bottom_z = post_bottom_z - spec.base_t
    if spec.shape == "rect" or opts.stand_shape == "rect":
        x0, x1, y0, y1 = _base_box(spec)
        base = {"shape": "rect", "corners": [r4(model([x, y, z])) for z in (base_bottom_z, post_bottom_z)
                                             for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]}
    else:
        x0, x1, y0, y1 = _base_box(spec)
        bx, by = (x0 + x1) / 2, (y0 + y1) / 2
        base = {"shape": "round", "bottom": r4(model([bx, by, base_bottom_z])),
                "top": r4(model([bx, by, post_bottom_z])), "r": round(spec.base_r * mm, 4)}
    # the stand's own axes in model coordinates, so the viewer can show it square on:
    # x toward the nose (the stand's right), y toward the stand's back, z up
    axes = {k: r4(to_model @ e / np.linalg.norm(to_model @ e)) for k, e in
            (("x", np.array([1.0, 0, 0])), ("y", np.array([0, 1.0, 0])), ("z", np.array([0, 0, 1.0])))}
    posts = all_posts(spec)
    result = {"stand": opts.stand, "top": r4(top), "axes": axes,
              "tops": [r4(model([px, py, ptz])) for px, py, ptz, _ in posts],
              "post_bottoms": [r4(model([px, py, post_bottom_z])) for px, py, _, _ in posts],
              "incline": opts.tilt_deg, "tilt": opts.roll_deg,
              "balance": None if spec.balance is None else round(spec.balance, 1),
              "tippy": spec.tippy, "in_way": round(spec.in_way, 1),
              "peg_r": round(spec.peg_r * mm, 4), "post_r": round(spec.post_r * mm, 4),
              "depth": round(spec.peg_depth * mm, 4),
              "down": r4(to_model @ np.array([0, 0, -1.0]) / mm),
              "post_bottom": r4(model([spec.x, spec.y, post_bottom_z])), "base": base}
    if opts.figure:
        result["note"] = _figure_note(spec, opts)
    # the stand as the export builds it (plate, lettering, logo), for the viewer
    try:
        result["stand_glb"] = str(_stand_preview_glb(Path(glb), spec, opts, base_bottom_z, model))
    except Exception as e:  # noqa: BLE001  the simple stand still shows
        log(f"stand preview skipped: {e}")
    return result


STAND_PREVIEW_VERSION = 8
STAND_GREY, PLATE_GREY = "#5D636B", "#C9CED6"


def _stand_preview_glb(glb: Path, spec: StandSpec, opts: PrintOptions, base_bottom_z: float, model) -> Path:
    """The stand mesh (as exported) in the model's coordinates,
    colored by part: the base, logo and text in their picked colors. Cached by settings."""
    import hashlib
    key = json.dumps([STAND_PREVIEW_VERSION, glb.name, glb.stat().st_mtime_ns, repr(spec), opts.stand,
                      opts.stand_height_mm, opts.stand_base_color, opts.stand_logo_color,
                      opts.stand_text_color, opts.stand_text2_color, opts.stand_post_color], default=str)
    out = glb.parent / "stand_previews" / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".glb")
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    height = opts.stand_height_mm
    m = make_stand_mesh(spec, height, peg=opts.stand == "peg")
    lab = m.metadata["stand_parts"]
    v = np.asarray(m.vertices, float).copy()
    v[:, 2] += base_bottom_z
    mv = np.array([model(p) for p in v])
    base = opts.stand_base_color or STAND_GREY
    colors = [base, opts.stand_logo_color or (base if opts.stand_base_color else PLATE_GREY),
              opts.stand_text_color or (base if opts.stand_base_color else PLATE_GREY),
              opts.stand_text2_color or (base if opts.stand_base_color else PLATE_GREY),
              opts.stand_post_color or base]
    scene = trimesh.Scene()
    for k in range(len(STAND_PARTS)):
        sel = np.nonzero(lab == k)[0]
        if not len(sel):
            continue
        part = trimesh.Trimesh(mv, np.asarray(m.faces)[sel], process=False)
        part.remove_unreferenced_vertices()
        h = colors[k].lstrip("#")
        clear = colors[k].upper() == CLEAR
        rgba = [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [110 if clear else 255]
        part.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=f"stand_{STAND_PARTS[k]}", baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=0.6,
            alphaMode="BLEND" if clear else "OPAQUE"))
        scene.add_geometry(part, node_name=f"stand_{STAND_PARTS[k]}")
    tmp = out.with_name(out.name + ".part")
    tmp.write_bytes(scene.export(file_type="glb"))
    tmp.replace(out)
    return out


def measure(glb: Path, exclude: list[str]) -> dict:
    """The model's real size in game meters (the parts a print would keep)."""
    real = real_size(load_parts(Path(glb), exclude))
    return {"real_m": [round(x, 3) for x in real], "longest_m": round(max(real), 3)}


def model_variant(opts: PrintOptions) -> str:
    """The export of a model to print: with its decal sheets when their details are wanted, and
    with the colors of its textures when it is painted."""
    return "details" if opts.panel_details and opts.mode == "solid" or opts.paint_colors > 0 else "print"


def file_tag(opts: PrintOptions) -> str:
    """The size part of an export's file name: 1-500 for a scale, 150mm for a size. Resin
    prints say so: the same model for both kinds of printer makes two different files."""
    kind = "_resin" if opts.material == "resin" else ""
    if opts.scale > 0:
        return "1-" + f"{round(opts.scale, 1):g}".replace(".", "_") + kind
    return f"{int(opts.size_mm)}mm" + kind


def body_tag(opts: PrintOptions) -> str:
    """The body part of an export's file name: solid, parts or pieces."""
    return "pieces" if opts.mode == "solid" and split.wanted(opts) and not opts.figure else opts.mode


def _scale_text(scale: float) -> str:
    """scale is mm per game meter."""
    ratio = 1000 / scale
    return f"1:{ratio:.0f}" if ratio >= 1 else f"{1 / ratio:.2f}:1"


def _scale_on_plate(opts: PrintOptions, scale: float) -> PrintOptions:
    """With the scale wanted on the plate, it goes on the second line, after any text already
    there. The viewer's stand and the export both get it here, so they read the same."""
    if not (opts.stand_scale and opts.stand != "none" and opts.stand_shape == "rect"):
        return opts
    return replace(opts, stand_text2="   ".join(t for t in (opts.stand_text2.strip(), _scale_text(scale)) if t))


# --- voxel routine ------------------------------------------------------------

def _surface_points(mesh: trimesh.Trimesh, pitch: float) -> np.ndarray:
    """Points on the surface dense enough that every voxel it crosses gets one."""
    pts = [p for p, _ in finemesh.surface_samples(mesh.triangles, pitch * 0.5)]
    return np.vstack(pts) if pts else np.zeros((0, 3))


class Grid:
    """Boolean occupancy grid; voxel (i, j, k) covers origin + [i, i+1) * pitch."""

    def __init__(self, lo, hi, pitch: float, pad: int):
        self.pitch = pitch
        self.origin = np.asarray(lo, float) - pad * pitch
        self.shape = tuple((np.ceil((np.asarray(hi) - lo) / pitch) + 1 + 2 * pad).astype(int))
        self.v = np.zeros(self.shape, dtype=bool)
        # exact shapes merged into the surface when meshing, as f(X, Y, z) -> signed
        # distance in mm (negative inside): added (stand) and cut (peg socket)
        self.add_sdf: list = []
        self.cut_sdf: list = []
        # small exact shapes added only within their box: (lo mm, hi mm, f)
        self.add_local: list = []
        self.skin = 0.0                 # how far outside the model to_mesh puts the surface
        self.base: Base | None = None   # what finish() needs to know about that surface
        # of a piece: the model's triangles that belong to it, and the part each is from
        self.own: tuple[np.ndarray, np.ndarray] | None = None
        self.spare: np.ndarray | None = None    # cells that are cut off again after finish()
        # where to_mesh thickened flat parts: how many, the surface (v, f) as it was, and how
        # far it moved at most (mm)
        self.thickened = 0
        self.old: tuple[np.ndarray, np.ndarray] | None = None
        self.grown = 0.0

    def index(self, pts) -> np.ndarray:
        idx = np.floor((np.asarray(pts) - self.origin) / self.pitch).astype(np.int64)
        return np.clip(idx, 0, np.array(self.shape) - 1)

    def centers(self, axis: int) -> np.ndarray:
        return self.origin[axis] + (np.arange(self.shape[axis]) + 0.5) * self.pitch

    def to_mesh(self, smooth: bool, parts=None, log=print, piece=None, least: thicken.Least | None = None) -> trimesh.Trimesh:
        """Mesh the occupancy. With the source parts, the surface follows the original
        geometry (signed distance near the boundary) instead of voxel faces. piece: the
        split.Shape it is, when only what belongs to that counts. least: how thick flat parts
        that stick out have to be, when they should be thickened."""
        from scipy import ndimage
        field, level, exact = None, 0.5, None
        if smooth and parts:
            field = self._signed_field(parts, log, piece)
            level = 0.0
        fitted = field is not None
        if field is None:
            field = np.pad(self._cells_left(), 2).astype(np.float32)
            if smooth:
                # A hard 0/1 grid meshes as voxel-sized terraces; blurring it first gives
                # a field whose 0.5 level crosses between voxel centers.
                parallel.blur(field, SMOOTH_SIGMA_VOXELS, 3.0)
        elif self.add_sdf or self.cut_sdf or self.add_local:
            exact = self._apply_exact(field)
        mesh = self._surface(field, level, smooth)
        if fitted:
            if least is not None and self._thicken(field, mesh, least, log):
                mesh = self._surface(field, level, smooth)
            self.base = self._measure(field, exact, mesh)
        return mesh

    def _cells_left(self) -> np.ndarray:
        """The cells without those in the stand's sockets."""
        if not self.cut_sdf:
            return self.v
        v = self.v.copy()
        X, Y = np.meshgrid(self.centers(0), self.centers(1), indexing="ij")
        for k, z in enumerate(self.centers(2)):
            for cut in self.cut_sdf:
                v[:, :, k] &= cut(X, Y, z) >= 0
        return v

    def _surface(self, field, level: float, smooth: bool) -> trimesh.Trimesh:
        """Where a field (padded by 2 voxels) is at that level, as a mesh."""
        from skimage.measure import marching_cubes
        verts, faces, _, _ = marching_cubes(field, level=level)
        verts = (verts - 2 + 0.5) * self.pitch + self.origin
        # marching_cubes already shares vertices; merging by distance would pinch thin sheets
        mesh = trimesh.Trimesh(verts, faces, process=False)
        mesh = _drop_small_pieces(mesh, MIN_PIECE_FACES)
        if smooth:
            trimesh.smoothing.filter_taubin(mesh, iterations=2)
        # Every shell already faces away from the solid. Turning them one by one would
        # turn the inner wall of a hollow print outward too, and slicers would fill it.
        if mesh.volume < 0:
            mesh.invert()
        return mesh

    def _spot(self, v: np.ndarray) -> np.ndarray:
        """Where points are in a field padded by 2 voxels."""
        return (v - self.origin) / self.pitch - 0.5 + 2

    def _fixed(self, mesh: trimesh.Trimesh, spot: np.ndarray) -> np.ndarray:
        """Vertices that can't move: the cavity's walls, and around a flat cut, which would
        come out dented."""
        fixed = _inner_shells(mesh)
        if self.spare is not None and len(self.spare):
            from scipy.spatial import cKDTree
            fixed |= np.isfinite(cKDTree(self.spare).query(spot - 2, distance_upper_bound=1.8, workers=-1)[0])
        return fixed

    def _thicken(self, field, mesh: trimesh.Trimesh, least: thicken.Least, log=print) -> bool:
        """Move the surface out where a flat part of it sticks out and is too thin. Returns
        whether there was any."""
        from scipy import ndimage
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        spot, solid = self._spot(v), field
        if _inner_shells(mesh).any():       # the walls around a cavity are no thin parts
            solid = np.where((field >= 0) & parallel.fill_holes(field < 0), np.float32(-self.pitch), field)
        fine = np.zeros(len(v), bool)
        for cut in self.cut_sdf:            # and neither are those around the stand's socket
            fine |= cut(*v.T) < least.mm
        grow, count = thicken.growth(v, f, spot, solid, self.pitch, least, self._fixed(mesh, spot), fine)
        if not count:
            return False
        cells = thicken.move_out(field, self.origin + (0.5 - 2) * self.pitch, self.pitch, v, f, grow)
        at = self.origin + (np.stack(cells, axis=1) - 2 + 0.5) * self.pitch
        for cut in self.cut_sdf:
            field[cells] = np.maximum(field[cells], -cut(*at.T))
        self.thickened, self.old, self.grown = count, (v, f), float(grow.max())
        log(f"  thickened {count} fins and other flat parts to {least.mm:g} mm")
        return True

    def _measure(self, field, exact, mesh: trimesh.Trimesh) -> "Base":
        """How thick the material is under each vertex, and which vertices have to stay."""
        v = np.asarray(mesh.vertices)
        n = finemesh.vertex_normals(v, mesh.faces, 1)
        spot = self._spot(v)
        thick = thicken.run(field, spot, -n, THICK_MM / self.pitch, max(0.5, THICK_STEP_MM / self.pitch)) * self.pitch
        held = self._fixed(mesh, spot)
        if exact is not None:       # the socket, and rods grown into place of thin cables
            lo = np.floor(spot).astype(np.int64)
            for d in np.ndindex(2, 2, 2):
                i = np.clip(lo + d, 0, np.array(field.shape) - 1)
                held |= exact[i[:, 0], i[:, 1], i[:, 2]]
        # a thin part's rim is as deep as the part is wide: go by the thin faces beside it
        for _ in range(2):
            f = np.asarray(mesh.faces)
            low = thick[f].min(axis=1)
            np.minimum.at(thick, f.ravel(), np.repeat(low, 3))
        return Base(v.copy(), thick, held)

    def _apply_exact(self, field) -> np.ndarray:
        """Merge the exact shapes into a distance field (padded by 2 voxels), slice by
        slice: the stand's flat faces and bevel come out flat rather than terraced, and
        the socket is cut after the skin, which would otherwise seal its mouth again.
        Returns where they decide the field."""
        exact = np.zeros(field.shape, bool)
        p = self.pitch
        xs = self.origin[0] + (np.arange(field.shape[0]) - 2 + 0.5) * p
        ys = self.origin[1] + (np.arange(field.shape[1]) - 2 + 0.5) * p
        X, Y = np.meshgrid(xs, ys, indexing="ij")

        def layer(k):
            z = float(self.origin[2] + (k - 2 + 0.5) * p)
            sl = field[:, :, k]
            model = sl.copy()
            for f in self.add_sdf:
                np.minimum(sl, f(X, Y, z), out=sl)
            for lo, hi, f in self.add_local:
                if not lo[2] <= z <= hi[2]:
                    continue
                i0, i1 = np.searchsorted(xs, [lo[0], hi[0]])
                j0, j1 = np.searchsorted(ys, [lo[1], hi[1]])
                if i1 > i0 and j1 > j0:
                    part = sl[i0:i1, j0:j1]
                    np.minimum(part, f(X[i0:i1, j0:j1], Y[i0:i1, j0:j1], z), out=part)
            for f in self.cut_sdf:
                np.maximum(sl, -f(X, Y, z), out=sl)
            exact[:, :, k] = sl != model

        def layers(s):
            for k in range(s.start, s.stop):
                layer(k)
        parallel.by_rows(layers, field.shape[2], 16)
        return exact

    def _signed_field(self, parts, log=print, piece=None):
        """Field (mm, negative inside) padded by 2 voxels whose zero level is the union of
        the filled core and a thin skin around the original surface.

        Game meshes have flipped and double-sided panels, so normals can't be trusted to
        say which side is outside. Instead: skin = everything within SKIN_MM of the source
        triangles (unsigned distance, no normals needed); core = the voxel solid pulled one
        voxel inward so it stays under the skin. Their union's outer surface is the source
        geometry offset by SKIN_MM, and the core only shows where it really sticks out
        (sealed gaps, thickened features). Returns None if no surface is near the boundary."""
        from scipy import ndimage
        p, band_w = self.pitch, 2
        cap = np.float32((band_w + 1) * p)
        # thinner than ~0.9 voxel and the sampled sheet breaks up between voxel centers
        skin = np.float32(max(SKIN_MM, 0.9 * p))
        self.skin = float(skin)
        edge = self.v & ~parallel.erode(self.v)     # inner boundary layer
        near = parallel.dilate(edge)
        band = parallel.dilate(near, band_w - 1)
        del edge
        if piece is None:
            tri = np.concatenate([np.asarray(m.triangles) for _, m in parts])
        else:
            own = [piece.triangles(m, p) for _, m in parts]
            tri = np.concatenate(own)
            self.own = tri, np.repeat(np.arange(len(parts)), [len(t) for t in own])
        samples, faces = [], []

        def close(pts, face):
            idx = self.index(pts)
            keep = near[idx[:, 0], idx[:, 1], idx[:, 2]]
            if piece is not None:       # a piece's grid only reaches around itself
                keep &= ((pts > self.origin) & (pts < self.origin + np.array(self.shape) * p)).all(axis=1)
            return pts[keep], face[keep]
        for pts, face in finemesh.surface_samples(tri, p, use=close):
            if len(pts):
                samples.append(pts)
                faces.append(face)
        del near, close
        if not samples or sum(len(s) for s in samples) < 30:
            return None
        pts, faces = np.concatenate(samples), np.concatenate(faces)
        del samples
        log(f"  fitting the surface to the original geometry ({len(pts):,} samples)")
        near_src = finemesh.SurfaceDistance(tri, pts, faces, p)
        bi = np.nonzero(band)
        del band
        centers = self.origin + (np.stack(bi, axis=1) + 0.5) * p
        d, _ = near_src.query(centers, float(cap))
        del near_src, pts, centers
        # core: blurred occupancy as an approximate distance, shifted one voxel inward
        field = self.v.astype(np.float32)
        parallel.blur(field, SMOOTH_SIGMA_VOXELS, 3.0)
        # occupancy 1 -> -p (well inside), surface at occupancy 0.75: about half a voxel in
        field = (0.5 - field) * np.float32(4 * p) + np.float32(p)
        field[bi] = np.minimum(field[bi], d - skin)
        return np.pad(field, 2, constant_values=cap)


@dataclass
class Base:
    """The surface to_mesh made, for the finer work on it: its vertices, how thick (mm, up
    to THICK_MM) the material is under each, and which ones have to stay where they are."""
    v: np.ndarray
    thick: np.ndarray
    held: np.ndarray

    def at(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(thickness, held) at any points of the surface."""
        from scipy.spatial import cKDTree
        if not hasattr(self, "_tree"):
            self._tree = cKDTree(self.v, balanced_tree=False, compact_nodes=False)
        i = self._tree.query(x, workers=-1)[1]
        return self.thick[i], self.held[i]


def _inner_shells(mesh: trimesh.Trimesh) -> np.ndarray:
    """Vertices on shells that face inward: the walls of a hollow print's cavity."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f, n = np.asarray(mesh.faces), len(mesh.vertices)
    a, b = f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel()
    count, shell = connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n)), directed=False)
    if count == 1:
        return np.zeros(n, bool)
    t = np.asarray(mesh.triangles)
    part = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    return (np.bincount(shell[f[:, 0]], part, count) < 0)[shell]


def _drop_small_pieces(mesh: trimesh.Trimesh, min_faces: int) -> trimesh.Trimesh:
    """Remove disconnected crumbs (stray bits of skin or geometry) from a meshed solid."""
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    counts = np.bincount(labels)
    keep = counts[labels] >= min_faces
    if keep.all():
        return mesh
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    return mesh


def _ball(r: int) -> np.ndarray:
    r = max(int(r), 1)
    z, y, x = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
    return (x * x + y * y + z * z) <= r * r + 0.5


def _on_a_rack(m: trimesh.Trimesh) -> bool:
    """Whether this part is a missile rack or hangs on one."""
    return (m.metadata.get("item") or (None,) * 3)[2] == "rack"


def _slim(m: trimesh.Trimesh, mm: float) -> bool:
    """Whether a part is less than that wide across its length, whichever way it points."""
    v = np.asarray(m.vertices)
    v = v - v.mean(axis=0)
    return bool(np.sort(np.ptp(v @ np.linalg.eigh(v.T @ v)[1], axis=0))[1] < mm)


def voxelize(parts, opts: PrintOptions, extra_mm: float, log=print, middle=None) -> Grid:
    """The cells a model fills. middle: a spot on the plane where its left and right side
    meet and the way across; the cells lie alike on both sides then, and so does all that
    is made from them."""
    lo, hi = _bounds(parts)
    pitch = opts.voxel_mm
    need = np.prod(np.ceil((hi - lo + 2 * extra_mm) / pitch) + 1)
    if need > opts.max_voxels:
        pitch *= (need / opts.max_voxels) ** (1 / 3)
        log(f"  model is large: using {pitch:.3f} mm voxels to stay within memory")
    pad = 2 + int(math.ceil(extra_mm / pitch))
    seal = max(1, int(round(SEAL_MM / pitch)))
    pad = max(pad, seal + 2)
    g = Grid(lo, hi, pitch, pad)
    if middle is not None:
        spot, across = middle
        ax = int(np.argmax(np.abs(across)))
        if abs(across[ax]) > 0.9999:    # less than half a cell to the next border or center
            g.origin[ax] -= -2 * (spot[ax] - g.origin[ax]) / pitch % 1 * pitch / 2

    def cells(some):
        v = np.zeros(g.shape, bool)

        def mark(pts, _):
            idx = g.index(pts)
            v[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        if some:
            for _ in finemesh.surface_samples(np.concatenate([np.asarray(m.triangles) for m in some]), pitch * 0.5, use=mark):
                pass
        return v
    racks = [m for _, m in parts if _on_a_rack(m)]
    surface = cells([m for _, m in parts if not _on_a_rack(m)])
    # Game hulls are open shells full of seams, intakes and gaps, so "fill what is
    # enclosed" alone leaves a one-voxel skin. Close gaps up to ~2 * SEAL_MM first,
    # then treat a voxel as inside if it is enclosed, or has hull on all six sides.
    closed = parallel.erode(parallel.dilate(surface, seal), seal)
    closed |= surface
    if racks:
        surface |= cells(racks)
        little = min(seal, max(1, int(round(RACK_SEAL_MM / pitch))))
        closed |= surface | parallel.erode(parallel.dilate(surface, little), little)
    g.v = parallel.fill_holes(closed) | _enclosed_six_ways(closed)
    g.v = parallel.fill_holes(g.v)
    _drop_specks(g.v, 27)
    return g


def _grid_pitch(parts, opts: PrintOptions) -> float:
    """Voxel size (mm) for the grid. Filament prints take their detail from it; resin prints
    get theirs afterwards, when the surface settles onto the model."""
    if opts.material != "resin":
        return opts.voxel_mm
    lo, hi = _bounds(parts)
    return max(opts.voxel_mm, float(np.clip((np.prod(hi - lo) / RESIN_VOXELS) ** (1 / 3), *RESIN_PITCH_MM)))


def _enclosed_six_ways(v: np.ndarray) -> np.ndarray:
    """Voxels with occupied voxels somewhere along all six axis directions."""
    inside = np.ones(v.shape, bool)
    for ax in range(3):
        def work(s):
            part = (slice(None), s) if ax == 0 else s
            some = v[part]
            inside[part] &= np.logical_or.accumulate(some, axis=ax)
            inside[part] &= np.flip(np.logical_or.accumulate(np.flip(some, ax), axis=ax), ax)
        parallel.by_rows(work, v.shape[1 if ax == 0 else 0], 16)
    return inside


def _drop_specks(v: np.ndarray, min_voxels: int) -> None:
    from scipy import ndimage
    labels, n = ndimage.label(v)
    if n > 1:
        v &= parallel.having(labels, np.append(False, parallel.sizes(labels, n) >= min_voxels))


# loose pieces under this share of the main body, still apart after joining, are debris
LOOSE_SHARE = 0.005


def drop_loose_bits(g: Grid, log=print) -> int:
    """Remove small pieces left floating free of the model after connect_pieces: specks
    of an emblem or a gear part the game hangs in mid-air. In a print they come off as
    loose bits or fall over on the bed. Returns pieces removed."""
    from scipy import ndimage
    labels, n = ndimage.label(g.v)
    if n <= 1:
        return 0
    sizes = parallel.sizes(labels, n)
    keep = np.append(False, sizes >= LOOSE_SHARE * sizes.max())
    dropped = n - np.count_nonzero(keep)
    if dropped:
        g.v &= parallel.having(labels, keep)
        log(f"  removed {dropped} loose bit(s) too small to print on their own")
    return dropped


def drop_small_shells(mesh: trimesh.Trimesh, log=print) -> trimesh.Trimesh:
    """Remove tiny shells the surface fit leaves behind where a thin bit pinched off
    (a few cubic mm next to a gun or fin). Returns the mesh without them."""
    shells = mesh.split(only_watertight=False)
    if len(shells) <= 1:
        return mesh
    vols = np.array([abs(s.volume) for s in shells])
    keep = [s for s, v in zip(shells, vols) if v >= LOOSE_SHARE * vols.max()]
    if len(keep) == len(shells):
        return mesh
    log(f"  removed {len(shells) - len(keep)} tiny loose shell(s)")
    return trimesh.util.concatenate(keep)


def connect_pieces(g: Grid, min_mm: float, max_gap_mm: float, log=print) -> int:
    """Join loose pieces to the main body with a short strut at their closest point.

    Guns sit on their turret or remote turret through a gimbal with a small gap or a
    pivot the game doesn't model, so after fusing a barrel can come out as its own shell:
    it prints as a separate part, or falls off the bed. Each piece within max_gap_mm of
    the main body gets a strut at least min_mm thick (or two voxels) across the gap.
    Returns pieces joined."""
    from scipy import ndimage
    labels, n = ndimage.label(g.v)
    if n <= 1:
        return 0
    sizes = parallel.sizes(labels, n)
    main = int(np.argmax(sizes)) + 1
    reach = int(math.ceil(max_gap_mm / g.pitch)) + 1
    r = max(2, int(math.ceil(max(min_mm, 0.6) / 2 / g.pitch)))
    ball = _ball(r)
    joined, far = 0, 0
    for lab, box in enumerate(ndimage.find_objects(labels), start=1):
        if lab == main or box is None:
            continue
        sl = tuple(slice(max(0, s.start - reach), min(dim, s.stop + reach)) for s, dim in zip(box, g.shape))
        sub = labels[sl]
        if not (sub == main).any():
            far += 1
            continue
        dist, idx = ndimage.distance_transform_edt(sub != main, return_indices=True)
        piece = sub == lab
        d = np.where(piece, dist, np.inf)
        a = np.unravel_index(int(np.argmin(d)), d.shape)
        if d[a] * g.pitch > max_gap_mm:
            far += 1
            continue
        b = tuple(int(idx[k][a]) for k in range(3))
        a0 = np.array(a) + [s.start for s in sl]
        b0 = np.array(b) + [s.start for s in sl]
        # a strut from inside the piece to inside the body, so both ends overlap
        length = float(np.linalg.norm(b0 - a0))
        over = r / max(length, 1.0)  # reach one strut radius past each end
        for t in np.linspace(-over, 1 + over, 2 * int(np.ceil(length + 2 * r)) + 3):
            c = np.round(a0 + (b0 - a0) * t).astype(int)
            lo = np.maximum(c - r, 0)
            hi = np.minimum(c + r + 1, g.shape)
            bl = ball[tuple(slice(l - (cc - r), h - (cc - r)) for l, h, cc in zip(lo, hi, c))]
            g.v[tuple(slice(l, h) for l, h in zip(lo, hi))] |= bl
        joined += 1
    if joined:
        log(f"  joined {joined} loose piece(s) (guns on turrets and the like) to the model")
    if far:
        log(f"  {far} piece(s) more than {max_gap_mm:g} mm from the model were left loose")
    return joined


def thicken_thin_features(g: Grid, min_mm: float, log=print) -> dict:
    """Grow slender features (antennas, barrels, cables) to at least min_mm thick. Fins and
    other flat parts are left to thicken.py.

    Opening with a ball of diameter min_mm removes everything thinner than that.
    Of what's removed, sharp edges and corners of the hull touch the bulk along
    their whole length; features that stick out touch it only at their root. Those
    are kept, reduced to their medial axis (skeleton) and re-grown to min_mm.
    """
    from scipy import ndimage

    r = min_mm / 2 / g.pitch
    if r < 1.0:     # to_mesh gives everything about that much body at this grid size
        return {"thickened": 0}
    ri = int(math.ceil(r))
    opened = parallel.open_ball(g.v, ri)
    thin = g.v & ~opened
    if not thin.any():
        return {"thickened": 0}
    touching = thin & parallel.dilate_box(opened)
    labels, n = ndimage.label(thin, structure=np.ones((3, 3, 3), bool))
    size = parallel.sizes(labels, n)
    contact = parallel.sizes(labels, n, touching)
    boxes = ndimage.find_objects(labels)
    chosen = []
    for i, box in enumerate(boxes):
        if box is None:
            continue
        length = max(s.stop - s.start for s in box)
        # stick-outs: long enough to be a feature, and mostly not glued along the hull
        if not (length >= 2 * ri and size[i] >= 4 and contact[i] / size[i] < 0.35):
            continue
        # An antenna is one straight run, a cage of rods (the Stingray's tail cables strung
        # between its rings) has many: thicken each of them and leave any sheets.
        runs = _rod_runs(labels[_pad_box(box, ri, g.shape)] == i + 1, ri)
        if runs[0].any() or runs[1]:
            chosen.append((i + 1, runs))
    many = 0
    for lab, runs in chosen:
        sl = _pad_box(boxes[lab - 1], ri, g.shape)
        comp = labels[sl] == lab
        grown = np.zeros(comp.shape, bool)
        rods = len(g.add_local)
        axis = runs[0].copy()
        if axis.any():
            # curved runs lying along the model are held up by it already, and growing
            # them only raised lumps on its surface
            rest = _distance_to_rest(g.v[sl], comp)
            pieces, n = ndimage.label(axis, structure=np.ones((3, 3, 3), bool))
            hug = ndimage.mean(rest <= ri, pieces, np.arange(1, n + 1)) > 0.5
            axis &= ~np.isin(pieces, np.flatnonzero(hug) + 1)
        if axis.any():
            grown |= ndimage.distance_transform_edt(~axis) <= r
        offset = np.array([q.start for q in sl], float)
        for a, b in runs[1]:
            _grow_rod(g, sl, comp, a, b, r, ri, offset)
        if grown.any():
            g.v[sl] |= _keep_clear(grown, axis, _distance_to_rest(g.v[sl], comp), r)
        many += bool(grown.any() or len(g.add_local) > rods)
    if many:
        log(f"  thickened {many} thin features to {min_mm:g} mm")
    return {"thickened": many}


def _pad_box(box, ri, shape):
    return tuple(slice(max(b.start - ri - 1, 0), min(b.stop + ri + 1, dim)) for b, dim in zip(box, shape))


def _distance_to_rest(v: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """Distance (voxels) from each voxel to the solid that isn't this feature."""
    from scipy import ndimage
    rest = v & ~comp
    if not rest.any():
        return np.full(comp.shape, np.inf)
    return ndimage.distance_transform_edt(~rest)


def _keep_clear(grown: np.ndarray, axis: np.ndarray, rest: np.ndarray, r: float) -> np.ndarray:
    """Trim a thickened feature so it never closes in on the rest of the model more than
    its own centerline already does. A cable running beside a tail pole then grows away
    from the pole and the gap between them stays open right up to where they really
    meet, and cables strung near a ring don't fill the space around it. Where the
    feature is rooted (its centerline touches the model) it grows freely."""
    from scipy import ndimage
    if not axis.any():
        return grown
    _, near = ndimage.distance_transform_edt(~axis, return_indices=True)
    allowed = np.minimum(rest[tuple(near)], r)
    return grown & (rest >= allowed - 1e-6)


class _Rod:
    """Signed distance (mm) to a round rod from pa to pb, for Grid.add_local."""

    def __init__(self, pa, pb, rad):
        self.pa, self.ab, self.rad = pa, pb - pa, rad
        self.ll = max(float(self.ab @ self.ab), 1e-12)

    def __call__(self, X, Y, z):
        (ax, ay, az), (bx, by, bz) = self.pa, self.ab
        dx, dy, dz = X - ax, Y - ay, z - az
        t = np.clip((dx * bx + dy * by + dz * bz) / self.ll, 0.0, 1.0)
        return (np.sqrt((dx - t * bx) ** 2 + (dy - t * by) ** 2 + (dz - t * bz) ** 2) - self.rad).astype(np.float32)


def _capsule_shape(g: Grid, a: np.ndarray, b: np.ndarray, r: float):
    """An exact rod for Grid.add_local, from grid-index coordinates a, b and radius r
    (voxels): (lo mm, hi mm, signed distance in mm)."""
    pa = g.origin + (a + 0.5) * g.pitch
    pb = g.origin + (b + 0.5) * g.pitch
    rad = r * g.pitch
    lo = np.minimum(pa, pb) - rad - 2 * g.pitch
    hi = np.maximum(pa, pb) + rad + 2 * g.pitch
    return lo, hi, _Rod(pa, pb, rad)


def _fill_capsule(v: np.ndarray, a: np.ndarray, b: np.ndarray, r: float) -> None:
    """Set every voxel within r of the segment a-b (voxel coordinates): a smooth, round
    rod rather than one grown around a stair-stepped voxel line."""
    lo = np.maximum(np.floor(np.minimum(a, b) - r - 1).astype(int), 0)
    hi = np.minimum(np.ceil(np.maximum(a, b) + r + 2).astype(int), v.shape)
    if np.any(hi <= lo):
        return
    grid = np.stack(np.meshgrid(*[np.arange(l, h) for l, h in zip(lo, hi)], indexing="ij"), axis=-1).astype(np.float64)
    ab = b - a
    t = np.clip(((grid - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    near = np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1) <= r
    v[tuple(slice(l, h) for l, h in zip(lo, hi))] |= near


def _grow_rod(g: Grid, sl, comp: np.ndarray, a: np.ndarray, b: np.ndarray, r: float, ri: int, offset) -> None:
    """Thicken one straight run of a cage (a to b, voxel coordinates within sl) to radius
    r, keeping clear of everything that isn't this run, the rest of its own cage
    included (the tail spike the cables meet, the other cables)."""
    from scipy import ndimage
    lo = np.maximum(np.floor(np.minimum(a, b) - 2 * r - 3).astype(int), 0)
    hi = np.minimum(np.ceil(np.maximum(a, b) + 2 * r + 4).astype(int), comp.shape)
    if np.any(hi <= lo):
        return
    bx = tuple(slice(l, h) for l, h in zip(lo, hi))
    v = g.v[sl][bx]
    a, b = a - lo, b - lo
    own = comp[bx] & (_segment_distance(v.shape, a, b) <= r)
    others = v & ~own
    rest = ndimage.distance_transform_edt(~others) if others.any() else np.full(v.shape, np.inf)
    n = int(np.ceil(np.linalg.norm(b - a) * 2)) + 2
    pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
    p = np.clip(np.rint(pts).astype(int), 0, np.array(v.shape) - 1)
    near = rest[tuple(p.T)]
    # a run lying along the model (where a cable merges into a pole) is held up by it
    # already; growing it only raised a lump on the surface
    if np.mean(near <= ri) > 0.5:
        return
    # How much room there is beside the rod, not counting what lies straight ahead of
    # it (the ring it's rooted in at its end)
    if others.any():
        dist, idx = ndimage.distance_transform_edt(~others, return_indices=True)
        q = np.stack([ix[tuple(p.T)] for ix in idx], axis=1).astype(np.float64)
        w = q - p
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        qi = tuple(q.astype(int).T)
        # rooted: solid straight ahead that isn't more of the thin cage (a ring, a hull)
        ahead = (np.abs(w @ u) > 0.7 * np.maximum(np.linalg.norm(w, axis=1), 1e-9)) & ~comp[bx][qi]
        room = np.where(ahead, np.inf, dist[tuple(p.T)])
    else:
        room = np.full(len(p), np.inf)
    # Each stretch gets as thick as it can while leaving half its room open, up to r:
    # free-standing it's a full rod, and beside a pole it thins out so the gap between
    # them stays open right up to where they really meet. The rod is exact (a voxel rod
    # at a slight angle to the grid meshes with a bead every few millimeters); the
    # voxels only hold its core.
    rad = np.clip(room / 2, 0.75, r)
    # vary smoothly along the rod: no beads where the voxel room flickers
    w = max(3, int(round(2 * r)) | 1)
    rad = ndimage.uniform_filter1d(ndimage.minimum_filter1d(rad, w, mode="nearest"), w, mode="nearest")
    rad = np.round(np.minimum(rad[:-1], rad[1:]) / 0.1) * 0.1
    k = 0
    while k < len(rad):
        e = k
        while e + 1 < len(rad) and rad[e + 1] == rad[k]:
            e += 1
        p0, p1 = pts[k], pts[e + 1]
        if rad[k] > 1.0:
            _fill_capsule(v, p0, p1, rad[k] - 0.5)
        g.add_local.append(_capsule_shape(g, p0 + lo + offset, p1 + lo + offset, float(rad[k])))
        k = e + 1


def _segment_distance(shape, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1).astype(np.float64)
    ab = b - a
    t = np.clip(((grid - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1)


def _rod_runs(comp: np.ndarray, ri: int):
    """The rod-shaped runs in a thin feature that isn't one rod as a whole (a cage of
    cables between rings): (axis voxels of curved runs, [(start, end) of straight runs
    in voxel coordinates]). The medial axis is split where three or more branches meet.
    Each straight branch is then followed along its line through junctions and small
    spurs, so one cable becomes one run."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    axis = skeletonize(comp).astype(bool)
    keep, segments = np.zeros_like(axis), []
    long = np.ptp(np.argwhere(comp), axis=0).max() + 1
    if axis.sum() < 2 * ri or np.ptp(np.argwhere(axis), axis=0).max() < long / 2:
        # the thinning leaves only a crumb of a rod two voxels wide, but that is its own axis
        return comp if comp.sum() <= 9 * long and _rod_like(comp, ri) else keep, segments
    around = ndimage.convolve(axis.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant")
    junction = axis & (around >= 4)          # itself plus three or more neighbors
    branches = axis & ~ndimage.binary_dilation(junction, structure=np.ones((3, 3, 3), bool))
    lab, n = ndimage.label(branches, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return keep, segments
    _, near = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    owner = np.where(comp, lab[tuple(near)], 0)
    sk = np.argwhere(axis).astype(np.float64)
    sk_lab = lab[axis]
    used = np.zeros(len(sk), bool)
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    boxes = ndimage.find_objects(owner)
    for b in np.argsort(counts[1:])[::-1] + 1:
        if counts[b] < 2 * ri:
            break
        mine = sk_lab == b
        if used[mine].mean() > 0.5:
            continue
        run = sk[mine]
        bx = _pad_box(boxes[b - 1], 0, comp.shape)
        own = owner[bx] == b
        if not _rod_like(own, ri):
            continue
        mid = run.mean(axis=0)
        d = np.linalg.eigh(np.cov(run.T))[1][:, -1]
        off = run - mid
        wander = np.sqrt(np.mean(np.sum((off - np.outer(off @ d, d)) ** 2, axis=1)))
        # a straight run becomes an exact rod that keeps clear of what is beside it; a
        # curved one just grows, so that has to be thin on all sides
        full = math.pi * ri * ri
        if _part_of_a_sheet(own, comp[bx], run - [s.start for s in bx], full if wander <= 1.0 else full / 2, ri):
            continue
        if wander > 1.0:
            keep |= lab == b
            used[mine] = True
            continue
        # A straight run gets a straight axis (the voxel skeleton zigzags along a
        # diagonal, and growing that left the cables lumpy), followed along its line
        # as long as the skeleton continues without a gap.
        inl = mine
        for _ in range(2):
            off = sk - mid
            t = off @ d
            lat = np.linalg.norm(off - np.outer(t, d), axis=1)
            cand = (lat <= 1.5) & (~used | inl)
            lo, hi = t[inl].min(), t[inl].max()
            ts = np.sort(t[cand])
            below = ts[ts < lo][::-1]
            for x in below:
                if lo - x > ri:
                    break
                lo = x
            for x in ts[ts > hi]:
                if x - hi > ri:
                    break
                hi = x
            inl = cand & (t >= lo) & (t <= hi)
            if inl.sum() >= 3:
                mid = sk[inl].mean(axis=0)
                d = np.linalg.eigh(np.cov(sk[inl].T))[1][:, -1]
        used |= inl
        t = (sk[inl] - mid) @ d
        segments.append((mid + (t.min() - 1) * d, mid + (t.max() + 1) * d))
    return keep, segments


def _rod_like(comp: np.ndarray, ri: int) -> bool:
    """True for rod-shaped features (antennas, barrels, pitot tubes). Sheets (thin wings,
    fins, panels) are left alone: growing them about their voxel skeleton raised
    zig-zag ridges across their surface."""
    pts = np.argwhere(comp).astype(np.float64)
    if len(pts) < 4:
        return True
    spread = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts.T))[::-1], 0))
    return spread[1] <= max(1.5 * ri, 0.2 * spread[0])


def _part_of_a_sheet(own: np.ndarray, comp: np.ndarray, run: np.ndarray, most: float, ri: int) -> bool:
    """True when a run of the medial axis (its voxels, and the part of the feature nearest to
    them) is no rod but a strip of a winglet, a panel or the lip of an intake: its section
    has more than `most` voxels, or the feature goes on beside it. Those are thickened
    evenly (thicken.py); a rod grown inside one is a lump on its face."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    if own.sum() > most * len(run):
        return True
    touch = np.argwhere(own & ndimage.binary_dilation(comp & ~own, structure=np.ones((3, 3, 3), bool)))
    t = (run - run.mean(axis=0)) @ np.linalg.eigh(np.cov(run.T))[1][:, -1]
    between = np.minimum(t - t.min(), t.max() - t) > ri         # its ends always touch something
    if not len(touch) or not between.any():
        return False
    beside = np.bincount(cKDTree(run).query(touch)[1], minlength=len(run)) > 2
    return bool(beside[between].mean() > 1 / 3)


def hollow(g: Grid, wall_mm: float, keep_solid: np.ndarray | None = None) -> None:
    n = max(1, int(round(wall_mm / g.pitch)))
    inner = parallel.erode(g.v, n)
    if keep_solid is not None:
        inner &= ~keep_solid
    g.v &= ~inner


# --- stand ----------------------------------------------------------------------

# Play between the stand's pin and its socket, each side: this much plus a share of the nozzle.
# An upright hole prints up to 0.2 mm tighter than drawn, a lying one loses half a layer at its
# roof, and a layer is about half a nozzle high.
SOCKET_GAP = 0.21
SOCKET_GAP_NOZZLES = 0.15
LYING_GAP = 0.08        # on top of that for a hole known to print upright (a ship lying flat)
SOCKET_TIP_R = 0.2      # the flat tip of the cone that roofs a socket (from 0.3 on, some layer
                        # heights get support under it)
UPRIGHT_DEG = 40.0      # a hole leaning further than this from upright needs no cone at its end
SOCKET_RIDGE_CUT = 0.15  # how much of the ridge's tip is cut off flat
SPOT_PLAY_MM = 1.0      # how far the print's post may be from where the viewer shows it, for a better hold
LEAST_PEG_MM = 2.0      # the shortest pin


def socket_gap(nozzle_mm: float) -> float:
    return SOCKET_GAP + SOCKET_GAP_NOZZLES * float(nozzle_mm or 0.4)


@dataclass
class StandSpec:
    x: float              # post position (model coords, mm)
    y: float
    top_z: float          # where the post meets the model's underside
    post_r: float
    peg_r: float          # the pin; its socket is `clearance` wider all around
    peg_depth: float
    base_r: float
    base_t: float = 4.0
    clearance: float = SOCKET_GAP + SOCKET_GAP_NOZZLES * 0.4
    # the cone over the socket's end, 45 degrees steep in the print: its point, from the
    # middle of the socket's mouth (None: a flat end), and the way it points
    roof: tuple | None = None
    up: tuple = (0.0, 0.0, 1.0)
    ridge: tuple = (1.0, 0.0)   # the way the socket's ridges point, seen from below

    @property
    def reach(self) -> float:
        """How far the socket goes into the model."""
        if self.roof is None:
            return self.peg_depth
        return self.roof[2] + SOCKET_TIP_R * (math.hypot(self.up[0], self.up[1]) - self.up[2])
    shape: str = "round"   # round | rect
    base_w: float = 0.0     # rect: width (x) and depth (y) of the base
    base_d: float = 0.0
    text: str = ""
    text2: str = ""         # rect: second, smaller line
    logo: str = ""          # rect: path of a logo mask (white = raised)
    text_band: float = 0.0  # rect: depth of the front strip that carries the text
    raised: float = 1.2      # rect: how far lettering and logo stand out of the plate, mm
    min_stroke: float = 0.6  # rect: narrowest letter or logo stroke (and gap) the nozzle prints, mm
    mouth_z: float | None = None  # lowest point of the underside around the socket (sloped
                                  # undersides: top_z is the highest, so the socket is full depth)
    posts: list = field(default_factory=list)   # more posts: (x, y, top_z, mouth_z) each
    balance: float | None = None  # mm the model's balance point sits inside the base edge
                                  # (negative: outside, it would tip over)
    tippy: bool = False           # inside, but so close to the edge that a nudge tips it over
    in_way: float = 0.0           # mm of hull hanging lower beside the pin, when that is a lot
    seats: list = field(default_factory=list)   # where each post ends under the hull: (x, y, z at its
                                  # axis, rise per mm along x, along y). Without one it ends flat at its top_z
    middle: tuple | None = None   # what the base is centered on (None: the posts)
    feet: bool = False            # a figure's: it stands on the base itself, without a post
    pins: int = 0                 # and has this many pins up into its feet (the posts, then)
    sole_gap: float = 0.0         # gaps under its feet up to this high are filled (fill_soles)


def all_posts(s: StandSpec) -> list[tuple[float, float, float, float | None]]:
    """Every post: (x, y, top_z, mouth_z), the first one is the spec's own. A figure has pins
    in their place, or nothing."""
    if s.feet and not s.pins:
        return []
    return [(s.x, s.y, s.top_z, s.mouth_z)] + [tuple(p) for p in s.posts]


def print_up(opts: PrintOptions) -> np.ndarray | None:
    """Which way is up in the print, in the posed model's directions. None when the export
    doesn't lay the ship out for a printer: it is turned in the slicer then."""
    if body_tag(opts) != "pieces":
        return None
    return split.ship_axes(opts) @ split.pose_rotation(opts.print_pose).T @ np.array([0.0, 0.0, 1.0])


def _base_room(opts: PrintOptions) -> tuple[float, float]:
    """How big the base of a stand can get by itself: no bigger than the plate, when the print
    is laid out for a printer. Lettering in its own color needs the prime tower next to it."""
    if opts.stand != "peg" or body_tag(opts) != "pieces":
        return math.inf, math.inf
    tower = bambu.TOWER_MM if opts.stand_shape == "rect" and opts.paint_colors > 1 else 0.0
    return opts.bed_w_mm - 2 * split.BED_MARGIN - 1.0, opts.bed_d_mm - 2 * split.BED_MARGIN - 1.0 - tower


def _ships_level(opts: PrintOptions, shape) -> list[np.ndarray]:
    """How high the ship's own level lies over each column of the grid, in cells: a slope when
    the ship is inclined or tilted, and nothing when it isn't. Past 60 degrees what is
    underneath isn't the belly."""
    a, b = math.radians(opts.tilt_deg), math.radians(opts.roll_deg)
    up = np.array([-math.sin(a) * math.cos(b), -math.sin(b), math.cos(a) * math.cos(b)])   # as _orient_and_scale turns it
    if not (a or b) or up[2] < 0.5:
        return []
    i, j = np.ogrid[:shape[0], :shape[1]]
    return [-(up[0] * i + up[1] * j) / up[2]]


def plan_stand(g: Grid, opts: PrintOptions, log=print, at: list[tuple[float, float]] | None = None,
               soles: float | None = None) -> StandSpec:
    """Pick where the post meets the model: under the center of mass, where the model is thick
    enough to take the peg socket and the underside is broad, not the edge of a thin fin or
    antenna. stand_forward_mm and stand_side_mm move it from there, as far as they say.
    at: a spot picked already for each post, which stays there (within SPOT_PLAY_MM).
    A figure stands on the base with its feet instead (_plan_figure). soles: how low they are."""
    from scipy import ndimage
    if opts.figure:
        return _plan_figure(g, opts, log, at, soles)
    size = opts.size_mm
    post_r = float(np.clip(size * 0.03, 3.0, 8.0))
    peg_r = post_r * 0.55 + 0.05
    peg_depth = float(np.clip(size * 0.05, 4.0, 10.0))
    up = print_up(opts)
    lying = up is not None and abs(up[2]) > math.cos(math.radians(UPRIGHT_DEG))
    clearance = socket_gap(opts.nozzle_mm) + (LYING_GAP if lying else 0.0)
    com = np.array(ndimage.center_of_mass(g.v))
    any_z = g.v.any(axis=2)
    low = np.where(any_z, np.argmax(g.v, axis=2), -1)
    # solid run upwards from the lowest voxel of each column
    run = np.zeros(any_z.shape, int)
    cols = np.argwhere(any_z)
    if len(cols) == 0:
        raise ValueError("Nothing to put on a stand")
    # Evaluate a window of columns around the center of mass (cheap and stable).
    rad = int(math.ceil(max(g.shape[:2]) * 0.25))
    cx, cy = int(com[0]), int(com[1])
    # how far the underside rises within the post's footprint: small on a broad belly,
    # large under a thin fin or keel (the post would only touch its edge), and whether
    # anything hangs lower inside the post's path (a fin beside a flat belly: the post drops
    # straight down through it)
    rp = max(1, int(round(post_r / g.pitch)))
    rc = rp + max(1, int(round(1.0 / g.pitch)))
    need = int(math.ceil((peg_depth + 1.0) / g.pitch))

    def uneven(level) -> tuple[np.ndarray, np.ndarray]:
        none = float(g.shape[2] + np.ptp(level))
        lowf = np.where(any_z, low - level, none).astype(np.float32)
        return ((lowf - parallel.disk_filter(np.minimum, lowf, rc, none)) * g.pitch,
                (parallel.disk_filter(np.maximum, lowf, rp, none) - lowf) * g.pitch)
    # Measured from the ship's own level as well: inclined 10 degrees, one side of the post's
    # footprint on a flat belly is over 1 mm lower, so no spot on the belly was good enough any
    # more and the post went 70 mm off to some slope that the pose had turned level.
    levels = [np.zeros(any_z.shape)] + _ships_level(opts, any_z.shape)
    sides = [uneven(level) for level in levels]
    # the post ends under what hangs lower (seat), so a little of that only shows as a gap
    step_mm = max(1.0, POST_STEP * post_r)

    def trouble(i: int, j: int) -> float:
        """How badly a post would sit at a column, 0 when it sits fine: mm of hull hanging
        lower than its end, there or anywhere else in its path."""
        return min(min(down[i, j] + up[i, j], 25.0) if up[i, j] > post_r or down[i, j] > step_mm else 0.0 for down, up in sides)

    def gap(i: int, j: int) -> float:
        """How far the end of a post stays away from the hull around its pin, mm."""
        return min(float(down[i, j]) for down, _ in sides)

    def seat(i: int, j: int) -> tuple[float, float, float]:
        """The end of a post at a column: right under the hull, level or along the ship's own
        level, whichever leaves less of a gap. Ending flat at the pin's socket, a post under
        an inclined belly met the hull on its low side first and kept the pin half out.
        Returns its height at the post's axis, and how it rises per mm along x and y."""
        level, (down, _) = min(zip(levels, sides), key=lambda both: both[1][0][i, j])
        a, b = (float(level[1, 0] - level[0, 0]), float(level[0, 1] - level[0, 0])) if min(level.shape) > 1 else (0.0, 0.0)
        return g.origin[2] + low[i, j] * g.pitch - float(down[i, j]) - SEAT_GAP_MM, a, b

    def pick(cx: int, cy: int, rad: int) -> tuple[int, int]:
        best, best_score = None, -1e18
        step = max(1, rad // 40)
        for i in range(max(cx - rad, 0), min(cx + rad + 1, g.shape[0]), step):
            for j in range(max(cy - rad, 0), min(cy + rad + 1, g.shape[1]), step):
                if low[i, j] < 0:
                    continue
                col = g.v[i, j, low[i, j]:]
                run[i, j] = gap_up = np.argmin(col) if not col.all() else len(col)
                # sideways moves count triple: a fin under the middle pushes the peg in front
                # of or behind it on the centerline before off to one side, where the fin
                # hides the post from the stand's front
                d = math.hypot(i - cx, (j - cy) * 3.0) * g.pitch
                # prefer a broad part of the underside (a shallower socket in the belly beats
                # a deep one up a fin), then columns that fit the socket, then close to the
                # target, then low. With nothing broad around, the least bad spot
                bad = trouble(i, j)
                score = (1e6 if gap_up >= need else gap_up * 100) - (3e6 + 3e4 * bad if bad else 0) \
                    - (d + STEP_COSTS * max(gap(i, j) - 1.0, 0.0)) * 10 - low[i, j] * g.pitch + (cy - j) * g.pitch  # ties: the front side
                if score > best_score:
                    best, best_score = (i, j), score
        if best is None:
            raise ValueError("Nothing to put on a stand")
        return best

    def nearest(at: tuple[float, float]) -> tuple[int, int]:
        """The column at a spot, or one right beside it when that takes the socket and the post better."""
        off = np.hypot(*(g.origin[:2] + (cols + 0.5) * g.pitch - at).T)
        close = cols[off <= max(SPOT_PLAY_MM, off.min())]
        best, best_score = None, -math.inf
        for i, j in close:
            col = g.v[i, j, low[i, j]:]
            run[i, j] = gap_up = np.argmin(col) if not col.all() else len(col)
            bad = trouble(i, j)
            d = math.hypot(*(g.origin[:2] + (np.array([i, j]) + 0.5) * g.pitch - at))
            score = (1e6 if gap_up >= need else gap_up * 100) - (1e3 + 30 * bad if bad else 0) - d * 10
            if score > best_score:
                best, best_score = (int(i), int(j)), score
        if run[best] * g.pitch < LEAST_PEG_MM + 1.0:
            log("  the model is too thin for the stand's pin where the viewer shows it: the post goes elsewhere")
            return pick(*(np.clip(((np.array(at) - g.origin[:2]) / g.pitch).astype(int), 0, np.array(g.shape[:2]) - 1).tolist()), rad)
        return best

    def moved(i: int, j: int) -> tuple[int, int]:
        """A picked column moved as the user asks. The post goes right there, also where the
        app wouldn't put it: looking for a better place again took it back to where it was."""
        if not (opts.stand_forward_mm or opts.stand_side_mm):
            return i, j
        # model axes after posing (NOSE_RIGHT): +x is the nose, -y the right side
        want = np.array([i + opts.stand_forward_mm / g.pitch, j - opts.stand_side_mm / g.pitch])
        for a, b in cols[np.argsort(((cols - want) ** 2).sum(axis=1), kind="stable")]:
            col = g.v[a, b, low[a, b]:]
            run[a, b] = gap_up = np.argmin(col) if not col.all() else len(col)
            if gap_up * g.pitch >= LEAST_PEG_MM + 1.0:
                break
        else:
            return i, j
        off = math.hypot(a - want[0], b - want[1]) * g.pitch
        if off > SPOT_PLAY_MM:
            log(f"  no hull thick enough for the stand's pin where the peg was moved to: it goes {off:.0f} mm from there")
        return int(a), int(b)

    def mouth(i: int, j: int) -> tuple[float, float]:
        # On a sloped underside (an incline or tilt) the socket's far edge is higher than
        # its near edge: measure the depth from the highest point of the mouth, and open
        # the mouth down to the lowest, or a 45 degree tilt leaves a scoop ~1 mm deep.
        rv = int(math.ceil((peg_r + clearance) / g.pitch))
        ii, jj = np.ogrid[-rv:rv + 1, -rv:rv + 1]
        win = low[max(i - rv, 0):i + rv + 1, max(j - rv, 0):j + rv + 1]
        disk = (ii * ii + jj * jj <= rv * rv)[max(rv - i, 0):, max(rv - j, 0):][:win.shape[0], :win.shape[1]]
        ring = win[disk & (win >= 0)]
        return (g.origin[2] + (ring.max() if len(ring) else low[i, j]) * g.pitch,
                g.origin[2] + (ring.min() if len(ring) else low[i, j]) * g.pitch)

    xs_occ = np.nonzero(any_z.any(axis=1))[0]
    length = (xs_occ[-1] - xs_occ[0] + 1) * g.pitch if len(xs_occ) else 0.0
    room = _base_room(opts)
    if at is not None:
        cells = [nearest(spot) for spot in at]
    elif opts.stand_posts >= 2 and length > 8 * post_r:
        # fore and aft of the balance point, each its own pick
        most = (room[0] if opts.stand_shape == "rect" else min(room)) / 2 - post_r - 12.0
        half = int(round(min(0.22 * length, max(most, 2 * post_r)) / g.pitch))
        cells = [moved(*pick(int(np.clip(cx + k * half, 0, g.shape[0] - 1)), cy, max(2, rad // 2))) for k in (-1, 1)]
    else:
        cells = [moved(*pick(cx, cy, rad))]
    fit = min(run[i, j] for i, j in cells) * g.pitch
    if fit < peg_depth + 1.0:
        peg_depth = max(LEAST_PEG_MM, fit - 1.0)
        log(f"  the model is thin under the post: socket depth limited to {peg_depth:.1f} mm")
    found = []
    for i, j in cells:
        top_z, mouth_z = mouth(i, j)
        found.append((g.origin[0] + (i + 0.5) * g.pitch, g.origin[1] + (j + 0.5) * g.pitch, top_z, mouth_z))
    # the first post is the one the base hangs from (the lowest underside: the shortest post)
    found.sort(key=lambda p: p[2])
    x, y, top_z, mouth_z = found[0]
    lo = g.origin
    hi = g.origin + np.array(g.shape) * g.pitch
    base_r = float(np.clip(0.3 * max(hi[0] - lo[0], hi[1] - lo[1]), 25.0, min(150.0, *(side / 2 for side in room))))
    spec = StandSpec(x, y, top_z, post_r, peg_r, peg_depth, base_r, mouth_z=mouth_z, clearance=clearance,
                     posts=[list(p) for p in found[1:]])
    if up is None or lying:
        _plan_roof(spec, up if lying else np.array([0.0, 0.0, 1.0]), g, low)
    elif math.hypot(up[0], up[1]) > 0:
        spec.ridge = tuple(np.array(up[:2]) / math.hypot(up[0], up[1]))
    spread = max(p[0] for p in found) - min(p[0] for p in found)
    if opts.stand_shape == "rect":
        _plan_rect(spec, hi[0] - lo[0], hi[1] - lo[1], opts.stand_text, opts.stand_text2, opts.stand_logo,
                   opts.stand_base_w_mm, opts.stand_base_d_mm, spread, nozzle_mm=opts.nozzle_mm, room=room)
    else:
        spec.base_r = max(spec.base_r, spread / 2 + post_r + 10.0)
        if opts.stand_base_w_mm > 0:
            spec.base_r = max(opts.stand_base_w_mm / 2, spread / 2 + post_r + 2.0)
    spec.in_way = max(gap(i, j) for i, j in cells)
    if spec.in_way <= step_mm:
        spec.in_way = 0.0
    spec.seats = [(g.origin[0] + (i + 0.5) * g.pitch, g.origin[1] + (j + 0.5) * g.pitch, *seat(i, j)) for i, j in cells]
    _steady(spec, g, com, opts, room)
    _balance(spec, g, com, log, opts.stand_height_mm)
    return spec


POST_STEP = 0.35          # of a post's radius: how far its end may stay away from the hull around its pin
STEP_COSTS = 3.0          # how many mm farther from the balance point a mm less of that is worth
SEAT_GAP_MM = 0.1         # left under the hull, so the pin goes all the way in
LEAST_POST_MM = 3.0       # what stays of a post's low side above the base


TIPPY = 0.15              # closer than this to the edge gets a warning
STAND_STEADY = 0.25       # of the height of its balance point: how far that is inside the base's edge. It
                          # takes a lean of 14 degrees to tip over then


def _steady(spec: StandSpec, g: Grid, com: np.ndarray, opts: PrintOptions, room: tuple[float, float]) -> None:
    """Make the base reach far enough under the balance point, on the side where it doesn't.
    Sizes the user gave stay, and so does the room on the plate."""
    cm = g.origin + (com + 0.5) * g.pitch
    need = STAND_STEADY * _above_table(spec, cm[2], opts.stand_height_mm)
    posts = np.array([p[:2] for p in all_posts(spec)])
    x0, x1, y0, y1 = _base_box(spec)
    if spec.shape != "rect":
        middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        off = float(np.hypot(*(cm[:2] - middle)))
        if opts.stand_base_w_mm > 0 or off + need <= spec.base_r:
            return
        r = min((off + need + spec.base_r) / 2, min(room) / 2)      # around the old base and what it needs
        if r > spec.base_r:
            spec.middle = tuple((middle + (cm[:2] - middle) / off * (r - spec.base_r)).tolist())
            spec.base_r = r
        return

    def reach(a: float, b: float, at: float, low: float, high: float, most: float) -> tuple[float, float]:
        """The side from a to b, made longer: it always covers low to high, where the posts are."""
        lo, hi = min(a, at - need), max(b, at + need)
        over = hi - lo - max(most, b - a)
        if over > 0:        # no room for all of it: what the other side can spare goes first
            if at - lo > hi - at:
                lo += over
            else:
                hi -= over
            if lo > low:
                lo, hi = low, hi - (lo - low)
            elif hi < high:
                lo, hi = lo + (high - hi), high
        return lo, hi
    edge = spec.post_r + 2.0
    if opts.stand_base_w_mm <= 0:
        x0, x1 = reach(x0, x1, cm[0], posts[:, 0].min() - edge, posts[:, 0].max() + edge, room[0])
    if opts.stand_base_d_mm <= 0:       # the posts stay behind the bevel
        y0, y1 = reach(y0, y1, cm[1], posts[:, 1].min() - edge - spec.text_band, posts[:, 1].max() + edge, room[1])
    if (x0, x1, y0, y1) != _base_box(spec):
        spec.base_w, spec.base_d = float(x1 - x0), float(y1 - y0)
        spec.middle = (float(x0 + x1) / 2, float(y0 + y1 + spec.text_band) / 2)


def _above_table(spec: StandSpec, z: float, height_mm: float) -> float:
    """How high a point of the model is once it is on the stand."""
    return float(z - spec.top_z + height_mm + spec.base_t)


def _balance(spec: StandSpec, g: Grid, com: np.ndarray, log=print, height_mm: float | None = None) -> None:
    """Will it stand? The model's balance point against the base's edge."""
    cm = g.origin[:2] + (com[:2] + 0.5) * g.pitch
    x0, x1, y0, y1 = _base_box(spec)
    if spec.shape == "rect":
        spec.balance = float(min(cm[0] - x0, x1 - cm[0], cm[1] - y0, y1 - cm[1]))
    else:
        bx, by = (x0 + x1) / 2, (y0 + y1) / 2
        spec.balance = float(spec.base_r - math.hypot(cm[0] - bx, cm[1] - by))
    if spec.balance < 0:
        log(f"  the model's balance point is {-spec.balance:.0f} mm outside the base: it would tip over; "
            + ("make the base bigger" if spec.feet else "make the base bigger or move the peg"))
    elif height_mm is not None:
        up = _above_table(spec, g.origin[2] + (com[2] + 0.5) * g.pitch, height_mm)
        spec.tippy = spec.balance < TIPPY * up
        if spec.tippy:
            log(f"  the model's balance point is only {spec.balance:.0f} mm inside the edge of the base: a nudge "
                "tips it over; make the base bigger or move the peg")


def _soles(g: Grid, parts) -> float:
    """How low the model's lowest point is. Its lowest cell says so only to the size of a cell,
    and what isn't printed doesn't count."""
    bottom = g.origin[2] + np.nonzero(g.v.any(axis=(0, 1)))[0][0] * g.pitch
    lowest = [z[z >= bottom - 1e-6].min() for z in (np.asarray(m.vertices)[:, 2] for _, m in parts) if (z >= bottom - 1e-6).any()]
    return float(min([z for z in lowest if z < bottom + g.pitch], default=bottom))


def _figure_height(opts: PrintOptions) -> float:
    """How far a figure's soles are above the top of its base: right on it, and a touch into it
    when the two print as one."""
    return -SOLES_IN_MM if opts.stand == "attached" else 0.0


def _figure_note(s: StandSpec, opts: PrintOptions) -> str:
    """How a figure is held on its stand, for the app."""
    if opts.stand == "attached":
        note = "The figure stands right on the base and prints as one piece with it."
    elif s.pins:
        pins = "a pin that goes" if s.pins == 1 else "two pins that go"
        note = f"The figure stands right on the base, held by {pins} up into its feet (orange in the viewer)."
    else:
        note = "The figure stands right on the base. Its feet are too small for pins at this size, so glue it on."
    if s.balance is not None and s.balance < 0:
        note += f" Warning: its balance point is {-s.balance:.0f} mm outside the base, so it would tip over. Make the base bigger."
    return note


def _plan_figure(g: Grid, opts: PrintOptions, log=print, at=None, soles: float | None = None) -> StandSpec:
    """The stand of a character: its feet (or a knee) are flat on the base, with no post. On a
    separate stand, pins hidden in the feet hold it. at: where the viewer shows those."""
    from scipy import ndimage
    any_z = g.v.any(axis=2)
    if not any_z.any():
        raise ValueError("Nothing to put on a stand")
    low = np.where(any_z, np.argmax(g.v, axis=2), -1)
    if soles is None:
        soles = _soles(g, [])
    room = _base_room(opts)
    height = np.ptp(np.nonzero(g.v.any(axis=(0, 1)))[0]) * g.pitch
    floor = low[any_z].min()
    on_it = any_z & (low <= floor + SOLE_FILL * height / g.pitch)
    under = any_z & (low <= floor + max(1.5, 0.05 * height) / g.pitch)    # with a raised heel or toe
    post_r = float(np.clip(opts.size_mm * 0.03, 3.0, 8.0))
    # the base goes under the middle of the feet and is just big enough for them, and for the
    # figure's balance point to be well inside. Bigger ones dwarfed a 75 mm figure
    feet = g.origin[:2] + (np.argwhere(under) + 0.5) * g.pitch
    a, b = feet.min(axis=0), feet.max(axis=0)
    middle = (a + b) / 2
    com = np.array(ndimage.center_of_mass(g.v))
    steady = max(FIGURE_STEADY * height, min(0.2 * height, 13.0))     # small ones are easier to knock over
    off = np.abs(g.origin[:2] + (com[:2] + 0.5) * g.pitch - middle)
    base_r = float(max(np.linalg.norm(feet - middle, axis=1).max() + FEET_MARGIN_MM, np.linalg.norm(off) + steady))
    wide, deep = np.maximum((b - a) / 2 + FEET_MARGIN_MM, off + steady) * 2
    # a figure prints standing up, so the holes for its pins are upright
    spec = StandSpec(*middle.tolist(), soles, post_r, post_r * 0.55 + 0.05, float(np.clip(opts.size_mm * 0.05, 4.0, 10.0)),
                     min(base_r, min(room) / 2), base_t=float(np.clip(FIGURE_BASE_T * height, 2.4, 4.0)),
                     mouth_z=soles, clearance=socket_gap(opts.nozzle_mm) + LYING_GAP, middle=tuple(middle.tolist()), feet=True)
    if opts.stand_shape == "rect":
        _plan_rect(spec, wide, deep, opts.stand_text, opts.stand_text2, opts.stand_logo,
                   opts.stand_base_w_mm, opts.stand_base_d_mm, nozzle_mm=opts.nozzle_mm, room=room)
    elif opts.stand_base_w_mm > 0:
        spec.base_r = opts.stand_base_w_mm / 2
    spec.sole_gap = SOLE_FILL * height
    if opts.stand == "peg":
        _pins_in_the_feet(spec, g, low, on_it, opts, at)
        log(f"  the figure stands on its base, with {spec.pins} pin(s) up into the feet" if spec.pins else
            "  the feet are too small for pins at this size: the figure stands flat on its base, glue it on")
    _balance(spec, g, com, log)
    return spec


def fill_soles(mesh: trimesh.Trimesh, s: StandSpec, log=print) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Fill the thin gaps between a figure's soles and the base. A foot that was a hair above
    the ground hovered over the base, and an arched sole left an air pocket. The filling
    slopes in from the edge of the foot, so it doesn't show as a ledge. Returns the mesh, and
    which face of the old one each of its faces takes its color from."""
    from manifold3d import CrossSection, Manifold, OpType
    same = np.arange(len(mesh.faces))
    floor, step = float(mesh.bounds[0][2]), s.sole_gap / SOLE_STEPS
    try:
        model = _as_solid(mesh)
        holes = [(x, y) for x, y, _, _ in all_posts(s)] if s.pins else []
        r = s.peg_r + s.clearance

        def disks(radius):
            return CrossSection.batch_boolean([CrossSection.circle(radius, quality=_circle_segments(r)).translate(h)
                                               for h in holes], OpType.Add)
        slabs = []
        for k in range(1, SOLE_STEPS + 1):
            foot = model.slice(floor + k * step)
            if holes:       # the pins' holes are cut out again below: they don't get wider
                foot += disks(r + 0.05) ^ _grown(foot, r)
            for j in range(k):
                area = foot.offset(-(k - j) * step)
                if not area.is_empty():
                    slabs.append(Manifold.extrude(area, step + 0.4 * step).translate((0, 0, floor + j * step)))
        if not slabs:
            return mesh, same
        filling = Manifold.batch_boolean(slabs, OpType.Add)
        if holes:
            filling -= Manifold.extrude(disks(r), 3 * s.sole_gap).translate((0, 0, floor - s.sole_gap))
        filling = filling.as_original()
        out, shape_id, face = _solid_mesh(model + filling)
        if not out.is_watertight:
            raise ValueError("not closed")
    except Exception as e:  # noqa: BLE001  the print is fine without it, with a gap under a foot
        log(f"  couldn't fill the gaps under the soles ({e})")
        return mesh, same
    new = shape_id == filling.original_id()
    source = np.where(new, 0, face)
    if new.any():
        from scipy.spatial import cKDTree
        soles = np.nonzero(mesh.triangles_center[:, 2] < floor + 3 * s.sole_gap)[0]
        source[new] = soles[cKDTree(mesh.triangles_center[soles]).query(out.triangles_center[new])[1]]
    return out, source


def _grown(area, by: float):
    """An outline with holes up to that radius closed."""
    return area.offset(by + 0.1).offset(-by - 0.1)


def _pins_in_the_feet(s: StandSpec, g: Grid, low: np.ndarray, on_it: np.ndarray, opts: PrintOptions, at=None) -> None:
    """Find room for one or two pins where the figure touches the ground: as thick and long as
    the feet have room for, with a wall around the hole, and far apart, so it can't turn."""
    from scipy import ndimage
    p, wall = g.pitch, max(LEAST_PIN_WALL_MM, 1.5 * opts.nozzle_mm)
    around = s.clearance + wall
    ii, jj = np.nonzero(on_it)
    pad = int(math.ceil((s.peg_r + around) / p)) + 1
    i0, j0 = np.maximum([ii.min() - pad, jj.min() - pad], 0)
    i1, j1 = ii.max() + pad + 1, jj.max() + pad + 1
    floor = int(low[on_it].min())
    layers = int(math.ceil((s.peg_depth + s.peg_r + around) / p)) + 2
    v = g.v[i0:i1, j0:j1, floor:floor + layers].copy()
    on = on_it[i0:i1, j0:j1]
    # what fill_soles() adds: it slopes in from the edge of the foot
    inside, gap = ndimage.distance_transform_edt(on), low[i0:i1, j0:j1] - floor
    k = np.arange(v.shape[2])
    v |= (on[:, :, None] & (k < gap[:, :, None])) & (inside[:, :, None] > gap[:, :, None] - k)
    # how far every cell is from the outside; the ground isn't outside
    v = np.pad(v, ((1, 1), (1, 1), (0, 1)))
    free = ndimage.distance_transform_edt(np.concatenate([np.repeat(v[:, :, :1], pad, axis=2), v], axis=2))[1:-1, 1:-1, pad:-1] * p - p / 2
    free = np.where(on[:, :, None], free - around, -1.0)
    spots = g.origin[:2] + (np.argwhere(on) + [i0, j0] + 0.5) * p
    free = free[on]                                      # spot x layer
    up = (np.arange(free.shape[1]) + 0.5) * p
    free[:, up < s.sole_gap] += wall / 2        # in the filling the hole only has to be out of sight
    foot = ndimage.label(on, np.ones((3, 3)))[0][on]
    if at:      # one pin at each spot the viewer shows
        away = np.array([np.hypot(*(spots - a).T) for a in np.asarray(at, float)])
        near = away.min(axis=0) <= max(SPOT_PLAY_MM, p)
        if len(np.unique(away.argmin(axis=0)[near])) == len(at):
            free, spots, foot = free[near], spots[near], away.argmin(axis=0)[near]
        else:
            at = None

    def widest(depth: float) -> np.ndarray:
        """The thickest pin of that length at each spot. The cone over its hole gets narrower."""
        over = np.maximum(0.0, up - depth)
        most = np.where(up <= depth + s.peg_r, free + over, np.inf).min(axis=1)
        return np.minimum(most, s.peg_r)

    best = None
    for depth in np.arange(s.peg_depth, LEAST_PEG_MM - 1e-6, -0.5):
        r = widest(depth)
        for want in np.arange(s.peg_r, LEAST_PIN_R_MM - 1e-6, -0.1):
            fits = np.nonzero(r >= want)[0]
            if not len(fits):
                continue
            # the roomiest spot, then the one that is far from it and roomy too
            first = fits[np.argmax(r[fits] + free[fits].min(axis=1, initial=np.inf, where=up <= depth))]
            far = np.hypot(*(spots[fits] - spots[first]).T)
            rest = fits[foot[fits] != foot[first]]              # the other foot
            both = len(rest) > 0
            if at and len(at) > 1 and not both:
                continue
            if not both and not at:
                rest = fits[far >= max(4 * want, 0.5 * far.max())]
            second = [rest[np.argmax(free[rest].min(axis=1, initial=np.inf, where=up <= depth))]] if len(rest) else []
            # two are worth more than a bit of thickness or length
            score = min(want / 1.5, 1.0 + want / 20) * min(depth / 4.0, 1.0 + depth / 40) * (1.6 if both else 1.2 if second else 1.0)
            if best is None or score > best[0]:
                best = score, want, depth, [first, *second]
    if best is None:
        if at:
            _pins_in_the_feet(s, g, low, on_it, opts)
        return
    _, s.peg_r, s.peg_depth, found = best
    s.peg_r, s.peg_depth, s.pins = float(s.peg_r), float(s.peg_depth), len(found)
    (s.x, s.y), *more = spots[found].tolist()
    s.posts = [[x, y, s.top_z, s.mouth_z] for x, y in more]
    _plan_roof(s, np.array([0.0, 0.0, 1.0]), g, low)


def _plan_rect(s: StandSpec, model_w: float, model_d: float, text: str,
               text2: str = "", logo: str = "", base_w: float = 0.0, base_d: float = 0.0,
               spread: float = 0.0, nozzle_mm: float = 0.4,
               room: tuple[float, float] = (math.inf, math.inf)) -> None:
    """Rectangular plinth about half the model's footprint, but no bigger than the room for
    it. With a plate (text, a second line and/or a logo), its front edge is bevelled back at
    PLATE_ANGLE and the plate stands out of that sloped face, so it reads when you look at
    the stand from the front. The post stays behind the bevel.

    The plate scales with the model, but never below what the nozzle prints: every
    letter stroke is at least min_stroke wide and the logo at least _logo_min_size, so a
    small ship gets a taller face (and a wider base if the text needs it) rather than
    lettering too fine to print."""
    s.shape = "rect"
    if s.feet:      # a figure's: as big as it says, plus the plate
        s.base_w, s.base_d = float(min(model_w, room[0])), float(min(model_d, room[1]))
    else:
        s.base_w = float(np.clip(0.55 * model_w, 50.0, min(400.0, room[0])))
        s.base_d = float(np.clip(0.4 * model_d, 35.0, min(300.0, room[1])))
    if base_w > 0:
        s.base_w = float(base_w)
    if base_d > 0:
        s.base_d = float(base_d)
    if not s.feet:
        s.base_w = max(s.base_w, spread + 2 * s.post_r + 10.0)   # both posts on the base
    s.text = (text or "").strip()[:60]
    s.text2 = (text2 or "").strip()[:60]
    s.logo = logo if logo and Path(logo).is_file() else ""
    s.raised = TEXT_FOOT_MM + max(TEXT_NOZZLES * float(nozzle_mm or 0.4), TEXT_LEAST_MM)
    s.min_stroke = max(PLATE_STROKE_MIN_MM, PLATE_STROKE_NOZZLES * float(nozzle_mm or 0.4))
    if _has_plate(s):
        t = 2.2 * s.base_t if s.feet else 0.18 * s.base_d
        if s.text and s.text2:
            t *= 1.3  # two lines need a taller face
        s.base_t = float(np.clip(t, 5.0 if s.feet else 9.0, 20.0 if s.text2 else 16.0))   # tall enough to read
        # never smaller than the lettering and logo need at their minimum printable size
        need_w, need_h = _plate_min_box(s)
        face_need = need_h + 2 * PLATE_MARGIN_V
        s.base_t = max(s.base_t, face_need * math.sin(math.radians(PLATE_ANGLE)) + PLATE_FOOT)
        s.base_w = max(s.base_w, need_w + 2 * PLATE_MARGIN_U)
        if s.feet:      # they stand behind the bevel, with their margin
            s.text_band = _bevel_run(s)
            if base_d <= 0:
                s.base_d = float(min(s.base_d + s.text_band, room[1]))
        else:
            s.text_band = _bevel_run(s) + 4.0
            s.base_d = max(s.base_d, s.text_band + 2 * s.post_r + 4.0)   # the post clears the bevel
    elif s.feet:
        s.text_band = 0.0
    else:
        s.base_t, s.text_band = 5.0, 0.0


FEET_MARGIN_MM = 3.0      # of the base around a figure's feet
FIGURE_STEADY = 0.14      # of its height: how far its balance point is inside the edge of the base
FIGURE_BASE_T = 0.035     # of its height: how thick the base is, without a name plate
SOLE_FILL = 0.007         # of a figure's height: the gap under an arch, a heel or a toe that the
                          # print fills, so all of the foot is on the base
SOLE_STEPS = 4            # the filling slopes in by 45 degrees, in this many steps
SOLES_IN_MM = 0.3         # how deep they go into a base that prints as one with them
LEAST_PIN_R_MM = 0.8      # the thinnest pin into a foot
LEAST_PIN_WALL_MM = 0.6   # left around its hole


def _has_plate(s: StandSpec) -> bool:
    return s.shape == "rect" and bool(s.text or s.text2 or s.logo)


PLATE_ANGLE = 55.0        # degrees from horizontal: steep enough to read from the front
PLATE_FOOT = 1.5          # the bevel starts this high above the bed (keeps a crisp first layer)
# Lettering and logo stand on a foot in the base's color, a hair wider than they are. Bambu
# Studio paints over a strip of color up to 0.5 mm wide between two of another one, so narrow
# gaps in a logo came out in the logo's color. With the feet beside it a gap is never that
# narrow, and the step gives each layer a corner to change color at. What is above the foot has
# to be this high (nozzle widths, and mm): a thin stroke is one short line on each layer, and
# Arachne leaves out those that are hardly longer than they are wide.
TEXT_FOOT_MM, TEXT_STEP_MM = 0.35, 0.03
TEXT_NOZZLES, TEXT_LEAST_MM = 2.125, 0.45
PLATE_MARGIN_U, PLATE_MARGIN_V = 3.0, 1.2   # mm kept clear around the plate's contents
OUTLINE_PX_MM = 100.0     # letters are traced from a drawing this fine
OUTLINE_MAX_PX = 12e6     # (coarser for a very long line)
PLATE_PX_MM = 20.0        # the plate is laid out in steps of 1/20 mm
# Letter strokes are at least this many nozzle widths (0.6 mm with a 0.4 mm nozzle),
# whatever the scale.
PLATE_STROKE_NOZZLES = 1.5
PLATE_STROKE_MIN_MM = 0.5
PLATE_LINE2_RATIO = 0.7   # the second line's size against the first
PLATE_LINE_SPACING = 0.18  # gap between the lines, as a share of the first line's size
# Smallest logo: this tall for a compact badge, less for a wide wordmark (the same area).
# About the size on a 1:100 S-65 Stingray, which printed cleanly. Logos are never redrawn
# to suit the nozzle: a small ship gets a bigger plate instead.
PLATE_LOGO_H_MM = 18.0
PLATE_LOGO_AREA_MM2 = 430.0


def _bevel_run(s: StandSpec) -> float:
    """Horizontal depth of the beveled front face."""
    return (s.base_t - PLATE_FOOT) / math.tan(math.radians(PLATE_ANGLE))


def _base_box(s: StandSpec):
    """(x0, x1, y0, y1) of the base in model coordinates, centered on the posts, or on the
    feet of a figure."""
    ps = all_posts(s) if s.middle is None else [s.middle]
    cx = sum(p[0] for p in ps) / len(ps)
    cy = sum(p[1] for p in ps) / len(ps)
    if s.shape == "rect":
        y_back = cy + (s.base_d - s.text_band) / 2
        return cx - s.base_w / 2, cx + s.base_w / 2, y_back - s.base_d, y_back
    return cx - s.base_r, cx + s.base_r, cy - s.base_r, cy + s.base_r


def _plate_font(size: int):
    from PIL import ImageFont
    for name in ("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


_STROKE_RATIO: list[float] = []


def _font_stroke_ratio() -> float:
    """The plate font's stem width as a share of its size (about 0.15 for a bold sans),
    measured once on a lowercase l."""
    if not _STROKE_RATIO:
        from PIL import Image, ImageDraw
        size = 200
        f = _plate_font(size)
        bx = f.getbbox("l")
        im = Image.new("L", (bx[2] - bx[0] + 4, bx[3] - bx[1] + 4), 0)
        ImageDraw.Draw(im).text((2 - bx[0], 2 - bx[1]), "l", fill=255, font=f)
        a = np.asarray(im) > 127
        rows = a[a.shape[0] // 3: 2 * a.shape[0] // 3].sum(axis=1)
        r = float(np.median(rows[rows > 0])) / size if (rows > 0).any() else 0.15
        _STROKE_RATIO.append(float(np.clip(r, 0.08, 0.3)))
    return _STROKE_RATIO[0]


def _plate_line_floors(s: StandSpec, px_mm: float) -> list[int]:
    """Smallest font size (px) for each plate line: strokes at least min_stroke wide.
    With two lines the first stays PLATE_LINE2_RATIO bigger than the second."""
    floor = int(math.ceil(s.min_stroke / _font_stroke_ratio() * px_mm))
    if s.text and s.text2:
        return [int(math.ceil(floor / PLATE_LINE2_RATIO)), floor]
    return [floor]


def _plate_logo_mask(s: StandSpec):
    """The logo mask (bool array), cropped to its ink, or None."""
    if not s.logo:
        return None
    from PIL import Image
    a = np.asarray(Image.open(s.logo).convert("L")) > 127
    if not a.any():
        return None
    r = np.where(a.any(axis=1))[0]
    c = np.where(a.any(axis=0))[0]
    return a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


def _logo_min_size(m: np.ndarray) -> tuple[float, float]:
    """(width, height) in mm: the smallest a logo is printed, keeping its proportions."""
    aspect = m.shape[1] / m.shape[0]
    h = min(PLATE_LOGO_H_MM, math.sqrt(PLATE_LOGO_AREA_MM2 / aspect))
    return h * aspect, h


def _plate_min_box(s: StandSpec) -> tuple[float, float]:
    """(width, height) in mm the plate's contents need at their smallest printable size:
    the lines at their floor sizes, the logo at _logo_min_size."""
    lines = [t for t in (s.text, s.text2) if t]
    px = PLATE_PX_MM
    text_w = text_h = 0.0
    if lines:
        floors = _plate_line_floors(s, px)
        boxes = [_plate_font(f).getbbox(t) for f, t in zip(floors, lines)]
        text_w = max(b[2] - b[0] for b in boxes) / px
        text_h = (sum(b[3] - b[1] for b in boxes) + int(PLATE_LINE_SPACING * floors[0]) * (len(lines) - 1)) / px
    h = text_h
    logo_w = 0.0
    m = _plate_logo_mask(s)
    if m is not None:
        logo_w, logo_h = _logo_min_size(m)
        h = max(h, logo_h)
    w = logo_w + text_w + (2.0 if lines and m is not None else 0.0)
    return w + 0.5, h + 0.2


@dataclass
class PlateItem:
    """A logo or a line of text on the plate: its artwork, and where it goes in mm from the
    layout's top left corner."""
    part: str             # one of STAND_PARTS
    x: float
    y: float
    w: float
    h: float
    image: np.ndarray     # 0..255, light is raised


@dataclass
class PlateLayout:
    u0: float             # left edge, along x
    v_top: float          # top edge, up the sloped face from its foot
    w: float
    h: float
    items: list[PlateItem]


def _plate_layout(s: StandSpec) -> PlateLayout | None:
    """What goes where on the plate; None without one. The logo (if any) is on the left at
    the face's full height, then the text: one line, or two with the second about 70% the
    size of the first, each centered. Nothing goes below the printable minimum: the lines
    keep their floor sizes and the logo its _logo_min_size."""
    if not _has_plate(s):
        return None
    from PIL import Image, ImageDraw
    x0, x1, _, _ = _base_box(s)
    face_len = (s.base_t - PLATE_FOOT) / math.sin(math.radians(PLATE_ANGLE))
    box_w, box_h = (x1 - x0) - 2 * PLATE_MARGIN_U, face_len - 2 * PLATE_MARGIN_V
    px_mm = PLATE_PX_MM
    W, H = int(box_w * px_mm), max(1, int(box_h * px_mm))

    m = _plate_logo_mask(s)
    lw = lh = 0
    if m is not None:
        mh, mw = m.shape
        lw = max(1, int(round(mw * H / mh)))
        if s.text or s.text2:   # a third of the plate, or its smallest size if that's more
            lw = min(lw, max(W // 3, int(math.ceil(_logo_min_size(m)[0] * px_mm))))
        lw = min(lw, W)
        lh = min(H, max(1, int(round(mh * lw / mw))))
    gap = int(0.5 * px_mm * 4) if lw and (s.text or s.text2) else 0
    text_w = W - lw - gap

    lines = [t for t in (s.text, s.text2) if t]
    block_w = block_h = 0
    spacing = PLATE_LINE_SPACING
    size = 0
    if lines and text_w > px_mm:
        ratios = [1.0, PLATE_LINE2_RATIO][:len(lines)] if s.text else [1.0]
        floors = _plate_line_floors(s, px_mm)
        size = max(8, int(H / (sum(ratios) + spacing * (len(lines) - 1))))
        while True:
            sizes = [max(fl, int(size * r)) for fl, r in zip(floors, ratios)]
            fonts = [_plate_font(z) for z in sizes]
            boxes = [f.getbbox(t) for f, t in zip(fonts, lines)]
            widths = [bx[2] - bx[0] for bx in boxes]
            heights = [bx[3] - bx[1] for bx in boxes]
            total_h = sum(heights) + int(spacing * sizes[0]) * (len(lines) - 1)
            at_floor = all(z <= fl for z, fl in zip(sizes, floors))
            if (max(widths) <= text_w and total_h <= H) or at_floor or size <= 8:
                break
            size = int(size * 0.94)
        line_gap = int(spacing * sizes[0])
        block_w = max(widths)
        block_h = total_h

    H = max(H, block_h)
    total_w = max(1, lw + gap + block_w)
    items = []
    if lw:
        items.append(PlateItem("logo", 0.0, (H - lh) // 2 / px_mm, lw / px_mm, lh / px_mm,
                               m.astype(np.uint8) * 255))
    if block_w:
        y = (H - block_h) // 2
        names = ["text", "text2"] if s.text else ["text2"]
        for t, name, z, w, h in zip(lines, names, sizes, widths, heights):
            # drawn much bigger than it is laid out: the outline is traced from this
            k = max(1.0, min(OUTLINE_PX_MM / px_mm, math.sqrt(OUTLINE_MAX_PX / max(w * h, 1))))
            f = _plate_font(int(round(z * k)))
            bx = f.getbbox(t)
            im = Image.new("L", (max(1, bx[2] - bx[0]), max(1, bx[3] - bx[1])), 0)
            ImageDraw.Draw(im).text((-bx[0], -bx[1]), t, fill=255, font=f)
            items.append(PlateItem(name, (lw + gap + (block_w - w) // 2) / px_mm, y / px_mm,
                                   w / px_mm, h / px_mm, np.asarray(im)))
            y += h + line_gap
    w_mm, h_mm = total_w / px_mm, H / px_mm
    return PlateLayout((x0 + x1) / 2 - w_mm / 2,           # centered along the plate
                       face_len / 2 + h_mm / 2, w_mm, h_mm, items)   # and up the face


STAND_PARTS = ("base", "logo", "text", "text2", "post")   # what the numbers in stand_parts mean
CURVE_TOL_MM = 0.003      # round shapes and letter curves are this close to exact


def _circle_segments(r: float) -> int:
    return 4 * math.ceil(math.pi / math.acos(1 - CURVE_TOL_MM / max(r, 0.1)) / 4)


def _outline(item: PlateItem):
    """The item's artwork as a cross section in mm: x right, y up, from its top left corner."""
    from manifold3d import CrossSection
    from scipy import ndimage
    from skimage.measure import find_contours
    a = np.pad(item.image, 3).astype(np.float32)
    px = item.w / item.image.shape[1]              # mm per pixel
    tol = CURVE_TOL_MM
    if item.part == "logo":   # a hard-edged picture: take the pixel steps out of its edges
        a = ndimage.gaussian_filter(a, 1.0)
        tol = max(tol, 0.5 * px)
    scale = np.array([px, -item.h / item.image.shape[0]])
    loops = [(c[:-1, ::-1] - 3 + 0.5) * scale for c in find_contours(a, 127.5)]
    return CrossSection.even_odd(loops).simplify(tol)


def _stand_solid(s: StandSpec, height: float, peg: bool):
    """The stand as an exact solid (base bottom at z=0) and which part each of its source
    shapes is: {shape id: index into STAND_PARTS}."""
    from manifold3d import JoinType, Manifold, OpType
    shapes, part_of = [], {}

    def add(shape, part: str = "base"):
        shape = shape.as_original()
        part_of[shape.original_id()] = STAND_PARTS.index(part)
        shapes.append(shape)

    x0, x1, y0, y1 = _base_box(s)
    ch = min(1.5, s.base_t / 2)                        # 45 degree chamfers
    th = math.radians(PLATE_ANGLE)
    plate = _plate_layout(s)
    if s.shape == "rect":
        base = Manifold.cube((x1 - x0, y1 - y0, s.base_t)).translate((x0, y0, 0))
        edges = [((1, 0), x0), ((-1, 0), -x1), ((0, -1), -y1), ((0, 1), y0)]   # inward normal, offset
        for (nx, ny), off in edges:
            base = base.trim_by_plane((nx, ny, 1), (off + ch) / math.sqrt(2))                 # bottom edge
            if plate is None or ny != 1:
                base = base.trim_by_plane((nx, ny, -1), (off - s.base_t + ch) / math.sqrt(2))   # top edge
        if plate is not None:                          # the sloped face replaces the front edge
            n = (0.0, math.sin(th), -math.cos(th))
            base = base.trim_by_plane(n, y0 * n[1] + PLATE_FOOT * n[2])
        add(base)
    else:
        r, seg = s.base_r, _circle_segments(s.base_r)
        rim = Manifold.cylinder(s.base_t - 2 * ch, r, quality=seg).translate((0, 0, ch)) if s.base_t > 2 * ch \
            else Manifold.cylinder(1e-3, r, quality=seg).translate((0, 0, ch - 5e-4))
        core = Manifold.cylinder(s.base_t, r - ch, quality=seg)
        add(Manifold.batch_hull([rim, core]).translate(((x0 + x1) / 2, (y0 + y1) / 2, 0)))
    for px, py, ptz, _ in all_posts(s):
        top = s.base_t + height + (ptz - s.top_z)
        # posts start inside the base, so its underside stays one flat face
        end = low = top         # of the post: at its axis, and its lowest edge
        seat = min(s.seats, key=lambda q: math.hypot(q[0] - px, q[1] - py), default=None) if peg and not s.feet else None
        if seat is not None:    # a post that isn't separate goes into the hull, so it isn't cut
            slope = math.hypot(seat[3], seat[4])
            end = min(top, max(seat[2] - s.top_z + s.base_t + height, s.base_t + LEAST_POST_MM + slope * s.post_r))
            low = end - slope * s.post_r
        if not s.feet:
            high = end + (end - low)
            post = Manifold.cylinder(high - s.base_t / 2, s.post_r, quality=_circle_segments(s.post_r))
            if high > low:
                n = math.sqrt(1 + slope * slope)
                post = post.trim_by_plane((seat[3] / n, seat[4] / n, -1 / n), (s.base_t / 2 - end) / n)
            add(post.translate((px, py, s.base_t / 2)), "post")
        if peg:
            r, seg = s.peg_r, _circle_segments(s.peg_r)
            tip = top + s.peg_depth - 0.4
            pin = Manifold.cylinder(tip - 0.4 - (low - 1), r, quality=seg).translate((0, 0, low - 1))
            point = Manifold.cylinder(0.4, r, r - 0.4, quality=seg).translate((0, 0, tip - 0.4))
            pin = Manifold.batch_hull([pin, point])         # the tip finds the socket
            if s.roof is not None:                          # and stays under the socket's cone
                pin ^= _under_roof(s).translate((0, 0, top))
            add(pin.translate((px, py, 0)), "post")
    for item in plate.items if plate else ():
        shape = _outline(item)
        if shape.is_empty():
            continue
        u, v = plate.u0 + item.x, plate.v_top - item.y
        # plate axes: x along the plate, y up the slope, z out of it
        frame = np.array([[1, 0, 0, u],
                          [0, math.cos(th), -math.sin(th), y0 + v * math.cos(th)],
                          [0, math.sin(th), math.cos(th), PLATE_FOOT + v * math.sin(th)]])
        foot = shape.offset(TEXT_STEP_MM, JoinType.Miter)
        add(Manifold.extrude(foot, TEXT_FOOT_MM + 0.6).translate((0, 0, -0.6)).transform(frame))
        add(Manifold.extrude(shape, s.raised - TEXT_FOOT_MM + 0.1).translate((0, 0, TEXT_FOOT_MM - 0.1)).transform(frame), item.part)
    return Manifold.batch_boolean(shapes, OpType.Add), part_of


def _under_roof(s: StandSpec):
    """What a pin can fill of the cone over its socket, from the middle of the socket's mouth."""
    from manifold3d import Manifold
    far = 4 * (s.peg_depth + s.peg_r) + 10
    lean, way = math.degrees(math.acos(min(1.0, s.up[2]))), math.degrees(math.atan2(s.up[1], s.up[0]))
    cone = Manifold.cylinder(far, far, 0.0, quality=_circle_segments(s.peg_r)).translate((0, 0, -far))
    cone = cone.trim_by_plane((0, 0, -1), max(0.0, SOCKET_TIP_R + s.clearance * (1 - math.sqrt(2))))
    x, y, z = np.array(s.roof) - np.array(s.up) * s.clearance * math.sqrt(2)
    return cone.rotate((0, lean, way)).translate((x, y, z))


def _solid_mesh(solid) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    """A solid as a mesh, with each face's source shape id and its face number there."""
    out = solid.to_mesh64()
    faces = np.asarray(out.tri_verts).astype(np.int64)
    same = np.arange(len(out.vert_properties))
    same[np.asarray(out.merge_from_vert, np.int64)] = np.asarray(out.merge_to_vert, np.int64)
    mesh = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], same[faces], process=False)
    mesh.remove_unreferenced_vertices()
    runs = np.diff(np.asarray(out.run_index, np.int64)) // 3
    return mesh, np.repeat(np.asarray(out.run_original_id, np.int64), runs), np.asarray(out.face_id, np.int64)


def make_stand_mesh(s: StandSpec, height: float, peg: bool) -> trimesh.Trimesh:
    """The stand, built from exact shapes: flat faces, sharp edges, and lettering and logo
    cut straight from their outlines. Its base bottom is at z=0. metadata["stand_parts"] has
    each face's part, as an index into STAND_PARTS."""
    solid, part_of = _stand_solid(s, height, peg)
    mesh, shape_id, _ = _solid_mesh(solid)
    mesh.metadata["stand_parts"] = np.array([part_of[i] for i in shape_id], np.int8)
    return mesh


def _as_solid(mesh: trimesh.Trimesh):
    """A closed mesh as an exact solid that knows which face is which."""
    from manifold3d import Manifold, Mesh64
    solid = Manifold(Mesh64(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces).astype(np.uint64),
                            face_id=np.arange(len(mesh.faces), dtype=np.uint64)))
    if solid.is_empty():
        raise ValueError(str(solid.status()))
    return solid


def join_stand(mesh: trimesh.Trimesh, s: StandSpec, height: float, log=print) -> tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
    """An attached stand: the finished model and the exact stand as one solid. Returns the
    mesh, each face's stand part (-1 on the model) and the model face it came from (-1 on
    the stand), so paint can be carried over."""
    # the post reaches into the model by most of the socket depth so the joint is solid
    solid, part_of = _stand_solid(s, height + s.peg_depth * 0.6, peg=False)
    solid = solid.translate((0, 0, s.top_z - height - s.base_t))
    n = len(mesh.faces)
    try:
        model = _as_solid(mesh)
        out, shape_id, face = _solid_mesh(model + solid)
        part = np.array([part_of.get(i, -1) for i in shape_id.tolist()], np.int8)
        return out, part, np.where(part < 0, face, -1)
    except Exception as e:  # noqa: BLE001  not a closed solid: the two still print as one where they overlap
        log(f"  the stand overlaps the model instead of being merged into it ({e})")
        stand, shape_id, _ = _solid_mesh(solid)
        part = np.concatenate([np.full(n, -1), [part_of[i] for i in shape_id.tolist()]]).astype(np.int8)
        return trimesh.util.concatenate([mesh, stand]), part, np.concatenate([np.arange(n), np.full(len(stand.faces), -1)])


def stand_filaments(opts: "PrintOptions", colors: list[str]) -> tuple[list[str], dict[int, int]]:
    """The filament list with the stand's colors added (a color already in the list is
    reused), and stand part -> filament number. Unset: the base takes filament 1, the
    post, logo and text the base's."""
    colors = list(colors)

    def slot(hex_: str) -> int:
        hex_ = hex_.strip().upper()
        for i, c in enumerate(colors):
            if c.upper() == hex_:
                return i + 1
        colors.append(hex_)
        return len(colors)
    want = [opts.stand_base_color, opts.stand_logo_color, opts.stand_text_color, opts.stand_text2_color,
            opts.stand_post_color]
    base = slot(want[0]) if want[0] else 1
    out = {0: base}
    for k in range(1, len(STAND_PARTS)):
        out[k] = slot(want[k]) if want[k] else base
    return colors, out


def _plan_roof(s: StandSpec, up: np.ndarray, g: Grid, low: np.ndarray) -> None:
    """Put a cone over the end of the socket, upright in the print: high enough to clear the
    pin where the model has room for it. In a thin model it comes down, and the pin's end is
    shaped to go into it (_stand_solid)."""
    r = s.peg_r + s.clearance
    up = up / np.linalg.norm(up) * (1.0 if up[2] > 0 else -1.0)
    lean = math.hypot(up[0], up[1])
    point = np.array([0.0, 0.0, s.peg_depth]) + r * (lean + up[2]) * up
    # the least height of the model's inside over a socket's mouth, there and at the cone's point
    room = math.inf
    for x, y, z, _ in all_posts(s):
        for at in ((x, y), (x + point[0], y + point[1])):
            a, b, _ = g.index([*at, z])
            if low[a, b] >= 0:
                col = g.v[a, b, low[a, b]:]
                run = len(col) if col.all() else int(np.argmin(col))
                room = min(room, g.origin[2] + (low[a, b] + run) * g.pitch - z)
    room = max(room - 1.0, s.peg_depth)
    point[2] -= max(0.0, point[2] - SOCKET_TIP_R * up[2] - room)
    s.roof, s.up = tuple(point), tuple(up)


def _ridge_reach(r: float) -> float:
    """How far the ridges of a socket reach from its middle."""
    return max(r, math.sqrt(2) * r - SOCKET_RIDGE_CUT)


def cut_socket(g: Grid, s: StandSpec) -> None:
    """Cut the pin's socket when g is meshed. Its cells stay filled until then: the fitted
    surface draws back from a hole in them, which makes the socket too wide for the pin.

    The socket prints without support inside, which would keep the pin out: 45 degree ridges
    are its roof when the ship prints nose up or down, and a cone at its end is its roof
    when the ship lies flat."""
    r = s.peg_r + s.clearance
    half, reach = r / math.sqrt(2), _ridge_reach(r)
    (rx, ry), (ux, uy, uz) = s.ridge, s.up

    def socket(X, Y, z, px, py, pz, bottom):
        dx, dy, dz = X - px, Y - py, z - pz
        a, b = np.abs(dx * rx + dy * ry), np.abs(dy * rx - dx * ry)
        ridge = np.maximum(np.maximum((a + b) / math.sqrt(2) - r, b - half), a - reach)
        side = np.hypot(dx, dy) - r
        if not s.feet:      # those print standing up, and a foot has no room for ridges
            side = np.minimum(side, ridge)
        if s.roof is None:
            end = dz - s.peg_depth
        else:
            dx, dy, dz = dx - s.roof[0], dy - s.roof[1], dz - s.roof[2]
            down = -(dx * ux + dy * uy + dz * uz)
            out = np.sqrt(np.maximum(dx * dx + dy * dy + dz * dz - down * down, 0.0))
            end = np.maximum((out - down) / math.sqrt(2), SOCKET_TIP_R - down)
        return np.maximum(np.maximum(side, end), bottom - z)
    for px, py, ptz, pmz in all_posts(s):
        mouth = ptz if pmz is None else min(pmz, ptz)
        g.cut_sdf.append(partial(socket, px=px, py=py, pz=ptz, bottom=mouth - 3.0))


def socket_reinforcement(g: Grid, s: StandSpec, wall_mm: float) -> np.ndarray:
    X, Y = np.meshgrid(g.centers(0), g.centers(1), indexing="ij")
    z = g.centers(2)
    keep = np.zeros(g.shape, bool)
    for px, py, ptz, _ in all_posts(s):
        disk = np.hypot(X - px, Y - py) < _ridge_reach(s.peg_r + s.clearance) + wall_mm + 1.0
        zmask = z < ptz + s.reach + wall_mm + 1.0
        keep |= disk[:, :, None] & zmask[None, None, :]
    return keep


# --- output ---------------------------------------------------------------------

def repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)
    return mesh


def decimate(mesh: trimesh.Trimesh, max_faces: int, log=print) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        out = mesh.simplify_quadric_decimation(face_count=max_faces)
        # simplification can leave a few two-triangle slivers that fail watertight checks
        out = _drop_small_pieces(out, 8)
        if not out.is_watertight:   # or a single triangle missing here and there
            trimesh.repair.fill_holes(out)
        log(f"  reduced {len(mesh.faces):,} -> {len(out.faces):,} triangles")
        return out
    except Exception as e:  # fast-simplification missing or failed
        log(f"  could not reduce triangle count ({e}); keeping full mesh")
        return mesh


def finish_shapes(meshes: list, labels: list | None, shapes: list, parts, sheets, middle, opts: PrintOptions, log=print,
                  mark=lambda part: None):
    """finish() for every shape of the model: the hull, then what comes off it. Each gets
    the details that lie on it, and its share of the triangles. labels: the paint colors of
    each, or None. middle: see voxelize. mark: told how much of it is done, 0 to 1. Returns (meshes, labels)."""
    lo, hi = _bounds(parts)
    model = panellines.Model(float(np.max(hi - lo)), middle)
    total, out, done = max(1, sum(len(m.faces) for m in meshes)), [], 0
    for i, (mesh, shape) in enumerate(zip(meshes, shapes)):
        own = sheets.only(shape.takes, shape.grid.pitch) if sheets is not None and len(shapes) > 1 else sheets
        some = replace(opts, max_faces=math.ceil(opts.max_faces * len(mesh.faces) / total))
        size = len(mesh.faces)      # finish() may change the mesh
        out.append(finish(mesh, labels[i] if labels else None, parts, own, shape.grid, some, model,
                          log if i == 0 else lambda *_: None, lambda part: mark((done + part * size) / total)))
        done += size
        mark(done / total)
    if len(out) > 1:
        log(f"  finished {len(out) - 1} item(s) the same way")
    return [m for m, _ in out], [c for _, c in out] if labels else None


def finish(mesh: trimesh.Trimesh, labels, parts, sheets, g: Grid, opts: PrintOptions, model: "panellines.Model", log=print,
           mark=lambda part: None):
    """The finer work on a meshed shape: cut the panel details into the surface, for resin
    settle it onto the model, and drop the triangles flat areas can do without. labels is
    the paint color per triangle, or None. Returns (mesh, labels); a closed mesh stays
    closed."""
    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    old, back = (v, f), None
    if g.old is not None:       # details are looked for on the surface before parts of it were thickened
        old, back = g.old, thicken.way_back(v, g.old, g.grown)
    detail = opts.voxel_mm if opts.material == "resin" else g.pitch
    resin = opts.material == "resin" and g.base is not None
    tol = max(TOLERANCE * detail, TOLERANCE_MM)
    drawn = None
    if g.base is not None and (resin or opts.panel_details):
        tri, part = g.own or (np.concatenate([np.asarray(m.triangles) for _, m in parts]),
                              np.repeat(np.arange(len(parts)), [len(m.faces) for _, m in parts]))
        width = opts.nozzle_mm
        source, size = None, width / 5
        if resin:
            size = 0.9 * detail
            source = finemesh.SurfaceDistance.around(tri, v, RESIN_DEEP_MM + RESIN_SKIN_MM + 0.1 + g.skin,
                                                     max(0.08, 1.6 * detail), near=6)
        if opts.panel_details:
            depth, flat = DETAIL_DEPTH * width, FLAT_DETAIL_DEPTH * width
            lines = LINE_DEPTH * width, FLAT_LINE_DEPTH * width
            if resin:
                depth, flat, lines = max(RESIN_LINE_DEPTH * width, RESIN_LINE_DEPTH_MM), 0.0, None
            kind = [m.metadata.get("kind", panellines.PAINTED) for _, m in parts]
            kind = np.array([panellines.GRILLE if k == panellines.BARE and m.metadata.get("grille") else k
                             for k, (_, m) in zip(kind, parts)])[part]
            plain = np.array([_on_a_rack(m) and _slim(m, SLIM * width) for _, m in parts])[part]
            drawn = relief.details(*old, tri, sheets, width, depth, g.skin, g.skin + 2.5 * g.pitch, source, flat, lines, kind, model, plain)
        thick, held = g.base.at(v)
        data = np.stack([thick, held.astype(float)], axis=1)
        if back is not None:
            data = np.hstack([data, back])
        parent = np.arange(len(f))

        def was(x, data):
            return x if back is None else x + data[:, 2:]

        def move(x, n, data):
            thick, loose = data[:, 0], 1 - data[:, 1]
            h = np.zeros(len(x))
            if source is not None:
                room = np.clip((thick - opts.min_feature_mm) / 2, 0, RESIN_DEEP_MM) * loose
                h -= finemesh.settle(x, n, source, RESIN_SKIN_MM, room)
            if drawn is not None:
                x = was(x, data)
                k = np.nonzero(drawn.near(x))[0]
                most = relief.MAX_SHARE * thick[k]
                if not resin:       # room for two lines of plastic between cuts from both sides
                    most = np.clip((thick[k] - LINES_LEFT * width) / 2, 0, most)
                h[k] += np.maximum(drawn.heights(x[k], n[k]), -most) * loose[k]
            return h
        if drawn is not None:
            mark(0.3 if resin else 0.5)
            log("  cutting in the panel details" + ("" if sheets is not None else " (modeled seams only)"))
            look = np.arange(len(f))
            while len(look):    # no line may slip between the vertices
                t = was(v, data)[f[look]]
                mid = t.mean(axis=1)
                size_of = np.linalg.norm(t - mid[:, None], axis=2).max(axis=1)
                wanted = np.zeros(len(f), bool)
                wanted[look[drawn.near(mid, size_of)]] = True
                cut = finemesh.split_edges(v, f, width / 2, wanted)
                if cut is None:
                    break
                v, f, p, pairs, kept = cut
                parent, data = parent[p], np.vstack([data, data[pairs].mean(axis=1)])
                look = np.arange(kept, len(f))
                look = look[np.linalg.norm(v[f[look]] - v[np.roll(f[look], 1, axis=1)], axis=2).max(axis=1) > width / 2]
        if source is not None or drawn is not None:
            v, f, p = finemesh.displace(v, f, data, move, size, 0.7 * tol, most=FINE_FACES)
            parent = parent[p]
        if labels is not None:
            labels = np.asarray(labels)[parent]
    before = len(f)
    try:
        v, f, labels = finemesh.reduce(v, f, tol, labels)
        while len(f) > opts.max_faces and tol < 0.2:
            tol *= 1.6
            v, f, labels = finemesh.reduce(v, f, tol, labels)
        log(f"  {before:,} -> {len(f):,} triangles, fewest on flat panels")
    except Exception as e:  # noqa: BLE001  the print is the same without it, the file larger
        log(f"  couldn't take out spare triangles ({e})")
    if labels is not None and not resin:
        v, f, labels = paintcut.ridge_lines(v, f, labels)
    out = trimesh.Trimesh(v, f, process=False)
    out.metadata.update(mesh.metadata)
    return out, labels


def _place_on_bed(mesh: trimesh.Trimesh, x_offset: float = 0.0) -> None:
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2 + x_offset, -(lo[1] + hi[1]) / 2, -lo[2]])


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:60].strip("_") or "part"


def write_bodies(bodies: list[tuple[str, trimesh.Trimesh]], out: Path, fmt: str) -> list[str]:
    """One file holding every body (3MF objects / OBJ groups), or one file per body (STL/PLY)."""
    if len(bodies) == 1:
        bodies[0][1].export(out, file_type=fmt)
        return [str(out)]
    if fmt in ("3mf", "obj"):
        scene = trimesh.Scene()
        for i, (n, m) in enumerate(bodies):
            scene.add_geometry(m, node_name=f"{i:03d}_{n}"[:60], geom_name=f"{i:03d}_{n}"[:60])
        scene.export(out, file_type=fmt)
        return [str(out)]
    folder = out.with_suffix("")
    folder.mkdir(exist_ok=True)
    files = []
    for i, (n, m) in enumerate(bodies):
        p = folder / f"{i:03d}_{_safe(n)}.{fmt}"
        m.export(p, file_type=fmt)
        files.append(str(p))
    return files


def _steps(opts: PrintOptions, painted: bool) -> dict[str, float]:
    """The steps of an export and how long each takes next to the others (timed on fighters)."""
    if opts.mode != "solid":
        return {"load": 5, "thicken": 16, "write": 6}
    resin = opts.material == "resin"
    return {"load": 3, "shape": 8, "surface": 14 if resin else 11, "paint": 52 if painted else 0,
            "details": 130 if resin else 56 if opts.panel_details else 10, "write": 3}


def prepare(glb: Path, out: Path, opts: PrintOptions, log=print, along: progress.Progress | None = None) -> dict:
    """Turn a model into printable files. along: kept up to date with how far this is."""
    glb, out = Path(glb), Path(out)
    fmt = opts.format.lower()
    if fmt not in PRINT_FORMATS:
        raise ValueError(f"format must be one of {', '.join(PRINT_FORMATS)}")
    if opts.mode not in ("solid", "parts"):
        raise ValueError("mode must be solid or parts")
    if opts.stand_shape not in ("round", "rect"):
        raise ValueError("stand_shape must be round or rect")
    if opts.stand not in ("none", "peg", "attached"):
        raise ValueError("stand must be none, peg or attached")
    if opts.material not in MATERIALS:
        raise ValueError("material must be filament or resin")
    if opts.pieces not in split.MODES:
        raise ValueError("pieces must be one, turrets, guns or kit")
    if opts.print_pose not in split.POSES:
        raise ValueError("print_pose must be one of " + ", ".join(split.POSES))
    in_pieces = split.wanted(opts) and opts.mode == "solid" and not opts.figure
    if in_pieces and opts.stand == "attached":
        log("  a model in pieces gets a separate stand: an attached one couldn't be taken apart")
        opts = replace(opts, stand="peg")
    out = out.with_suffix("." + fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    min_mm = opts.min_feature_mm
    along = along or progress.Progress()
    along.plan(_steps(opts, opts.paint_colors > 0 and fmt == "3mf"))

    along.step("load")
    parts = load_parts(glb, opts.exclude_nodes, opts.mount_kinds)
    log(f"  {len(parts)} parts loaded")
    sheets = relief.load(glb, opts.exclude_nodes) if opts.panel_details and opts.mode == "solid" else None
    real = real_size(parts)
    scale, move = _orient_and_scale(parts, opts.size_mm, opts.tilt_deg, opts.scale, opts.roll_deg,
                                    not opts.figure, sheets)
    # the left and right side of a model file meet at x = 0
    middle = move[:3, 3], move[:3, 0] / np.linalg.norm(move[:3, 0])
    if opts.scale > 0:  # stand and peg sizes follow the printed size
        lo, hi = _bounds(parts)
        opts = replace(opts, size_mm=float(np.max(hi - lo)))
        log(f"  1:{round(opts.scale, 1):g} makes the longest side {opts.size_mm:.0f} mm")
    opts = _scale_on_plate(opts, scale)
    parts = apply_overrides(parts, opts, log)
    if in_pieces:
        split.take_engines(parts, opts)
    report = {"source": str(glb), "mode": opts.mode, "material": opts.material, "scale": _scale_text(scale),
              "real_m": [round(x, 2) for x in real], "longest_mm": round(opts.size_mm, 1),
              "min_feature_mm": round(min_mm, 2), "stand": opts.stand}

    if opts.mode == "solid":
        # a resin printer prints a thin fin as it is
        flat = opts.thicken and min_mm > 0 and opts.material != "resin"
        along.step("shape")
        g = voxelize(parts, replace(opts, voxel_mm=_grid_pitch(parts, opts)), extra_mm=min_mm / 2 if flat else 0.0, log=log, middle=middle)
        report["voxel_mm"] = round(opts.voxel_mm if opts.material == "resin" else g.pitch, 3)
        drawn = g.v.copy() if in_pieces else None
        if opts.thicken and min_mm > 0:
            report.update(thicken_thin_features(g, min_mm, log))
        report["joined"] = connect_pieces(g, min_mm, max(JOIN_GAP_MM, JOIN_GAP_SHARE * opts.size_mm), log)
        report["loose_removed"] = drop_loose_bits(g, log)
        plan, shapes = None, [split.Shape(g)]
        if in_pieces:
            g.added = np.packbits(g.v & ~drawn, axis=2)
            del drawn
            plan = split.plan_items(g, parts, opts, _file_turn(opts), log)
            shapes = split.shapes(plan, g)
            g = shapes[0].grid          # the hull: the post goes into it, not into a turret that comes off
        spec = plan_stand(g, opts, log, _shown_spots(parts, opts, move), _soles(g, parts)) if opts.stand != "none" else None
        tower = bambu.TOWER_MM if opts.paint_colors > 1 and fmt == "3mf" else 0.0
        if plan:
            split.add_cuts(plan, g, [(x, y, z, spec.post_r, spec.reach) for x, y, z, _ in all_posts(spec)]
                           if spec else [], tower, log)
        if spec is not None:
            report["posts"] = len(all_posts(spec))
            report["balance_mm"] = None if spec.balance is None else round(spec.balance, 1)
        stand_h = opts.stand_height_mm
        if spec and opts.figure:
            stand_h = _figure_height(opts)
        if opts.hollow_mm > 0:
            # a resin surface settles closer to the model than the grid puts it: leave that much more
            closer = max(SKIN_MM, 0.9 * g.pitch) - RESIN_SKIN_MM if opts.material == "resin" else 0.0
            for shape in shapes:
                keep = split.solid_around_pins(plan, shape.grid, opts.hollow_mm) if plan else None
                if shape.grid is g and spec and opts.stand == "peg":
                    socket = socket_reinforcement(g, spec, opts.hollow_mm)
                    keep = socket if keep is None else keep | socket
                hollow(shape.grid, opts.hollow_mm + closer, keep)
            log(f"  hollowed with {opts.hollow_mm:g} mm walls (add drain holes in your resin slicer)")
        if spec and opts.stand == "peg":
            cut_socket(g, spec)
        meshes = []
        along.step("surface")
        for shape in shapes:
            split.go_past_the_cut(shape)
            whole = shape.joint is None
            meshes.append(shape.grid.to_mesh(opts.smooth, parts, log if whole else lambda *_: None,
                                             None if len(shapes) == 1 else shape,
                                             thicken.Least(min_mm, opts.nozzle_mm) if flat else None))
        report["thickened"] = report.get("thickened", 0) + sum(shape.grid.thickened for shape in shapes)
        if len(meshes) > 1:
            log(f"  shaped {len(meshes) - 1} item(s) on their own")
        share = min(1.0, opts.max_faces / max(1, sum(len(m.faces) for m in meshes)))
        meshes = [drop_small_shells(decimate(m, int(share * len(m.faces)) if share < 1 else opts.max_faces, log), log) for m in meshes]
        mesh = meshes[0]
        bodies = [("model", mesh)]
        if spec and opts.stand == "peg":
            bodies.append(("stand", make_stand_mesh(spec, stand_h, peg=True)))
        painted = labels = None
        face_paint = {}
        # before laying the bodies out: the model still sits where the original parts are
        if opts.paint_colors > 0 and fmt == "3mf":
            along.step("paint")
            meshes, labels, hexes = paint_meshes([(m, None if len(shapes) == 1 else shape.takes) for m, shape in zip(meshes, shapes)],
                                                 figureprint.prepare(parts, opts.nozzle_mm, log, opts.paint_detail_mm) if opts.figure else parts,
                                                 opts.paint_colors, log, opts.paint_detail_mm, opts.nozzle_mm, middle, report)
        meshes, labels = finish_shapes(meshes, labels, shapes, parts, sheets, middle, opts, log, partial(along.step, "details"))
        along.step("write")
        mesh = meshes[0]
        if spec and spec.feet:
            mesh, source = fill_soles(mesh, spec, log)
            if labels is not None:
                labels[0] = np.asarray(labels[0])[source]
        bodies[0] = ("model", mesh)
        if labels is not None:
            painted = (labels, hexes)
            face_paint["model"] = labels[0]
            if spec:
                colors, part_slot = stand_filaments(opts, painted[1])
                painted = (painted[0], colors)
                lookup = np.array([part_slot[k] for k in range(len(STAND_PARTS))], np.int32)
                if len(bodies) > 1:
                    face_paint["stand"] = lookup[bodies[1][1].metadata["stand_parts"]]
        if plan:
            pieces = split.cut_pieces(plan, shapes, meshes, painted[0] if painted else None)
            report.update(_write_pieces(plan, pieces, bodies[1:], face_paint, painted[1] if painted else [], out, fmt, tower, opts, log))
            corners = np.vstack([p.mesh.bounds for p in pieces])
            report["size_mm"] = [round(x, 1) for x in np.ptp(corners, axis=0)]
            if painted:
                report["color_names"] = [closest_filament(c) for c in painted[1]]
            log(f"  wrote {report['files'][0]}" + (f" (+{len(report['files']) - 1} more)" if len(report["files"]) > 1 else ""))
            return report
        if spec and opts.stand == "attached":
            if spec.feet:       # a tip too fine to print may have been the lowest
                spec.top_z = max(spec.top_z, float(mesh.bounds[0][2]))
            mesh, part, source = join_stand(mesh, spec, stand_h, log)
            bodies[0] = ("model", mesh)
            if painted:
                face_paint["model"] = np.where(part < 0, np.asarray(face_paint["model"])[source], lookup[part])
        _layout(bodies)
        if painted:
            files = [str(write_bambu_3mf(out, bodies, face_paint, painted[1], out.stem))]
            report["colors"] = painted[1]
            report["color_names"] = [closest_filament(c) for c in painted[1]]
        else:
            files = write_bodies(bodies, out, fmt)
        report.update(files=files, bodies=len(bodies),
                      triangles=sum(len(m.faces) for _, m in bodies),
                      watertight=all(m.is_watertight for _, m in bodies),
                      volume_cm3=round(sum(abs(m.volume) for _, m in bodies) / 1000, 2),
                      size_mm=[round(x, 1) for x in mesh.extents])
    else:
        meshes = []
        thickened = 0
        for i, (n, m) in enumerate(parts):
            along.step("thicken", i / len(parts))
            m = repair(m)
            if opts.thicken and min_mm > 0 and (opts.part_overrides.get(n) or {}).get("action", "auto") == "auto":
                if any(d["name"] == n and d["too_thin"] for d in slender_parts([(n, m)], min_mm)):
                    thickened += thicken_part(m, min_mm) > 1
            meshes.append((n, m))
        if thickened:
            log(f"  thickened {thickened} slender parts to {min_mm:g} mm")
        along.step("write")
        combined = trimesh.util.concatenate([m for _, m in meshes])
        lo, hi = combined.bounds
        offset = [-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]]
        for _, m in meshes:
            m.apply_translation(offset)
        if opts.stand != "none":
            spec = StandSpec(0.0, 0.0, 0.0, float(np.clip(opts.size_mm * 0.03, 3, 8)), 0, 0,
                             float(np.clip(0.3 * max(hi[0] - lo[0], hi[1] - lo[1]), 25, 90)))
            spec.feet = opts.figure     # stands on the base: no post
            stand = make_stand_mesh(spec, opts.stand_height_mm, peg=False)
            if opts.stand_shape == "rect":
                _plan_rect(spec, hi[0] - lo[0], hi[1] - lo[1], opts.stand_text, opts.stand_text2, opts.stand_logo,
                           nozzle_mm=opts.nozzle_mm)
                stand = make_stand_mesh(spec, opts.stand_height_mm, peg=False)
            stand.apply_translation([(hi[0] - lo[0]) / 2 + (spec.base_w / 2 if spec.shape == "rect" else spec.base_r) + 10, 0, 0])
            meshes.append(("stand", stand))
            log("  stand added as its own part (flat top: glue the model on)")
        report.update(files=write_bodies(meshes, out, fmt), bodies=len(meshes), thickened=thickened,
                      watertight_bodies=sum(m.is_watertight for _, m in meshes),
                      triangles=sum(len(m.faces) for _, m in meshes),
                      size_mm=[round(x, 1) for x in combined.extents])
    log(f"  wrote {report['files'][0]}" + (f" (+{len(report['files']) - 1} more)" if len(report["files"]) > 1 else ""))
    return report


def _file_turn(opts: PrintOptions) -> np.ndarray:
    """The model file's directions to the level, display-ready ship's (rotation only)."""
    return (Y_UP_TO_Z_UP if opts.figure else NOSE_RIGHT @ Y_UP_TO_Z_UP)[:3, :3]


def _write_pieces(plan, pieces: list, stand: list[tuple], face_paint: dict, colors: list[str], out: Path, fmt: str, tower: float,
                  opts: PrintOptions, log=print) -> dict:
    """Lay the model's pieces, their pins and the stand on plates and write them: a Bambu
    Studio project (3MF, when Bambu Studio's settings for the printer are on this PC), else
    one 3MF per plate, or one file per piece for the other formats."""
    pieces = pieces + split.pin_pieces(plan)
    for name, m in stand:
        pieces.append(split.Piece("Stand", "stand", m, face_paint.get(name), np.eye(3)))
    bed = (opts.bed_w_mm, opts.bed_d_mm, opts.bed_h_mm)
    plates = split.lay_out(pieces, bed, tower, log)
    report = {"pieces": len({p.group or p.name for p in pieces if p.kind in ("hull", "item")}),
              "plates": [p["name"] for p in plates], "pins": split.pin_list(plan, pieces),
              "kept_on": [f"{label}: {why}" for label, why in plan.kept],
              "too_big": [p["name"] for p in plates if not p["fits"]],
              "bodies": len(pieces), "colors": colors,
              "triangles": sum(len(p.mesh.faces) for p in pieces),
              "watertight": all(p.mesh.is_watertight for p in pieces),
              "volume_cm3": round(sum(abs(p.mesh.volume) for p in pieces) / 1000, 2)}
    for p in plates:
        if p["name"].startswith("Hull ") or p["name"] == "Hull":
            log(f"  {p['name']}: {' x '.join(f'{v:.0f}' for v in _extent(p['items']))} mm")
    for line in report["pins"]:
        log(f"  to assemble: {line}")
    if fmt == "3mf":
        settings = None
        profiles = bambu.Profiles.installed() if opts.printer else None
        if profiles:
            settings = bambu.project_settings(profiles, opts.printer, colors or ["#808080"], opts.nozzle_mm)
        if settings:
            sheets = [{"name": bambu.safe_plate_name(p["name"]), "tower": p["tower"] if tower else None,
                       # a short pin would get support around it, and marks where it has to fit
                       "items": [(q.name, m, q.paint, 1, {"enable_support": 0} if q.kind == "pin" else {}) for q, m in p["items"]]}
                      for p in plates]
            report["files"] = [str(bambu.write_project(out, sheets, settings, out.stem))]
            report["project"] = opts.printer
            return report
        if opts.printer:
            log(f"  no Bambu Studio settings for the {opts.printer} on this PC: writing one 3MF per plate")
        folder = _fresh_folder(out)
        report["files"] = []
        for i, p in enumerate(plates, start=1):
            f = folder / f"{i:02d}_{_safe(p['name'])}.3mf"
            named = [(f"{n:02d} {q.name}", m, q.paint) for n, (q, m) in enumerate(p["items"], start=1)]
            write_bambu_3mf(f, [(n, m) for n, m, _ in named], {n: c for n, _, c in named if c is not None},
                            colors, f"{out.stem} {p['name']}")
            report["files"].append(str(f))
        return report
    folder = _fresh_folder(out)
    report["files"], n = [], 0
    for p in plates:
        for q, m in p["items"]:
            n += 1
            f = folder / f"{n:02d}_{_safe(q.name)}.{fmt}"
            m.export(f, file_type=fmt)
            report["files"].append(str(f))
    return report


def _extent(items) -> np.ndarray:
    lo = np.min([m.bounds[0] for _, m in items], axis=0)
    return np.max([m.bounds[1] for _, m in items], axis=0) - lo


def _fresh_folder(out: Path) -> Path:
    """The folder for an export of several files, without the last export's pieces."""
    folder = out.with_suffix("")
    folder.mkdir(exist_ok=True)
    for old in folder.iterdir():
        if re.fullmatch(r"\d{2,3}_.*\.(3mf|stl|obj|ply)", old.name):
            old.unlink()
    return folder


def _layout(bodies) -> None:
    """Model centered on the bed, extra bodies (the stand) beside it on +X."""
    _place_on_bed(bodies[0][1])
    x = bodies[0][1].bounds[1][0]
    for _, m in bodies[1:]:
        w = m.extents[0]
        _place_on_bed(m, x + 10 + w / 2)
        x += 10 + w
