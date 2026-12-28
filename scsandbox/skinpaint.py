"""Skin, eyes and eyebrows of character figures, from the game's own materials.

The game has one body per sex and many heads. A head's material names its skin tone
(FinalSkinTone), and the skin shader recolors any skin texture to it: that is how one body
goes with every head. The same formula is used here, so the two meet at the neck without
an edge. Eyes and eyebrows are meshes of their own beside the head's.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import models, tools, wearpaint
from .installs import Install
from .rig import same_spots

HEADS = "Objects/Characters/Human/heads"
# Eyebrows of the game's default man and woman, for the heads that come without any (the
# game picks theirs in the character customizer), and the head those were made on. All
# heads are the same mesh in different shapes, so the brows move along with its surface.
BROWS = {"male": (f"{HEADS}/shared/brows/male/npc/m_brows_002/m_brows_002.skin",
                  f"{HEADS}/male/pu/protos_human_male_face_t1_pu/protos_human_male_face_t1_pu_head.skin"),
         "female": (f"{HEADS}/shared/brows/female/npc/f_brows_001/f_brows_001.skin",
                    f"{HEADS}/female/pu/protos_human_female_face_t1_pu/protos_human_female_face_t1_pu_head.skin")}
# the eyelashes all of the game's people wear, made on the same heads
LASHES = {"male": f"{HEADS}/shared/lashes/male/shared/m_lashes_01.skin",
          "female": f"{HEADS}/shared/lashes/female/shared/f_lashes_01.skin"}
LASH_MATERIAL = f"{HEADS}/shared/lashes/male/shared/lashes_01_01.mtl"
EYES = {b: BROWS[b][1].replace("_head.skin", "_eyes_material.mtl") for b in BROWS}   # for heads with no eye material
HEAD_MASK = f"{HEADS}/shared/head/textures/head_mask.tif"
TEXTURE_PX = 1024
LUMA = np.array([0.2126, 0.7152, 0.0722])
# where the head's texture has the mouth and the eyebrows (center, radius; the same on all heads)
MOUTH = ((0.5, 0.597), (0.075, 0.045))
BROW = (((0.42, 0.285), (0.075, 0.045)), ((0.58, 0.285), (0.075, 0.045)))
# plain skin on it: the forehead and both cheeks (x from, to, y from, to)
FACE = ((0.36, 0.64, 0.13, 0.24), (0.34, 0.42, 0.42, 0.54), (0.58, 0.66, 0.42, 0.54))
IRIS_UV = 0.23      # radius of the iris in the eye's texture
CUTOFF = 0.35       # hair is drawn where its opacity image is at least this


def linear(srgb) -> np.ndarray:
    a = np.asarray(srgb, np.float32)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb(lin) -> np.ndarray:
    a = np.clip(np.asarray(lin, np.float32), 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


# --- the game's material files ---------------------------------------------------

def read_materials(xml: str) -> list[dict]:
    """The materials of a .mtl file, in the order the mesh counts them."""
    root = ET.fromstring(xml)
    subs = root.find("SubMaterials")
    out = []
    for m in (list(subs) if subs is not None else [root]):
        p = m.find("PublicParams")
        out.append({
            "name": m.get("Name") or "", "shader": (m.get("Shader") or "").lower(),
            "flags": {f for f in (m.get("StringGenMask") or "").upper().split("%") if f},
            "diffuse": wearpaint._floats(m.get("Diffuse"), 3) or [1.0, 1.0, 1.0],
            "specular": wearpaint._floats(m.get("Specular"), 3) or [0.04, 0.04, 0.04],
            "params": dict(p.attrib) if p is not None else {},
            "textures": {t.get("Map"): t.get("File") for t in m.findall("Textures/Texture")
                         if t.get("Map") and t.get("File") and not t.get("File").startswith("$")},
            "layers": [dict(la.attrib) for la in m.findall("MatLayers/Layer")]})
    return out


def _is_skin(mat: dict) -> bool:
    return mat["shader"] == "humanskin_v2" and "TexSlot1" in mat["textures"]


def tone(mat: dict) -> list[float] | None:
    """The skin tone a skin material asks for, or None when it shows its texture as it is."""
    return wearpaint._floats(mat["params"].get("FinalSkinTone"), 3) if "TONE_ADJUSTMENT" in mat["flags"] else None


def tone_skin(color: np.ndarray, mask: np.ndarray | None, source, final, detail: float) -> np.ndarray:
    """A skin texture (H x W x 3, linear) recolored from its average color to a skin tone,
    as the game's skin shader does it. The mask's red says where, its green how much of the
    texture's detail stays: none at the neck, where head and body meet."""
    source, final = np.asarray(source, np.float32), np.asarray(final, np.float32)
    lighter = float(LUMA @ (final - source))
    strength = 1.0 + min(2.0 * -lighter, 1.0) if lighter < 0 else 1.0 / (1.0 + min(lighter, 1.0))
    away = np.abs(color - source).max(axis=2)
    power = detail + (min(1.0, detail) - detail) * np.clip(4.0 * away, 0.0, 1.0)
    power = power * strength * (1.0 if mask is None else mask[..., 1])
    ratio = np.maximum(color, 0.0) / np.maximum(source, 1e-4)
    even = min(4.0 * abs(float(source[1] - final[1])), 1.0)
    mix = 0.7 * ratio[..., 1] + 0.3 * ratio[..., 2]
    ratio = np.stack([ratio[..., 0], ratio[..., 1] + (mix - ratio[..., 1]) * even,
                      ratio[..., 2] + (mix - ratio[..., 2]) * even], axis=2)
    toned = np.clip(final * ratio ** power[..., None], 0.0, 1.0)
    where = 1.0 if mask is None else mask[..., :1]
    return color + (toned - color) * where


def face_tone(image: np.ndarray) -> list[float]:
    """The color of the plain skin on a head's finished texture."""
    h, w = image.shape[:2]
    spots = [image[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].reshape(-1, 3) for x0, x1, y0, y1 in FACE]
    return [float(v) for v in np.median(np.concatenate(spots), axis=0)]


def join_neck(image: np.ndarray, mask: np.ndarray, was, now) -> np.ndarray:
    """A head's finished texture with its neck, which is all one tone, in another tone. The
    mask's green fades from face to neck."""
    neck = (1.0 - mask[..., 1:2]) * mask[..., :1]
    return np.clip(image * (1.0 + neck * (np.asarray(now, np.float32) / np.maximum(was, 1e-4) - 1.0)), 0.0, 1.0)


def eye_color(rgba: np.ndarray, iris) -> np.ndarray:
    """An eye texture (H x W x 4, linear with its iris mask in alpha) with its iris color."""
    white = (1.0 - rgba[..., 3:]) ** 8
    tinted = np.clip(rgba[..., :3] * (2.0 * np.asarray(iris, np.float32)), 0.0, 1.0)
    return tinted + (rgba[..., :3] - tinted) * white


# --- parts -------------------------------------------------------------------------

def _inside(uv: np.ndarray, spot) -> np.ndarray:
    (x, y), (rx, ry) = spot
    return ((uv[:, 0] - x) / rx) ** 2 + ((uv[:, 1] - y) / ry) ** 2 < 1.0


def _look_up(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return image[np.floor((uv[:, 1] % 1.0) * h).astype(int) % h, np.floor((uv[:, 0] % 1.0) * w).astype(int) % w]


def head_regions(image: np.ndarray, uv: np.ndarray) -> dict[str, np.ndarray]:
    """Which triangles of a head (by the uv of their middles, v down the image) are lips,
    painted-on eyebrows and skin, going by the texture there. A print has one color for each."""
    c = _look_up(image, uv)
    skin = np.median(c, axis=0)
    red = c[:, 0] / np.maximum(c[:, 1] + c[:, 2], 1e-4)
    usual = skin[0] / max(float(skin[1] + skin[2]), 1e-4)
    mouth = _inside(uv, MOUTH)
    lips = mouth & (red > usual * 1.12)
    brows = np.any([_inside(uv, b) for b in BROW], axis=0) & (c @ LUMA < 0.35 * float(skin @ LUMA))
    return {"lips": lips, "brows": brows & ~lips, "skin": ~lips & ~brows}


def lip_color(skin, lips) -> np.ndarray:
    """The lips' color in a print: closer to the skin than they are, so that where no
    filament suits them they take the skin's, and not a gray that is no farther off."""
    return np.asarray(skin, float) + 0.4 * (np.asarray(lips, float) - np.asarray(skin, float))


def eye_regions(uv: np.ndarray) -> dict[str, np.ndarray]:
    iris = np.linalg.norm(uv - 0.5, axis=1) < IRIS_UV
    return {"iris": iris, "white": ~iris}


def follow_shape(points: np.ndarray, made_on: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Points made for one head moved to another shape of the same mesh: each goes along
    with the head's surface around it."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(made_on).query(points, k=8)
    w = 1.0 / np.maximum(d, 1e-5)
    w /= w.sum(axis=1, keepdims=True)
    return points + ((shape - made_on)[i] * w[..., None]).sum(axis=1)


class Looks:
    """The textures of a figure's painted parts. trimesh drops what the print needs to know
    about them, so they are put into the finished file by material name."""

    def __init__(self):
        self.by_name: dict[str, dict] = {}
        self.images: dict[str, tuple[bytes, str]] = {}
        self.kept: dict[str, str] = {}

    def add(self, name: str, image: str | None = None, color=None, mask: bool = False) -> str:
        """A material for a part: an image of self.images, the one color (linear) a print
        gives it, and whether the image's alpha cuts it out."""
        name = f"{name}_{len(self.by_name)}"
        self.by_name[name] = {"image": image, "color": color, "mask": mask, "print": color is not None}
        return name

    def picture(self, key: str, color: np.ndarray, alpha: np.ndarray | None = None) -> str:
        """Keep an image (linear color, H x W x 3); a JPEG unless it has alpha."""
        from PIL import Image
        a = (srgb(color) * 255).round().astype(np.uint8)
        buf = io.BytesIO()
        if alpha is None:
            Image.fromarray(a, "RGB").save(buf, "JPEG", quality=92)
        else:
            Image.fromarray(np.dstack([a, (np.clip(alpha, 0, 1) * 255).round().astype(np.uint8)]), "RGBA").save(buf, "PNG")
        self.images[key] = (buf.getvalue(), "image/png" if alpha is not None else "image/jpeg")
        return key

    def ready(self, part) -> None:
        """Take the images off a worn part, noting in its metadata what keep() needs."""
        from .paints import PATTERN_TONE
        mat = getattr(part.visual, "material", None)
        image = getattr(mat, "baseColorTexture", None)
        note = getattr(image, "info", None) or {}
        if PATTERN_TONE not in note:
            return
        color = part.metadata.get("tone") or [float(v) for v in note[PATTERN_TONE].split()] or None
        shine = getattr(mat, "metallicRoughnessTexture", None)
        part.metadata["look"] = self._once(image, note), color, None if shine is None else self._once(shine, {})
        mat = mat.copy()
        mat.baseColorTexture = mat.metallicRoughnessTexture = None
        part.visual.material = mat

    def keep(self, part) -> None:
        """Hold on to the decals of a worn part that is ready()."""
        look = part.metadata.pop("look", None)
        if look is None:
            return
        image, color, shine = look
        mat = part.visual.material.copy()
        mat.name = self.add(mat.name or "worn", image, color)
        if shine is not None:
            self.by_name[mat.name]["shine"] = shine
        part.visual.material = mat

    def _once(self, image, note: dict) -> str:
        """The key of a PIL image in self.images, written the first time: parts that share
        one each bring a copy."""
        note = {k: v for k, v in note.items() if isinstance(v, str)}
        seen = hashlib.md5(image.tobytes() + repr((image.size, image.mode, image.getpalette(), sorted(note.items()))).encode()).hexdigest()
        if seen not in self.kept:
            data = wearpaint.noted_png(image, note)
            self.kept[seen] = hashlib.md5(data).hexdigest()
            self.images[self.kept[seen]] = (data, "image/png")
        return self.kept[seen]

    def write(self, glb: Path) -> None:
        """Give the materials of a finished figure their textures and print colors."""
        from .paints import _add_texture
        if not self.by_name:
            return
        doc, bin_, version = models._read_glb(glb)
        made: dict[str, int] = {}
        for m in doc.get("materials") or []:
            look = self.by_name.get(m.get("name") or "")
            if not look or not look["image"]:
                continue
            for slot, key in (("baseColorTexture", look["image"]), ("metallicRoughnessTexture", look.get("shine"))):
                if key and key not in made:
                    data, mime = self.images[key]
                    bin_, made[key] = _add_texture(doc, bin_, data)
                    doc["images"][-1]["mimeType"] = mime
                if key:
                    m.setdefault("pbrMetallicRoughness", {})[slot] = {"index": made[key]}
            if look["color"] is not None:
                m.setdefault("extras", {})[wearpaint.SHOWN] = [round(float(v), 5) for v in look["color"]]
            if look["mask"]:
                m.update(alphaMode="MASK", alphaCutoff=CUTOFF, doubleSided=True)
            elif look["print"]:
                m.setdefault("extras", {})[models.TONE] = {"": [round(float(v), 5) for v in look["color"]]}
        models._write_glb(glb, doc, wearpaint.compact(doc, bin_), version)


def _material(name: str, color=(1.0, 1.0, 1.0), metal: bool = False, rough: float = 0.6):
    import trimesh
    return trimesh.visual.material.PBRMaterial(name=name, baseColorFactor=[*[float(v) for v in color], 1.0],
                                               metallicFactor=1.0 if metal else 0.0, roughnessFactor=rough)


def _split(part, regions: dict[str, np.ndarray]) -> dict[str, object]:
    """The part's triangles of each region as meshes of their own (its points unchanged)."""
    import trimesh
    out = {}
    for name, faces in regions.items():
        if faces.any():
            used, f = np.unique(part.faces[faces], return_inverse=True)
            out[name] = trimesh.Trimesh(part.vertices[used], f.reshape(-1, 3), process=False,
                                        visual=trimesh.visual.TextureVisuals(uv=np.asarray(part.visual.uv)[used]))
            set_normals(out[name], part.vertex_normals[used])
    return out


def set_normals(mesh, normals: np.ndarray) -> None:
    """Vertex normals that last: trimesh drops any set before it has first looked at the mesh."""
    mesh.triangles
    mesh.vertex_normals = normals


def _areas(part) -> np.ndarray:
    return np.maximum(part.area_faces, 1e-12)


class Painter:
    """Reads the materials of a figure's skin parts and paints their meshes."""

    def __init__(self, install: Install, settings: dict, log=print):
        self.install, self.settings, self.log = install, settings, log
        self.looks = Looks()
        self.tone: list[float] | None = None       # the head's, which the body takes on
        self._shown: dict[str, np.ndarray] = {}     # finished textures of the body
        self._means = wearpaint._means_loader(install, settings, log)

    # -- files
    def files(self, folder: str) -> dict[str, str]:
        """{lower-case name: path} of the meshes and materials in a game folder."""
        cache = models.models_dir(self.install) / "skins" / "folders.json"
        try:
            known = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        key = folder.lower()
        if key not in known:
            listing = tools.run(self.settings, "list_files", self.install, filter=f"Data/{folder}/*")
            paths = [line.split("\t")[0].strip().replace("\\", "/") for line in listing.splitlines()]
            known[key] = {p.rsplit("/", 1)[-1].lower(): p.removeprefix("Data/") for p in paths if p.lower().endswith((".skin", ".mtl"))}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(known), encoding="utf-8")
        return known[key]

    def fetch(self, head: str | None, body: str, body_skin: str) -> None:
        """Get all the material files of a head and a body from the archive in one go."""
        root = models.models_dir(self.install) / "masks" / "layers"
        single = [body_skin.removesuffix(".skin") + ".mtl"] + ([EYES[body], LASH_MATERIAL, BROWS[body][0].removesuffix(".skin") + ".mtl"] if head else [])
        want = [tools.any_case(p) for p in single if models._find_case_insensitive(root, "Data/" + p) is None]
        if head and models._find_case_insensitive(root, "Data/" + head.rsplit("/", 1)[0]) is None:
            want.append(tools.any_case(head.rsplit("/", 1)[0]) + r"[\\/][^\\/]*\.mtl")
        if models._find_case_insensitive(root, "Data/Materials/Layers") is None:
            want.append(r"materials.layers.*\.mtl")
        if len(want) > 1:
            try:
                tools.run(self.settings, "extract_xml", self.install, out=str(root), regex=f"(?i)(?:{'|'.join(want)})$")
            except tools.ToolError:
                pass        # each is asked for again where it's needed

    def texture_jobs(self, pieces: list, head: str | None, body: str) -> list:
        """What gets the textures the skin of a figure needs, one call each. pieces: [(label, mesh)]."""
        mats, paths = [], []
        for label, skin in pieces:
            if label == "head":
                mats += [m for m in (self.head_material(head),) if m]
            elif label == "eyes":
                stem = Path(head).stem.lower().removesuffix("_head")
                paths.append(self.files(head.rsplit("/", 1)[0]).get(f"{stem}_eyes_material.mtl") or EYES[body])
            elif label in ("body", "eyebrows"):
                paths.append(skin.removesuffix(".skin") + ".mtl")
            elif label == "eyelashes":
                paths.append(LASH_MATERIAL)
        root = models.models_dir(self.install) / "masks" / "layers"
        for path in paths:
            src = models._find_case_insensitive(root, "Data/" + path)
            mats += read_materials(src.read_text(encoding="utf-8", errors="replace")) if src else []
        own, layered = {HEAD_MASK} if head else set(), set()
        for m in mats:
            slots = (("TexSlot1", "TexSlot7") if _is_skin(m) else ("TexSlot1",) if m["shader"] in ("eye", "hairpbr")
                     else ("TexSlot12",) if m["layers"] else ())
            own |= {m["textures"][s] for s in slots if s in m["textures"]}
            for la in m["layers"]:
                if la.get("Name") in wearpaint.LAYERS:
                    layered |= set(wearpaint.layer_files(self.install, la.get("Path") or "", la.get("Submtl") or ""))
        return ([lambda p=p: self.texture(p) for p in sorted(own)]
                + [lambda p=p: wearpaint._texture_file(self.install, self.settings, p) for p in sorted(layered)])

    def materials(self, path: str) -> list[dict]:
        root = models.models_dir(self.install) / "masks" / "layers"
        src = models._find_case_insensitive(root, "Data/" + path) if root.is_dir() else None
        if src is None:
            tools.run(self.settings, "extract_xml", self.install, out=str(root),
                      regex="(?i)" + r"[\\/]".join(re.escape(s) for s in path.split("/")) + "$")
            src = models._find_case_insensitive(root, "Data/" + path)
        if src is None:
            raise tools.ToolError(f"no material {path}")
        return read_materials(src.read_text(encoding="utf-8", errors="replace"))

    def texture(self, path: str) -> np.ndarray:
        """A game texture as H x W x 4 in 0..1, no larger than the viewer needs."""
        from PIL import Image
        rel = path.replace("\\", "/").removeprefix("Data/").rsplit(".", 1)[0] + ".dds"
        png = models.models_dir(self.install) / "masks" / (models._safe(rel[-110:]) + f".{TEXTURE_PX}.png")
        if not png.is_file():
            png.parent.mkdir(parents=True, exist_ok=True)
            tmp = png.with_name(png.stem + ".part.png")
            tools.run(self.settings, "decode_dds", self.install, input="Data\\" + rel.replace("/", "\\"), out=str(tmp))
            im = Image.open(tmp).convert("RGBA")
            if max(im.size) > TEXTURE_PX:
                # each channel by itself: alpha isn't always opacity here
                size = tuple(max(1, round(v * TEXTURE_PX / max(im.size))) for v in im.size)
                im = Image.merge("RGBA", [c.resize(size, Image.BOX) for c in im.split()])
            im.save(png)
            tmp.unlink(missing_ok=True)
        return np.asarray(Image.open(png), np.float32) / 255.0

    # -- which files belong to a head
    def head_material(self, head: str) -> dict | None:
        """The skin material of a head: the one named after it, else any for a head beside it."""
        folder, stem = head.rsplit("/", 1)[0], Path(head).stem.lower()
        found = self.files(folder)
        names = [n for n in (f"{stem}_material.mtl",) if n in found]
        names += sorted(n for n in found if n.endswith("_material.mtl") and n not in names)
        for n in names:
            for m in self.materials(found[n]):
                if _is_skin(m) and "head" in m["textures"]["TexSlot1"].rsplit("/", 1)[-1].lower():
                    return m
        return None

    def extras(self, head: str, body: str) -> list[tuple[str, str]]:
        """[(label, mesh)] to load beside a head: its eyes, eyebrows and eyelashes."""
        folder, stem = head.rsplit("/", 1)[0], Path(head).stem.lower().removesuffix("_head")
        try:
            found = self.files(folder)
            out = [("eyes", found[f"{stem}_eyes.skin"])] if f"{stem}_eyes.skin" in found else []
            if self._own_brows(found, stem):
                out.append(("eyebrows", found[f"{stem}_eyebrow.skin"]))
            elif not self._painted_brows(head):
                out.append(("eyebrows", BROWS[body][0]))
            if out and out[0][0] == "eyes":
                out.append(("eyelashes", LASHES[body]))
            return out
        except (tools.ToolError, OSError, ValueError, ET.ParseError) as e:
            self.log(f"  no eyes or eyebrows for {stem}: {str(e)[-150:]}")
            return []

    def _own_brows(self, found: dict, stem: str) -> str | None:
        """The material of the head's own eyebrow mesh, if both are there and it's one we can draw."""
        if f"{stem}_eyebrow.skin" in found:
            for n in (f"{stem}_brows_material.mtl", f"{stem}_eyebrow_material.mtl"):
                if n in found and any(m["shader"] == "hairpbr" for m in self.materials(found[n])):
                    return found[n]
        return None

    def _painted_brows(self, head: str) -> bool:
        m = self.head_material(head)
        if m is None:
            return False
        c = linear(self.texture(m["textures"]["TexSlot1"])[..., :3])
        h, w = c.shape[:2]
        y, x = np.mgrid[0:h:4, 0:w:4]
        uv = np.c_[(x.ravel() + 0.5) / w, (y.ravel() + 0.5) / h]
        near = np.any([_inside(uv, b) for b in BROW], axis=0)
        return float(np.mean(head_regions(c, uv)["brows"][near])) > 0.15

    # -- colors
    def _skin(self, mat: dict, final=None) -> np.ndarray:
        """The texture (linear) a skin material shows, in a given tone or its own."""
        color = linear(self.texture(mat["textures"]["TexSlot1"])[..., :3]) * np.asarray(mat["diffuse"], np.float32)
        source, own = wearpaint._floats(mat["params"].get("SourceAverageColor"), 3), tone(mat)
        if source is None or own is None:
            return color
        return tone_skin(color, self._tone_mask(mat, color.shape), source, final or own, wearpaint._number(mat["params"], "SourceDetail", 1.0))

    def _tone_mask(self, mat: dict, shape) -> np.ndarray | None:
        if "TexSlot7" not in mat["textures"]:
            return None
        mask = self.texture(mat["textures"]["TexSlot7"])[..., :3]
        if mask.shape[:2] != tuple(shape[:2]):
            from PIL import Image
            im = Image.fromarray((mask * 255).astype(np.uint8)).resize(shape[1::-1], Image.BILINEAR)
            mask = np.asarray(im, np.float32) / 255.0
        return mask

    def _neck_tone(self, color: np.ndarray) -> list[float]:
        """The skin tone of a head that names none: its color along the neck's edge."""
        mask = self.texture(HEAD_MASK)
        from PIL import Image
        g = np.asarray(Image.fromarray((mask[..., 1] * 255).astype(np.uint8)).resize(color.shape[1::-1], Image.BILINEAR))
        edge = g < 128
        return [float(v) for v in np.median(color[edge], axis=0)] if edge.any() else [float(v) for v in np.median(
            color.reshape(-1, 3), axis=0)]

    def _textured(self, part, name: str, key: str, image: np.ndarray, regions) -> list:
        """The part in one mesh per region, all with the image, each with its own print color
        (the skin's is the same everywhere, or a print would come out in patches)."""
        uv = np.asarray(part.visual.uv)[part.faces].mean(axis=1) * [1, -1] + [0, 1]     # v down the image
        if key not in self.looks.images:
            self.looks.picture(key, image)
        out = []
        for region, faces in regions(uv).items():
            sub = _split(part, {region: faces}).get(region)
            if sub is None:
                continue
            area = _areas(part)[faces]
            color = (self.tone if region == "skin" and self.tone
                     else np.average(_look_up(image, uv[faces]), axis=0, weights=area))
            if region == "lips" and self.tone:
                color = lip_color(self.tone, color)
            sub.visual.material = _material(self.looks.add(f"{name}_{region}", key, color))
            out.append(sub)
        return out

    def head(self, parts: list, head: str) -> list | None:
        mat = self.head_material(head)
        if mat is None:
            return None
        image = self._skin(mat)
        named = tone(mat)
        mask = self._tone_mask(mat, image.shape) if named else None
        if mask is not None:
            # some faces miss the tone their material names (Female 21's is far darker), and
            # the body has to go with the face
            self.tone = face_tone(image)
            image = join_neck(image, mask, named, self.tone)
        else:
            self.tone = named or self._neck_tone(image)
        return [q for p in parts for q in self._textured(p, "head", "head", image, lambda uv: head_regions(image, uv))]

    def eyes(self, parts: list, head: str, body: str) -> list | None:
        folder, stem = head.rsplit("/", 1)[0], Path(head).stem.lower().removesuffix("_head")
        path = self.files(folder).get(f"{stem}_eyes_material.mtl") or EYES[body]
        mat = next((m for m in self.materials(path) if m["shader"] == "eye" and "TexSlot1" in m["textures"]), None)
        if mat is None:
            return None
        rgba = self.texture(mat["textures"]["TexSlot1"])
        rgba = np.dstack([linear(rgba[..., :3]), rgba[..., 3]])
        image = eye_color(rgba, wearpaint._floats(mat["params"].get("IrisColor"), 3) or [0.5, 0.5, 0.5])
        return [q for p in parts for q in self._textured(p, "eyes", "eyes", image, eye_regions)]

    def eyebrows(self, parts: list, skin: str) -> list | None:
        folder, stem = skin.rsplit("/", 1)[0], Path(skin).stem.lower()
        found = self.files(folder)
        path = found.get(f"{stem}.mtl") or self._own_brows(found, stem.removesuffix("_eyebrow"))
        return self._hair(parts, path, "eyebrows")

    def eyelashes(self, parts: list) -> list | None:
        # prints leave out materials named like decals: a lash is far thinner than any nozzle
        return self._hair(parts, LASH_MATERIAL, "eyelashes_decal")

    def _hair(self, parts: list, path: str | None, name: str) -> list | None:
        """Hair cards, cut out by their opacity image."""
        mats = self.materials(path) if path else []
        out = []
        for p in parts:
            i = _index(p)
            mat = mats[i] if i < len(mats) else None
            if mat is None or mat["shader"] != "hairpbr" or "TexSlot1" not in mat["textures"]:
                continue
            alpha = self.texture(mat["textures"]["TexSlot1"])[..., 0]
            key = f"hair {mat['textures']['TexSlot1'].lower()}"
            if key not in self.looks.images:
                self.looks.picture(key, np.ones((*alpha.shape, 3)), alpha)
            uv = np.asarray(p.visual.uv) * [1, -1] + [0, 1]
            m = _split(p, {"hair": _shows(alpha, uv[p.faces])}).get("hair")     # the rest is clear, but would print
            if m is None:
                continue
            m.visual.material = _material(self.looks.add(name, key, mask=True), wearpaint.hair_color(mat["params"]), rough=0.8)
            out.append(m)
        return out or None

    def body(self, parts: list, skin: str) -> list | None:
        """The body in the head's skin tone (or its own without a head), and its underwear."""
        mats = self.materials(skin.removesuffix(".skin") + ".mtl")
        self.tone = self.tone or next((tone(m) for m in mats if _is_skin(m)), None)
        out = []
        for p in parts:
            mat = mats[_index(p)] if _index(p) < len(mats) else None
            if mat is None:
                continue
            if _is_skin(mat):
                key = f"body {mat['name']}"
                if key not in self._shown:
                    self._shown[key] = self._skin(mat, self.tone)
                out += self._textured(p, "body", key, self._shown[key], lambda uv: {"skin": np.ones(len(uv), bool)})
            elif mat["layers"]:
                out += self._cloth(p, mat)
        return out or None

    def _cloth(self, part, mat: dict) -> list:
        """Underwear: a layered cloth material, colored like any clothing."""
        layers = {}
        for la in mat["layers"]:
            if la.get("Name") in wearpaint.LAYERS:
                layer, means = self._layer(la)
                layers[wearpaint.LAYERS.index(la["Name"])] = wearpaint.layer_color(layer, None, means)
        if not layers:
            return []
        present = sorted(layers)
        if "TexSlot12" not in mat["textures"]:
            m = _split(part, {"all": np.ones(len(part.faces), bool)})["all"]
            color, metal = layers[present[0]]
            m.visual.material = _material(self.looks.add(f"body_{mat['name']}"), color, metal, 0.9)
            return [m]
        mask = self.texture(mat["textures"]["TexSlot12"])[..., :3]
        weight = np.dstack([mask, np.clip(1.0 - mask.sum(axis=2), 0.0, 1.0)])[..., present]
        weight = weight / np.maximum(weight.sum(axis=2, keepdims=True), 1e-4)
        image = weight @ np.array([layers[k][0] for k in present], np.float32)
        faces = part.faces

        def regions(_):
            uv = np.asarray(part.visual.uv) * [1, -1] + [0, 1]
            which = wearpaint.layer_of_faces(mask, uv, faces, present)
            return {str(k): which == k for k in present}
        return self._textured(part, f"body_{mat['name']}", f"cloth {mat['name']}", image, regions)

    def _layer(self, la: dict) -> tuple[dict, dict]:
        """A layer as the item exports describe theirs, its material file read as well, and
        its average texture colors."""
        out = {"name": la.get("Name"), "path": la.get("Path") or "", "submaterial_name": la.get("Submtl") or "",
               "tint_color": wearpaint._floats(la.get("TintColor"), 3) or [1.0, 1.0, 1.0], "palette_tint": 0}
        means = self._means(out)        # (this also extracts all the layer files at once)
        try:
            mats = self.materials(out["path"].replace("\\", "/").removeprefix("Data/"))
        except (tools.ToolError, OSError, ET.ParseError):
            return out, means
        named = [m for m in mats if m["name"].lower() == out["submaterial_name"].lower()] if out["submaterial_name"] else []
        m = (named or mats)[0]
        out["layer_snapshot"] = {"diffuse": m["diffuse"], "specular": m["specular"]}
        out["resolved_material"] = {"authored_public_params": [{"name": k, "value": v} for k, v in m["params"].items()]}
        return out, means


def _index(part) -> int:
    """The number of a mesh part's material: the plain export names them material_00, _01..."""
    m = re.match(r"material_(\d+)", getattr(getattr(part.visual, "material", None), "name", None) or "")
    return int(m.group(1)) if m else 0


def _shows(alpha: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Which triangles (N x 3 x 2 uv, v down the image) have something of an opacity image on them."""
    mid = tri.mean(axis=1, keepdims=True)
    spots = np.concatenate([mid, tri + 0.3 * (mid - tri), (tri + tri[:, [1, 2, 0]]) / 2.0], axis=1)
    return _look_up(alpha, spots.reshape(-1, 2)).reshape(len(tri), -1).max(axis=1) >= CUTOFF


def smooth_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vertex normals that carry on over the seams where points of one spot are listed twice.
    The two sides of a pane (a visor) share their spots but keep their own."""
    spot = same_spots(vertices)
    t = vertices[faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    total, size, own = np.zeros((spot.max() + 1, 3)), np.zeros(spot.max() + 1), np.zeros((len(vertices), 3))
    for k in range(3):
        np.add.at(total, spot[faces[:, k]], n)
        np.add.at(size, spot[faces[:, k]], np.linalg.norm(n, axis=1))
        np.add.at(own, faces[:, k], n)
    against = np.linalg.norm(total, axis=1) < 0.2 * size
    return _unit(np.where(against[spot][:, None], own, total[spot]))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def turn_along(normals: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Normals turned the way the surface turned (its smooth normals before and after)."""
    axis, cos = np.cross(before, after), (before * after).sum(axis=1, keepdims=True)
    # Rodrigues' formula for the turn from `before` to `after`; opposite ones are left alone
    k = 1.0 / np.maximum(1.0 + cos, 1e-6)
    out = cos * normals + np.cross(axis, normals) + axis * (axis * normals).sum(axis=1, keepdims=True) * k
    known = np.minimum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))[:, None] > 0.5
    return _unit(np.where(known & (cos > -0.999), out, normals))
