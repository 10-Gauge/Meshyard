bl_info = {
    "name": "Meshyard",
    "author": "Meshyard",
    "version": (0, 2, 0),
    "blender": (3, 6, 0),
    "location": "3D Viewport > Sidebar > Meshyard",
    "description": "Spawn game assets from your own game data into a sandbox scene, and prep them for 3D printing",
    "category": "Import-Export",
}

# Talks to the running Meshyard app (or `meshyard serve`), which does the
# extraction. Nothing here touches the network beyond 127.0.0.1.

import array
import functools
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zlib

import bpy
from mathutils import Vector
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

COLL = "SC Sandbox"
SPAWN_COLL = "SC Spawned"
STANDS = "meshyard_stands"  # on a ship: which way is up for it, and how high its lowest point was


def prefs():
    return bpy.context.preferences.addons[__name__].preferences


def sandbox_folder():
    """The app's sandbox folder, in its data folder."""
    folder = os.environ.get("MESHYARD_SANDBOX")
    if not folder:  # Blender wasn't opened from the app
        home = os.environ.get("MESHYARD_HOME")
        if not home and sys.platform == "win32":
            home = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Meshyard")
        folder = os.path.join(home or os.path.expanduser("~/.local/share/meshyard"), "sandbox")
    return folder


def server_url():
    """Where Meshyard is listening. The app gets a new port on every launch and writes
    its address down, so read it each time: it may have restarted since Blender opened."""
    if prefs().server:
        return prefs().server.rstrip("/")
    try:
        with open(os.path.join(sandbox_folder(), "server.txt"), encoding="utf-8") as f:
            return f.read().strip().rstrip("/")
    except OSError:
        return "http://127.0.0.1:8765"


def call(path, body=None, timeout=10, base=None):
    url = (base or server_url()) + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ensure_collection(name, parent=None):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(coll)
    return coll


# --- spawning -----------------------------------------------------------------

_spawn_offset = [0.0]


def mesh_corners(objects):
    return [o.matrix_world @ Vector(c) for o in objects if o.type == "MESH" and not o.hide_get()
            for c in o.bound_box]


def frame_view(objects):
    """Point the 3D views at what was just spawned: a big ship would otherwise surround
    the view, and one placed next to earlier spawns would be off screen."""
    corners = mesh_corners(objects)
    if not corners:
        return
    lo = Vector(min(c[i] for c in corners) for i in range(3))
    hi = Vector(max(c[i] for c in corners) for i in range(3))
    size = max((hi - lo).length, 0.1)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.clip_start = min(space.clip_start, size / 100)
                space.clip_end = max(space.clip_end, size * 20)
                rv = space.region_3d
                if rv.view_perspective == "CAMERA":
                    rv.view_perspective = "PERSP"
                rv.view_location = (lo + hi) / 2
                rv.view_distance = size * 1.3


def import_glb(path, label):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    if not new:
        return None
    coll = ensure_collection(SPAWN_COLL)
    root = bpy.data.objects.new(label, None)
    root.empty_display_type = "ARROWS"
    coll.objects.link(root)
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        coll.objects.link(o)
        if o.parent is None:
            o.parent = root
        if o.type == "EMPTY":
            o.empty_display_size = 0.05  # hundreds of attachment points hide the model at full size
    # Place at the 3D cursor, stepping sideways so repeated spawns don't overlap.
    bpy.context.view_layer.update()
    corners = mesh_corners(new)
    xs = [c.x for c in corners]
    width = (max(xs) - min(xs)) if xs else 5.0
    root.location = bpy.context.scene.cursor.location.copy()
    root.location.x += _spawn_offset[0]
    if corners:  # models are centered on their origin: stand them on the ground
        root.location.z -= min(c.z for c in corners)
    _spawn_offset[0] += width * 1.2
    for o in bpy.context.selected_objects:
        o.select_set(False)
    root.select_set(True)
    bpy.context.view_layer.objects.active = root
    bpy.context.view_layer.update()
    frame_view(new)
    _undo_step(f"Spawn {label}")
    return root


def starbreaker_ready():
    return "starbreaker_addon" in bpy.context.preferences.addons


def _view3d_override():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                return {"window": window, "screen": window.screen, "area": area, "region": region}
    return {}


# Lists of bpy.data that aren't things in the scene
_NOT_CONTENT = {"all_ids", "brushes", "libraries", "palettes", "screens", "window_managers", "workspaces"}


def _data_lists():
    for prop in bpy.data.bl_rna.properties:
        if prop.type == "COLLECTION" and prop.identifier not in _NOT_CONTENT:
            yield prop.identifier, getattr(bpy.data, prop.identifier)


def can_open_package(blend):
    """Whether open_package_scene() is safe and worth it. Appending takes minutes for a ship:
    Blender goes over the whole file for every block it brings in. Opening the ship's file and
    bringing the sandbox into that one takes seconds, as long as the sandbox is the smaller."""
    if bpy.data.filepath:  # a file of the user's own, which has to stay the open one
        return False
    if any(o.get("starbreaker_package_root") for o in bpy.data.objects):
        return False  # bringing a ship over that way takes minutes: link_package_scene() doesn't
    if bpy.context.mode != "OBJECT" or any(i.is_dirty and i.type == "IMAGE" for i in bpy.data.images):
        return False  # painted pictures that aren't saved would be lost
    with bpy.data.libraries.load(blend, link=True) as (src, _):
        ship = sum(len(getattr(src, kind)) for kind in dir(src) if isinstance(getattr(src, kind), list))
    return sum(len(blocks) for _, blocks in _data_lists()) < ship


def _absolute_paths(folder):
    """The file is open without a name of its own, so paths next to it need spelling out."""
    for kind in ("libraries", "images", "fonts", "sounds", "movieclips", "cache_files", "volumes"):
        for block in getattr(bpy.data, kind):
            if block.filepath.startswith("//") and (kind == "libraries" or block.library is None):
                path = os.path.normpath(bpy.path.abspath(block.filepath, start=folder))
                if kind == "images":
                    block.filepath_raw = path  # setting filepath would read the picture again
                else:
                    block.filepath = path


def _mark_changed():
    # Runs a moment later: a file opened from a timer counts as unchanged, and Blender would
    # close it without asking. Opening it also left an undo step with the bare ship, and going
    # back to that would lose the sandbox, so only steps from now on are kept.
    settings = bpy.context.preferences
    steps, dirty = settings.edit.undo_steps, settings.is_dirty
    try:
        settings.edit.undo_steps = 1
        with bpy.context.temp_override(**_view3d_override()):
            for _ in range(3):  # a limit of 1 still keeps two older steps
                bpy.ops.ed.undo_push(message="Spawn")
    except RuntimeError as e:
        print("Meshyard:", e)
    finally:
        settings.edit.undo_steps = steps
        settings.is_dirty = dirty
    return None


def _undo_step(message):
    """What runs from a timer leaves no steps of its own to go back to."""
    with bpy.context.temp_override(**_view3d_override()):
        if bpy.ops.ed.undo_push.poll():
            bpy.ops.ed.undo_push(message=message)


def _sidebar_tabs():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            for region in area.regions if area.type == "VIEW_3D" else ():
                if region.type == "UI":
                    yield region


def _keep_tab(tabs):
    """StarBreaker brings up its own sidebar tab shortly after a file opens: go back to the
    one that was there, which for a spawn is usually ours with the animations and doors."""
    later = iter((0.8, None))  # twice: it tries again for about a second

    def back():
        for region, tab in zip(_sidebar_tabs(), tabs):
            try:
                if tab != "UNSUPPORTED" and region.active_panel_category != tab:
                    region.active_panel_category = tab
                    region.tag_redraw()
            except (AttributeError, TypeError):
                pass  # a closed sidebar has no tabs
        return next(later)
    bpy.app.timers.register(back, first_interval=0.8)


def open_package_scene(blend):
    """Open the ship's scene.blend as an unnamed file and bring what was in the sandbox into
    it. Returns the ship's collections, or None with the sandbox as it was."""
    # a new name each time: Blender won't write a file it has read from
    kept = os.path.join(bpy.app.tempdir, f"meshyard_sandbox_{time.time_ns()}.blend")
    scenes = [s.name for s in bpy.data.scenes if s.library is None]
    tabs = [region.active_panel_category for region in _sidebar_tabs()]
    shown = [w.scene.name for w in bpy.context.window_manager.windows]
    fakes = {kind: [b.name for b in blocks if b.use_fake_user and b.library is None]
             for kind, blocks in _data_lists() if kind != "scenes"}
    try:
        bpy.ops.wm.save_as_mainfile(filepath=kept, copy=True)
    except RuntimeError as e:
        print("Meshyard:", e)
        return None
    try:
        # read_homefile leaves the file without a name, so Ctrl+S asks for one instead of
        # writing over the export.
        bpy.ops.wm.read_homefile(filepath=blend, load_ui=False)
        _absolute_paths(os.path.dirname(blend))
        colls = [c for c in bpy.data.collections if c.library is None and c.name.startswith("StarBreaker")]
        nested = {k.name for c in colls for k in c.children_recursive}
        colls = [c for c in colls if c.name not in nested]
        exported = list(bpy.data.scenes)
        for s in exported:  # the names belong to the sandbox
            s.name = "Exported scene"
            if s.world is not None:
                s.world.name = "Exported world"
            for c in [c for c in s.collection.children if c not in colls and not c.all_objects]:
                bpy.data.collections.remove(c)
        if not colls:
            raise RuntimeError(f"No StarBreaker collection found in {blend}")
        with bpy.data.libraries.load(kept, link=False) as (_, dst):
            dst.scenes = list(scenes)
            for kind, names in fakes.items():
                if names:
                    setattr(dst, kind, list(names))
        for lib in [b for b in bpy.data.libraries if b.name == os.path.basename(kept)]:
            bpy.data.libraries.remove(lib)
        back = dict(zip(scenes, dst.scenes))
        if not all(back.values()):
            raise RuntimeError("the sandbox didn't come back")
        for kind, names in fakes.items():
            for block in getattr(dst, kind) if names else ():
                if block is not None:
                    block.use_fake_user = True
        for window, name in zip(bpy.context.window_manager.windows, shown):
            window.scene = back[name]
        for c in colls:
            c.use_fake_user = True  # keeps it until it is linked into the sandbox
        for s in exported:
            world = s.world
            bpy.data.scenes.remove(s)
            if world is not None and not world.users:
                bpy.data.worlds.remove(world)
        bpy.app.timers.register(_mark_changed, first_interval=0.1)
        _keep_tab(tabs)
        return colls
    except Exception:
        traceback.print_exc()
        bpy.ops.wm.read_homefile(filepath=kept, load_ui=False)
        return None
    finally:
        try:
            os.remove(kept)
        except OSError:
            pass


def _without_number(name):
    return re.sub(r"\.\d{3,}$", "", name)


def _keep_part_name(o, name):
    """StarBreaker finds the parts a clip moves by name, and a part whose name is taken in the
    sandbox, as by a second ship of the same kind, gets a number: leave it its own name."""
    if o.name != name and not o.get("starbreaker_source_node_name"):
        o["starbreaker_source_node_name"] = name


def _finish_ship(root):
    """What StarBreaker does to a ship that came into a scene with other things in it: its
    lamps and glow depend on what else is there. An opened ship gets it by itself."""
    if root is None or not root.get("starbreaker_package_root"):
        return
    try:
        from starbreaker_addon.ui import _complete_packages
        _complete_packages(bpy.context, [root], appended=True)
    except Exception:  # the ship is there, only not finished
        traceback.print_exc()


def link_package_scene(blend):
    """Bring the ship into the open file in seconds. Appending has Blender go over everything
    in the file for each block it makes local. Linking doesn't, and neither does a full copy
    of the linked scene, which makes local copies of its objects and materials in one go.
    Returns the ship's collections, or None with the file as it was."""
    window = bpy.context.window_manager.windows[0]
    shown, layer = window.scene, window.view_layer
    edit, was_dirty = bpy.context.preferences.edit, bpy.context.preferences.is_dirty
    copies = {p: getattr(edit, p) for p in dir(edit) if p.startswith("use_duplicate_")}
    before = {lib.as_pointer() for lib in bpy.data.libraries}
    linked = new = None
    done = False
    try:
        with bpy.data.libraries.load(blend, link=True) as (src, dst):
            dst.scenes = list(src.scenes)
        linked = next((s for s in dst.scenes if any(
            c.name.startswith("StarBreaker") for c in s.collection.children)), None)
        if linked is None:
            return None
        library = linked.library
        for p in copies:  # the meshes stay in the export's own files
            setattr(edit, p, p != "use_duplicate_mesh")
        window.scene = linked
        with bpy.context.temp_override(window=window):
            bpy.ops.scene.new(type="FULL_COPY")
        new = window.scene
        window.scene = shown
        window.view_layer = layer
        if new in (shown, linked) or len(new.objects) != len(linked.objects):
            raise RuntimeError("the scene wasn't copied")
        # What is kept on the side, such as StarBreaker's paint list, still names the linked ones
        twins = {}
        for old, own in zip(linked.objects, new.objects):
            if _without_number(old.name) != _without_number(own.name) or own.library is not None:
                raise RuntimeError("the copied ship doesn't match")
            twins[old] = own
            _keep_part_name(own, old.name)
            for a, b in zip(old.material_slots, own.material_slots):
                if a.material is not None and a.material != b.material:
                    twins[a.material] = b.material
        ship = list(new.objects)
        colls = [c for c in new.collection.children if c.name.startswith("StarBreaker")]
        keep = {c: c.use_fake_user for c in colls}
        for c in colls:
            c.use_fake_user = True  # keeps it until it is linked into the sandbox
        for s in [new, *(s for s in dst.scenes if s is not None)]:
            world = s.world
            bpy.data.scenes.remove(s)
            if world is not None and not world.users:
                bpy.data.worlds.remove(world)
        new = linked = None
        _own_the_rest(library, twins, ship)
        done = True
        return list(keep)
    except (RuntimeError, ReferenceError, TypeError):
        traceback.print_exc()
        return None
    finally:
        for p, value in copies.items():
            setattr(edit, p, value)
        bpy.context.preferences.is_dirty = was_dirty
        if not done:
            if window.scene != shown:
                new, window.scene = window.scene, shown
            if new is not None and new.library is None:
                bpy.data.scenes.remove(new)
            for lib in [b for b in bpy.data.libraries if b.as_pointer() not in before]:
                bpy.data.libraries.remove(lib)
            bpy.data.orphans_purge(do_recursive=True)


def _own_the_rest(library, twins, ship):
    """Make local what the copied ship still takes from the linked file, by hand: there are
    thousands of blocks, and for each make_local() Blender goes over the whole scene.

    Node groups and pictures stay linked, like the meshes in the export's part files: a ship
    has tens of thousands of nodes that name one, and Blender checks every node tree of the
    scene after each change to a node."""
    own, todo = dict(twins), list(ship)

    def linked(block):
        return (isinstance(block, bpy.types.ID) and block.library == library
                and not isinstance(block, (bpy.types.NodeTree, bpy.types.Image)))

    def mine(block):
        if block not in own:
            if isinstance(block, bpy.types.Collection):  # what a lamp shines on, or what shades it
                new = own[block] = bpy.data.collections.new(block.name)
                for o in block.objects:
                    new.objects.link(own.get(o, o))
                for c in block.children:
                    new.children.link(mine(c))
                for key, value in block.items():
                    new[key] = value
            else:
                own[block] = block.copy()
            todo.append(own[block])
        return own[block]

    while todo:
        block = todo.pop()
        for key, value in list(block.items()):
            if linked(value):
                block[key] = mine(value)
        if isinstance(block, bpy.types.Object):
            if linked(block.data):
                block.data = mine(block.data)
            for slot in block.material_slots:
                if slot.link == "OBJECT" and linked(slot.material):
                    slot.material = mine(slot.material)
            light = getattr(block, "light_linking", None)
            for kind in ("receiver_collection", "blocker_collection") if light is not None else ():
                if linked(getattr(light, kind)):
                    setattr(light, kind, mine(getattr(light, kind)))
        elif hasattr(block, "materials"):
            for i, material in enumerate(block.materials):
                if linked(material):
                    block.materials[i] = mine(material)

    # Take out what nothing uses any more: the linked ship itself
    rest = {b for _, blocks in _data_lists() for b in blocks if b.library == library}
    users = bpy.data.user_map()
    kept = {b for b in rest if any(u.library != library for u in users.get(b, ()))}
    while True:
        more = {b for b in rest - kept if users.get(b, set()) & kept}
        if not more:
            break
        kept |= more
    bpy.data.batch_remove(rest - kept)
    if not kept:
        bpy.data.libraries.remove(library)


def append_package_scene(blend, label):
    """StarBreaker 0.3+ writes each package as a ready Blender scene (scene.blend, with
    meshes linked from per-part .blend files). Bring in its "StarBreaker ..." collection."""
    colls = open_package_scene(blend) if can_open_package(blend) else None
    opened = colls is not None
    if not opened:
        colls = link_package_scene(blend)
    if colls is None:
        with bpy.data.libraries.load(blend, link=False) as (src, dst):
            dst.collections = [c for c in src.collections if c.startswith("StarBreaker")]
        colls = [c for c in dst.collections if c is not None]
        for o in {o for c in colls for o in c.all_objects}:
            _keep_part_name(o, _without_number(o.name))
    if not colls:
        raise RuntimeError(f"No StarBreaker collection found in {blend}")
    # Opening a file from a timer leaves Blender without a current window until the timer ends.
    with bpy.context.temp_override(**_view3d_override()):
        root = place_package(colls, blend, label)
        if not opened:
            _finish_ship(root)
            _undo_step(f"Spawn {label}")
        return root


def lowest_point(objects, up=(0, 0, 1, 0)):
    """Height of the lowest visible point. A turned part's box reaches lower than the part,
    so the real points count, looked up only for boxes that could still hold a lower one.
    `up` turns a point into its height: how much each coordinate counts, and what to add."""
    up = Vector(up)
    boxes = []
    for o in objects:
        if o.type == "MESH" and len(o.data.vertices) and o.visible_get():
            row = up @ o.matrix_world
            boxes.append((min(row @ Vector((*c, 1)) for c in o.bound_box), o.name, o))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    low = None
    for box_low, _, o in sorted(boxes, key=lambda b: b[:2]):
        if low is not None and box_low >= low:
            break
        shown = o.evaluated_get(depsgraph)
        if shown.type != "MESH" or not len(shown.data.vertices):
            continue
        row = up @ shown.matrix_world
        points = array.array("f", bytes(12 * len(shown.data.vertices)))
        shown.data.vertices.foreach_get("co", points)
        z = min(row[0] * points[i] + row[1] * points[i + 1] + row[2] * points[i + 2]
                for i in range(0, len(points), 3)) + row[3]
        low = z if low is None else min(low, z)
    return low


def place_package(colls, blend, label):
    """Put a ship that just came in beside the earlier ones, selected and in view."""
    parent = ensure_collection(SPAWN_COLL)
    roots = []
    for c in colls:
        parent.children.link(c)
        c.use_fake_user = False
        roots += [o for o in c.all_objects if o.parent is None]
    bpy.context.view_layer.update()
    offset = bpy.context.scene.cursor.location.copy()
    offset.x += _spawn_offset[0]
    xs = [(o.matrix_world @ Vector(c)).x for o in colls[0].all_objects if o.type == "MESH" for c in o.bound_box]
    _spawn_offset[0] += ((max(xs) - min(xs)) if xs else 5.0) * 1.2
    low = lowest_point([o for c in colls for o in c.all_objects])
    if low is not None:  # a ship's origin is in its middle: stand it on its landing gear
        offset.z -= low
        for r in roots:
            if r.get("starbreaker_package_root"):
                turned = r.matrix_world.inverted()
                up = (turned.to_3x3() @ Vector((0, 0, 1))).normalized()
                r[STANDS] = [*up, up.dot(turned @ Vector((0, 0, low)))]
    for o in bpy.context.selected_objects:
        o.select_set(False)
    # The package root stores its scene.json relative to an export root it leaves blank,
    # which only resolves while scene.blend itself is open. Point both at this package.
    export_root = os.path.dirname(os.path.dirname(os.path.dirname(blend)))
    for r in roots:
        if r.get("starbreaker_package_root"):
            r["starbreaker_export_root"] = export_root
            r["starbreaker_scene_path"] = os.path.join(os.path.dirname(blend), "scene.json")
        r.location += offset
        r.select_set(True)
    if roots:
        bpy.context.view_layer.objects.active = roots[0]
    st = bpy.context.window_manager.sc_sandbox
    pkg_roots = [r for r in roots if r.get("starbreaker_package_root")]
    if pkg_roots:
        st.last_package = pkg_roots[0].name
    st.status = f"Spawned {label}: pick a pose under Animations below"
    bpy.context.view_layer.update()
    frame_view([o for c in colls for o in c.all_objects])
    return roots[0] if roots else None


def short_path(path):
    """The same file of an export by way of a short link to the export's folder.

    Windows programs refuse paths over 259 characters, and a big ship's part files go past
    that: Blender then leaves those parts out of the ship without a word."""
    if sys.platform != "win32":
        return path
    path = os.path.abspath(path)
    root = os.path.dirname(os.path.dirname(os.path.dirname(path)))  # <root>/Packages/<ship>/scene.json
    name = hashlib.md5(os.path.normcase(root).encode()).hexdigest()[:6]
    link = os.path.join(os.path.dirname(sandbox_folder()), "l", name)
    if len(link) >= len(root):
        return path
    try:
        import _winapi
        if os.path.lexists(link) and not os.path.exists(link):
            os.rmdir(link)  # left from an export that is gone: takes the link away, nothing else
        if not os.path.lexists(link):
            os.makedirs(os.path.dirname(link), exist_ok=True)
            _winapi.CreateJunction(root, link)
        if os.path.samefile(link, root):
            return os.path.join(link, os.path.relpath(path, root))
    except (ImportError, OSError) as e:
        print("Meshyard: no short link for the export:", e)
    return path


def _ensure_starbreaker_import():
    # StarBreaker's add-on (0.2.2+addon.6) defines its package importer and progress popup
    # but leaves them out of its CLASSES list, so Blender never registers them.
    if hasattr(bpy.types, "STARBREAKER_OT_import_decomposed_package"):
        return
    from starbreaker_addon import ui as sb_ui
    for name in ("STARBREAKER_OT_import_progress_popup", "STARBREAKER_OT_import_decomposed_package"):
        cls = getattr(sb_ui, name, None)
        if cls is not None and not hasattr(bpy.types, name):
            bpy.utils.register_class(cls)


def spawn_path(path, label):
    """Import a spawned asset: a GLB, or a StarBreaker animated package (scene.json)."""
    if not path.lower().endswith("scene.json"):
        return import_glb(path, label)
    if not starbreaker_ready():
        raise RuntimeError("Animated spawns need the StarBreaker add-on: run  meshyard blender install")
    path = short_path(path)
    blend = os.path.join(os.path.dirname(path), "scene.blend")
    if os.path.isfile(blend):
        return append_package_scene(blend, label)
    _ensure_starbreaker_import()
    with bpy.context.temp_override(**_view3d_override()):
        bpy.ops.starbreaker.import_decomposed_package("EXEC_DEFAULT", filepath=path, prefer_cycles=False)
    st = bpy.context.window_manager.sc_sandbox
    st.status = f"Importing {label}… then use the StarBreaker tab for gear, doors and ramps"
    return None


def wait_for_job(job_id, label, on_done):
    """Poll a server job from a timer so Blender's UI stays responsive."""
    def tick():
        try:
            j = call(f"/api/jobs/{job_id}")
        except Exception as e:
            print("Meshyard:", e)
            return 2.0
        st = bpy.context.window_manager.sc_sandbox
        if j["state"] == "running":
            st.status = f"{label}: " + (j["log"][-1] if j["log"] else "working…")
            return 1.0
        if j["state"] == "error":
            st.status = f"{label} failed: {j['error'][:200]}"
            return None
        try:
            on_done(j["result"])
            message = f"{label}: done"
        except Exception as e:
            traceback.print_exc()
            message = f"{label} failed in Blender: {e}"
        bpy.context.window_manager.sc_sandbox.status = message  # looked up again: the spawn may have opened a file
        return None
    # persistent: spawning a ship can open its file, which drops ordinary timers
    bpy.app.timers.register(tick, first_interval=0.5, persistent=True)


_incoming = []  # queue entries fetched and waiting to be imported
_fetcher = None
_watching = False


def _fetch(base):
    # Runs in a thread: with the app closed, a connection can take seconds to fail.
    try:
        for it in call("/api/sandbox/pending", base=base)["items"]:
            call("/api/sandbox/loaded", {"seq": it["seq"]}, base=base)
            _incoming.append(it)
    except Exception:
        pass  # Meshyard isn't running: try again on the next poll


def poll_queue():
    """Import anything sent with Meshyard's Spawn button."""
    global _fetcher
    if not _watching:
        return None
    st = bpy.context.window_manager.sc_sandbox
    if not st.watch:
        st.watch = True  # File > New puts the checkbox back to its default
    while _incoming:
        it = _incoming.pop(0)
        try:
            spawn_path(it["glb"], it["name"])
            message = f"Spawned {it['name']}"
        except Exception as e:
            traceback.print_exc()
            message = f"Could not import {it['name']}: {e}"
        st = bpy.context.window_manager.sc_sandbox  # the spawn may have opened a file
        st.status = message
        redraw_sidebar()
    if _fetcher is None or not _fetcher.is_alive():
        _fetcher = threading.Thread(target=_fetch, args=(server_url(),), daemon=True)
        _fetcher.start()
    return 1.0


def start_watch(st):
    global _watching
    _watching = st.watch
    # persistent: File > New drops ordinary timers
    if st.watch and not bpy.app.timers.is_registered(poll_queue):
        bpy.app.timers.register(poll_queue, persistent=True)


def start_sandbox():
    """What "Open sandbox" in the app runs once Blender is up."""
    cube = bpy.data.objects.get("Cube")
    if cube is not None and cube.type == "MESH" and len(cube.data.vertices) == 8:
        bpy.data.objects.remove(cube)  # Blender's default cube would sit inside the first ship
    with bpy.context.temp_override(**_view3d_override()):
        bpy.ops.sc_sandbox.build_scene()
    _undo_step("Build sandbox scene")
    bpy.context.window_manager.sc_sandbox.watch = True


# --- data ------------------------------------------------------------------------

CATEGORIES = [("spaceships", "Ships", ""), ("groundvehicles", "Vehicles", ""), ("scitem", "Ship items", ""),
              ("ALL", "Everything", "")]


def redraw_sidebar():
    # Changes made from a timer don't show until the sidebar redraws.
    for win in getattr(bpy.context.window_manager, "windows", []):
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def run_search(st):
    """Fill the results list from the asset browser. Returns an error message, or None."""
    params = {"channel": st.channel, "q": st.query, "kind": "entity", "limit": 100}
    if st.category != "ALL":
        params["category"] = st.category
    try:
        d = call("/api/assets?" + urllib.parse.urlencode(params))
    except Exception as e:
        st.status = "Meshyard isn't running: open the app, then search again"
        return f"Meshyard not reachable at {server_url()} ({e}). Open the app first"
    st.results.clear()
    for a in d["items"]:
        r = st.results.add()
        r.asset_id, r.record, r.label = a["id"], a["record"], a["name"]
        r.detail = " · ".join(x for x in (a["manufacturer"], a["category"]) if x)
    st.index = 0
    st.status = f"{d['total']} matches" + (" (showing 100)" if d["total"] > 100 else "")
    redraw_sidebar()
    return None


def _initial_search():
    # Fill the list once Blender is up, so it isn't empty until the first search.
    wm = bpy.context.window_manager
    if wm is None:
        return 1.0
    if not wm.sc_sandbox.results:
        run_search(wm.sc_sandbox)
    return None

class SCResult(bpy.types.PropertyGroup):
    asset_id: IntProperty()
    record: StringProperty()
    label: StringProperty()
    detail: StringProperty()


class SCState(bpy.types.PropertyGroup):
    query: StringProperty(name="Search", description="Ship, vehicle, weapon or prop name (Enter to search)",
                          update=lambda self, ctx: run_search(self))
    category: EnumProperty(name="Show", items=CATEGORIES, default="spaceships",
                           update=lambda self, ctx: run_search(self))
    channel: EnumProperty(name="Install", items=[("LIVE", "LIVE", ""), ("PTU", "PTU", ""), ("EPTU", "EPTU", ""),
                                                ("HOTFIX", "HOTFIX", ""), ("TECH-PREVIEW", "TECH-PREVIEW", "")])
    results: CollectionProperty(type=SCResult)
    index: IntProperty()
    status: StringProperty()
    last_package: StringProperty()
    show_doors: BoolProperty(name="Doors", description="Show the ship's doors, hatches and ramps", default=True)
    watch: BoolProperty(name="Spawn from Meshyard", description="Import assets sent with the Spawn button in Meshyard",
                        default=False, update=lambda self, ctx: start_watch(self))
    print_size: FloatProperty(name="Longest side (mm)", default=150.0, min=10.0)
    print_voxel: FloatProperty(name="Detail (mm)", default=0.2, min=0.05, max=2.0)


class SC_UL_results(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.label, icon="OBJECT_DATA")
        layout.label(text=item.detail)


# --- operators --------------------------------------------------------------------

class SC_OT_build_scene(bpy.types.Operator):
    bl_idname = "sc_sandbox.build_scene"
    bl_label = "Build sandbox scene"
    bl_description = "Add a ground grid, sky, sun, camera and a 1.8 m scale figure"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        scene.unit_settings.system = "METRIC"
        coll = ensure_collection(COLL)

        if "SC Ground" not in bpy.data.objects:
            mesh = bpy.data.meshes.new("SC Ground")
            s = 1000.0
            mesh.from_pydata([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], [], [(0, 1, 2, 3)])
            ground = bpy.data.objects.new("SC Ground", mesh)
            coll.objects.link(ground)
            mat = bpy.data.materials.new("SC Grid")
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = nt.nodes.get("Principled BSDF")
            tex = nt.nodes.new("ShaderNodeTexChecker")
            tex.inputs["Scale"].default_value = 200.0
            tex.inputs["Color1"].default_value = (0.18, 0.19, 0.21, 1)
            tex.inputs["Color2"].default_value = (0.24, 0.25, 0.27, 1)
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            bsdf.inputs["Roughness"].default_value = 0.8
            mesh.materials.append(mat)
            ground.hide_select = True

        if "SC Sun" not in bpy.data.objects:
            light = bpy.data.lights.new("SC Sun", "SUN")
            light.energy = 4.0
            light.angle = math.radians(1.5)
            sun = bpy.data.objects.new("SC Sun", light)
            sun.rotation_euler = (math.radians(50), 0, math.radians(35))
            coll.objects.link(sun)

        if "SC Scale 1.8m" not in bpy.data.objects:
            bpy.ops.mesh.primitive_cylinder_add(radius=0.25, depth=1.8, location=(-3, -3, 0.9))
            fig = context.active_object
            fig.name = "SC Scale 1.8m"
            for c in list(fig.users_collection):
                c.objects.unlink(fig)
            coll.objects.link(fig)

        if "SC Camera" not in bpy.data.objects:
            cam = bpy.data.objects.new("SC Camera", bpy.data.cameras.new("SC Camera"))
            cam.location = (40, -40, 20)
            cam.rotation_euler = (math.radians(70), 0, math.radians(45))
            cam.data.clip_end = 20000
            coll.objects.link(cam)
            scene.camera = cam

        world = scene.world or bpy.data.worlds.new("SC World")
        scene.world = world
        world.use_nodes = True
        nt = world.node_tree
        bg = nt.nodes.get("Background")
        if bg and not any(n.bl_idname == "ShaderNodeTexSky" for n in nt.nodes):
            sky = nt.nodes.new("ShaderNodeTexSky")
            try:
                sky.sky_type = "NISHITA"
            except TypeError:
                pass
            nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
            bg.inputs["Strength"].default_value = 0.4

        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.clip_end = 20000
        ensure_collection(SPAWN_COLL)
        _spawn_offset[0] = 0.0
        self.report({"INFO"}, "Sandbox scene ready")
        return {"FINISHED"}


class SC_OT_search(bpy.types.Operator):
    bl_idname = "sc_sandbox.search"
    bl_label = "Search"

    def execute(self, context):
        err = run_search(context.window_manager.sc_sandbox)
        if err:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}
        return {"FINISHED"}


class SC_OT_spawn(bpy.types.Operator):
    bl_idname = "sc_sandbox.spawn"
    bl_label = "Spawn at cursor"
    bl_description = "Export the selected asset from your install and import it at the 3D cursor"

    animated: BoolProperty(default=False, description="Import with animations (landing gear, doors, ramps) via the StarBreaker add-on")

    def execute(self, context):
        st = context.window_manager.sc_sandbox
        if not st.results or st.index >= len(st.results):
            self.report({"WARNING"}, "Search and pick an asset first")
            return {"CANCELLED"}
        r = st.results[st.index]
        try:
            if self.animated and not starbreaker_ready():
                raise RuntimeError("Animated spawns need the StarBreaker add-on: run  meshyard blender install")
            variant = "animated" if self.animated else "full"
            job = call("/api/model", {"channel": st.channel, "id": r.asset_id, "variant": variant})["job"]
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        label = r.label
        wait_for_job(job, f"Spawning {label}", lambda res: spawn_path(res["path"], label))
        st.status = f"Spawning {label}…"
        return {"FINISHED"}


_clip_cache = {}
_door_cache = {}
_bone_cache = {}
_gear_cache = {}


def package_root_for_panel(context):
    """The animated ship the Animations box acts on: the selected one, else the last spawned."""
    if not starbreaker_ready():
        return None
    try:
        from starbreaker_addon.runtime.package_ops import find_package_root
    except Exception:
        return None
    root = find_package_root(context.active_object)
    if root is None:
        root = bpy.data.objects.get(context.window_manager.sc_sandbox.last_package)
    return root if root is not None and root.get("starbreaker_package_root") else None


def door_rows(animations, listed):
    """One row for each door the add-on's clip list leaves out: (name, open clip, close clip).

    It shows one clip per kind of action, so of a ship's many "SCItemDoor" doors a single one
    is there, and a hull door without an action (a cargo door) isn't there at all. All of
    them play by name. `listed` holds the clip names it does show; the door that stands for
    the others gets a row too."""
    ends = {"open": "open", "deploy": "open", "close": "close", "retract": "close"}
    pairs = {}
    for clip in animations:
        name = str(clip.get("name") or "")
        m = re.match(r"(?i)(.+)_(open|close|deploy|retract)(?:\.caf)?$", name)
        if not m:
            continue
        base, end = m.group(1), m.group(2).lower()
        stem = base.replace("\\", "/").rsplit("/", 1)[-1].split("__", 1)[-1]
        door = re.search(r"(?i)door|hatch|ramp|airlock|canopy|lift|elevator|ladder", stem)
        if re.search(r"(?i)(^|_)(bed|seat|jumpseat)(_|$)|gear|turret", stem) or (end in ("deploy", "retract") and not door):
            continue
        pair = pairs.setdefault(base.lower(), {"clips": {}, "kinds": set(), "door": False})
        pair["clips"].setdefault(ends[end], clip)
        pair["door"] = pair["door"] or bool(door)
        pair["kinds"] |= {re.sub(r"[^a-z]", "", str(f.get("fragment") or "").lower())
                          for f in clip.get("fragments") or []}
    # a lone "x_close" is only taken for a door when it says so; doors that go with the
    # landing gear have the gear's own rows
    pairs = [p for p in pairs.values() if (p["door"] or len(p["clips"]) == 2)
             and not any("gear" in k or "seat" in k for k in p["kinds"])]
    hidden = [p for p in pairs if any(c["name"] not in listed for c in p["clips"].values())]
    kinds = set().union(*(p["kinds"] for p in hidden)) if hidden else set()
    rows, seen = [], {}
    for p in pairs:
        if p not in hidden and not p["kinds"] & kinds:
            continue
        clip = p["clips"].get("open") or p["clips"]["close"]
        label = next((v.strip() for v in map(clip.get, ("localized_name", "display_name", "label", "title", "ui_name"))
                      if isinstance(v, str) and v.strip()), "")
        if " \u2014 " in label:  # the item, then the clip
            label = label.split(" \u2014 ", 1)[0]
            if "/" in label:  # an item without a name is called by its model file
                label = re.sub(r"\.\w+$", "", label.rsplit("/", 1)[-1]).replace("_", " ")
            words = [w for w in label.split() if not re.fullmatch("RN|(No)?RoomConnector|Breachable|OpenReverse", w)] or [label]
            if words[0] == "Door" and len(words) > 2:
                del words[0]
            label = " ".join(words)
        else:
            stem = clip["name"].replace("\\", "/").rsplit("/", 1)[-1].split("__", 1)[-1]
            label = re.sub(r"(?i)_(open|close|deploy|retract)(\.caf)?$", "", stem).replace("_", " ").capitalize()
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            label = f"{label} ({seen[label]})"
        rows.append((label, *((p["clips"].get(end) or {}).get("name", "") for end in ("open", "close"))))
    return sorted(rows, key=lambda row: row[0].lower())


def _same_end(a, b):
    """Whether two clips leave a bone in the same place. A bone that several parts have can
    come with one move for each of them."""
    a, b = (c if isinstance(c, list) else [c] for c in (a, b))
    known = False
    for one, two in zip(a, b):
        for kind in ("position", "rotation"):
            p, q = ((c.get(kind) or [None])[-1] for c in (one, two))
            if p is None and q is None:
                continue
            known = True
            signs = (1, -1) if kind == "rotation" else (1,)  # a rotation with all signs turned is the same
            if p is None or q is None or len(p) != len(q) or not any(
                    all(abs(x - sign * y) < 1e-3 for x, y in zip(p, q)) for sign in signs):
                return False
    return known and len(a) == len(b)


def doors_once(rows, moves):
    """Leave out the second row of a door that has both a clip of its own and one of the
    hull's. The name comes from the hull, which says where the door is, and the clip from
    the door, which moves all of it. `moves` gives how a clip moves each bone."""
    own = [r for r in rows if r[1].startswith("item_") and "__" in r[1]]
    names, twice = {}, set()
    for hull in [r for r in rows if r not in own and r[1]] if own else ():
        bones = moves(hull[1])
        for door in own:
            if door in names or not bones:
                continue
            parts = moves(door[1])
            if all(b in parts and _same_end(m, parts[b]) for b, m in bones.items()):
                names[door] = hull[0]
                twice.add(hull)
                break
    rows = [(names.get(r, r[0]), *r[1:]) for r in rows if r not in twice]
    return sorted(rows, key=lambda row: row[0].lower())


def package_doors(root):
    """The ship's door rows, and every clip they stand for."""
    path = root.get("starbreaker_scene_path", "")
    if path not in _door_cache:
        try:
            with open(path, encoding="utf-8") as f:
                animations = (json.load(f).get("root_entity") or {}).get("animations") or []
            rows = door_rows(animations, {clip_name(c[0]) for c in package_clips(root)})
            read = functools.cache(lambda clip: clip_moves(root, clip))
            _door_cache[path] = doors_once(rows, read), {clip for _, *pair in rows for clip in pair}
        except Exception as e:
            print("Meshyard: could not read the doors:", e)
            _door_cache[path] = [], set()
    return _door_cache[path]


def clip_name(key):
    return re.sub(r"^fragment:\d+:", "", key)


def package_clips(root):
    path = root.get("starbreaker_scene_path", "")
    if path not in _clip_cache:
        try:
            from starbreaker_addon.manifest import PackageBundle
            from starbreaker_addon import ui as sb_ui
            _clip_cache[path] = [c for c in sb_ui.available_package_animation_items(PackageBundle.load(path))
                                 if c[0] not in ("*",) and not c[0].startswith("anim_")]
        except Exception as e:
            print("Meshyard: could not read clips:", e)
            _clip_cache[path] = []
    return _clip_cache[path]


# Where StarBreaker's add-on keeps, on the ship, which clips were played and posed
PLAYED, POSED = "starbreaker_animation_instances_v1", "starbreaker_animation_modes"


def _stored(root, key, empty):
    try:
        value = json.loads(root.get(key) or "")
    except (TypeError, ValueError):
        return empty
    return value if isinstance(value, type(empty)) else empty


def _bone_keys(bones):
    """Bone names as the clips write them, hashes in hex or as a number, in one spelling."""
    keys = set()
    for bone in bones or ():
        try:
            keys.add(int(str(bone), 16 if str(bone).lower().startswith("0x") else 10) & 0xFFFFFFFF)
        except ValueError:
            keys.add(str(bone))
    return keys


def clip_moves(root, key):
    """How a clip moves each of its bones, read from the export."""
    path = root.get("starbreaker_scene_path", "")
    try:
        with open(path, encoding="utf-8") as f:
            listed = (json.load(f).get("root_entity") or {}).get("animations") or []
        clip = next((c for c in listed if c.get("name") == clip_name(key)), {})
        bones = clip.get("bones")
        if not isinstance(bones, dict) and clip.get("sidecar"):
            with open(os.path.join(os.path.dirname(path), clip["sidecar"]), encoding="utf-8") as f:
                bones = json.load(f).get("bones")
        return bones if isinstance(bones, dict) else {}
    except (OSError, ValueError, AttributeError) as e:
        print("Meshyard: could not read the clip:", e)
        return {}


def clip_bones(root, key):
    """The bones a clip moves."""
    path = root.get("starbreaker_scene_path", "")
    if (path, key) not in _bone_cache:
        _bone_cache[path, key] = _bone_keys(clip_moves(root, key))
    return _bone_cache[path, key]


def stop_played(root, key):
    """Take out what Play put on the timeline for the parts a clip is about to move: it
    would take them over again as soon as the timeline moves."""
    bones = clip_bones(root, key)
    played = _stored(root, PLAYED, [])
    gone = {p.get("id") for p in played if bones & _bone_keys(p.get("driven_hashes"))}
    if not gone:
        return
    def old(action):
        return action is not None and action.get("starbreaker_animation_instance_id") in gone
    actions = [a for a in bpy.data.actions if old(a)]
    for o in [root, *root.children_recursive]:
        data = o.animation_data
        if data is None:
            continue
        if old(data.action):
            data.action = None
        for track in list(data.nla_tracks):
            for strip in [x for x in track.strips if old(x.action)]:
                track.strips.remove(strip)
            if not len(track.strips):
                data.nla_tracks.remove(track)
    bpy.data.batch_remove(actions)
    root[PLAYED] = json.dumps([p for p in played if p.get("id") not in gone])


def gear_clips(root):
    """Names of the ship's clips that move its landing gear."""
    path = root.get("starbreaker_scene_path", "")
    if path not in _gear_cache:
        names = set()
        try:
            with open(path, encoding="utf-8") as f:
                listed = (json.load(f).get("root_entity") or {}).get("animations") or []
            for clip in listed:
                words = [str(clip.get("name") or "").replace("\\", "/").rsplit("/", 1)[-1]]
                words += [str(f.get("fragment") or "") for f in clip.get("fragments") or []]
                if any(re.search(r"(?i)gear", w) for w in words):
                    names.add(clip.get("name"))
        except (OSError, ValueError, AttributeError) as e:
            print("Meshyard: could not read the landing gear:", e)
        _gear_cache[path] = names
    return _gear_cache[path]


def part_bones(o):
    """The bones a part answers to, in the spelling of clip_bones()."""
    try:  # most parts only carry theirs in their name, which StarBreaker knows how to read
        from starbreaker_addon.runtime.package_ops import _object_bone_hash_keys
        return _bone_keys(_object_bone_hash_keys(o))
    except (ImportError, AttributeError):
        return {zlib.crc32(str(o.get("starbreaker_source_node_name") or "").encode())}


def standing_parts(root):
    """The parts that say how high the ship stands: all but open doors, ramps and the like,
    which would otherwise lift a ship off its feet."""
    gear = gear_clips(root)
    posed = [name for name, mode in _stored(root, POSED, {}).items() if mode != "none"]
    legs = set().union(*(clip_bones(root, n) for n in posed if clip_name(n) in gear))
    others = set().union(*(clip_bones(root, n) for n in posed if clip_name(n) not in gear)) - legs
    children = {}  # o.children goes over everything in the file, for each part
    for o in root.children_recursive:
        children.setdefault(o.parent, []).append(o)
    parts, todo = [], [(root, True)]
    while todo:
        o, counts = todo.pop()
        bones = part_bones(o)
        counts = bool(bones & legs) or (counts and not bones & others)
        if counts:
            parts.append(o)
        todo += [(c, counts) for c in children.get(o, ())]
    return parts


def _linear(action):
    bags = [action] if hasattr(action, "fcurves") else [
        bag for layer in action.layers for strip in layer.strips for bag in strip.channelbags]
    for bag in bags:
        for curve in bag.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"


def stand_on_gear(root):
    """Raise or lower the ship so it stands on its feet again after its gear moved, all along
    the way while a gear clip plays. It goes in the ship's delta location, which leaves the
    location itself to the user: a ship that was moved stands as high as it was put."""
    stands = root.get(STANDS)
    if stands is None:  # spawned by an older version
        return
    scene, name = bpy.context.scene, f"Meshyard {root.name} on its gear"
    parts = standing_parts(root)

    def height():
        up = Vector((*stands[:3], 0)) @ root.matrix_world.inverted()
        low = lowest_point(parts, up)
        return 0.0 if low is None else (stands[3] - low) * root.matrix_world.median_scale

    if root.animation_data is not None:
        for track in [t for t in root.animation_data.nla_tracks if any(
                s.action is not None and s.action.get(STANDS) for s in t.strips)]:
            actions = {s.action for s in track.strips}
            root.animation_data.nla_tracks.remove(track)
            bpy.data.batch_remove(actions)
    gear = gear_clips(root)
    played = [p for p in _stored(root, PLAYED, []) if clip_name(str(p.get("animation_name"))) in gear]
    if not played:
        bpy.context.view_layer.update()
        root.delta_location.z = height()
        return
    now = scene.frame_current
    first = math.floor(min(p["start_frame"] for p in played))
    last = math.ceil(max(p["start_frame"] + p["duration_frames"] for p in played))
    step = max(1, math.ceil((last - first) / 40))
    keys = []
    for frame in [*range(first, last, step), last]:
        scene.frame_set(frame)
        keys.append((frame, height()))
    data = root.animation_data_create()
    own, data.action = data.action, None  # a move of the user's own stays
    for frame, z in keys:
        root.delta_location.z = z
        root.keyframe_insert("delta_location", index=2, frame=frame)
    action, data.action = data.action, own
    action.name = name
    action[STANDS] = True
    # goes along when the clip is taken off the timeline, here or in StarBreaker's own tab
    action["starbreaker_animation_instance_id"] = played[-1]["id"]
    _linear(action)
    track = data.nla_tracks.new()
    track.name = f"{played[-1]['animation_name']}@{round(played[-1]['start_frame'])}"
    track.strips.new(name, first, action).extrapolation = "HOLD"  # also when playback starts over
    scene.frame_set(now)


class SC_OT_pose(bpy.types.Operator):
    bl_idname = "sc_sandbox.pose"
    bl_label = "Pose"
    bl_description = "Start: first frame of the clip. End: last frame. Play: insert the clip and play it"
    bl_options = {"REGISTER", "UNDO"}

    root: StringProperty()
    clip: StringProperty()
    mode: StringProperty(default="snap_last")

    def execute(self, context):
        root = bpy.data.objects.get(self.root)
        if root is None:
            self.report({"ERROR"}, "That ship is no longer in the scene")
            return {"CANCELLED"}
        for o in context.selected_objects:
            o.select_set(False)
        root.select_set(True)
        context.view_layer.objects.active = root
        sb_mode = "action" if self.mode == "play" else self.mode
        stop_played(root, self.clip)
        # Changing a clip makes StarBreaker apply the others again, and it would put the ones
        # that are playing on the timeline a second time. They keep playing without that.
        modes = _stored(root, POSED, {})
        bones = clip_bones(root, self.clip)
        playing = {name: mode for name, mode in modes.items()
                   if mode == "action" and name != self.clip and not bones & clip_bones(root, name)}
        if playing:
            root[POSED] = json.dumps({n: m for n, m in modes.items() if n not in playing})
        try:
            with context.temp_override(active_object=root, object=root, selected_objects=[root]):
                res = bpy.ops.starbreaker.apply_animation_mode(animation_name=self.clip, mode=sb_mode)
        finally:
            if playing:
                root[POSED] = json.dumps({**_stored(root, POSED, {}), **playing})
        context.scene.frame_set(context.scene.frame_current)  # what is playing goes back to its place
        if "FINISHED" not in res:
            return {"CANCELLED"}
        if clip_name(self.clip) in gear_clips(root):
            stand_on_gear(root)
        if self.mode == "play":
            if not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
        return {"FINISHED"}


class SC_OT_make_printable(bpy.types.Operator):
    bl_idname = "sc_sandbox.make_printable"
    bl_label = "Export selection for printing"
    bl_description = "Join the selected meshes, voxel-remesh them into one watertight solid, scale and save as STL"

    filepath: StringProperty(subtype="FILE_PATH", default="//print.stl")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        st = context.window_manager.sc_sandbox
        # Everything under the selection, as currently posed (gear up/down, doors
        # open), including collection instances the StarBreaker importer uses.
        wanted = set()
        for o in context.selected_objects:
            wanted.add(o.name)
            wanted.update(c.name for c in o.children_recursive)
        depsgraph = context.evaluated_depsgraph_get()
        import bmesh
        bm = bmesh.new()
        count = 0
        for inst in depsgraph.object_instances:
            owner = inst.parent if inst.is_instance else inst.object
            if owner is None or owner.original.name not in wanted or inst.object.type != "MESH":
                continue
            ob = inst.object
            tmp = ob.to_mesh()
            tmp.transform(inst.matrix_world)
            bm.from_mesh(tmp)
            ob.to_mesh_clear()
            count += 1
        if not count:
            bm.free()
            self.report({"WARNING"}, "Select a spawned asset (or its meshes) first")
            return {"CANCELLED"}
        me = bpy.data.meshes.new("SC Print")
        bm.to_mesh(me)
        bm.free()
        obj = bpy.data.objects.new("SC Print", me)
        context.scene.collection.objects.link(obj)

        dims = obj.dimensions
        longest = max(dims) or 1.0
        scale = (st.print_size / 1000.0) / longest  # Blender units are meters; STL is read as mm below
        obj.scale = (scale, scale, scale)
        bpy.context.view_layer.objects.active = obj
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        bpy.ops.object.transform_apply(scale=True)
        rem = obj.modifiers.new("Voxel", "REMESH")
        rem.mode = "VOXEL"
        rem.voxel_size = st.print_voxel / 1000.0
        rem.use_smooth_shade = False
        bpy.ops.object.modifier_apply(modifier=rem.name)
        # Write millimeters: slicers read STL units as mm.
        obj.scale = (1000, 1000, 1000)
        bpy.ops.object.transform_apply(scale=True)
        path = bpy.path.abspath(self.filepath)
        if hasattr(bpy.ops.wm, "stl_export"):
            bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True, global_scale=1.0)
        else:
            bpy.ops.export_mesh.stl(filepath=path, use_selection=True, global_scale=1.0)
        bpy.data.objects.remove(obj)
        self.report({"INFO"}, f"Saved {path}")
        return {"FINISHED"}


class SC_PT_panel(bpy.types.Panel):
    bl_label = "Meshyard"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Meshyard"

    def draw(self, context):
        st = context.window_manager.sc_sandbox
        col = self.layout.column()
        col.operator("sc_sandbox.build_scene", icon="WORLD")
        col.separator()
        col.prop(st, "channel")
        col.prop(st, "category")
        row = col.row(align=True)
        row.prop(st, "query", text="")
        row.operator("sc_sandbox.search", text="", icon="VIEWZOOM")
        col.template_list("SC_UL_results", "", st, "results", st, "index", rows=8)
        row = col.row(align=True)
        row.operator("sc_sandbox.spawn", icon="IMPORT").animated = False
        sub = row.row(align=True)
        sub.enabled = starbreaker_ready()
        sub.operator("sc_sandbox.spawn", text="Spawn animated", icon="ARMATURE_DATA").animated = True
        if starbreaker_ready():
            col.label(text="Gear, doors, ramps: StarBreaker tab", icon="INFO")
        col.prop(st, "watch", icon="LINKED")
        root = package_root_for_panel(context)
        if root is not None:
            doors, in_rows = package_doors(root)
            clips = [c for c in package_clips(root) if clip_name(c[0]) not in in_rows]
            box = col.box()
            box.label(text=f"Animations: {root.get('starbreaker_package_name', root.name)}", icon="ARMATURE_DATA")
            if not clips and not doors:
                box.label(text="No clips in this export")
            if doors:
                box.prop(st, "show_doors", text=f"Doors ({len(doors)})", emboss=False,
                         icon="TRIA_DOWN" if st.show_doors else "TRIA_RIGHT")
            for label, opens, closes in doors if st.show_doors else ():
                col2 = box.column(align=True)
                col2.label(text=label)  # above the buttons: the names are long
                row = col2.row(align=True)
                for text, clip, mode in (("Close", closes or opens, "snap_last" if closes else "snap_first"),
                                         ("Open", opens or closes, "snap_last" if opens else "snap_first"),
                                         ("Play", opens or closes, "play")):
                    op = row.operator("sc_sandbox.pose", text=text)
                    op.root, op.clip, op.mode = root.name, clip, mode
            for clip, label in clips:
                row = box.row(align=True)
                row.label(text=label)
                for mode, text in (("snap_first", "Start"), ("snap_last", "End"), ("play", "Play")):
                    op = row.operator("sc_sandbox.pose", text=text)
                    op.root, op.clip, op.mode = root.name, clip, mode
        col.separator()
        box = col.box()
        box.label(text="3D print", icon="MOD_REMESH")
        box.prop(st, "print_size")
        box.prop(st, "print_voxel")
        box.operator("sc_sandbox.make_printable", icon="EXPORT")
        if st.status:
            col.separator()
            col.label(text=st.status)


class SCPrefs(bpy.types.AddonPreferences):
    bl_idname = __name__
    server: StringProperty(name="Meshyard address", default="",
                           description="Leave empty to find the running app by itself")

    def draw(self, context):
        self.layout.prop(self, "server")


CLASSES = (SCResult, SCState, SC_UL_results, SC_OT_build_scene, SC_OT_search, SC_OT_spawn,
           SC_OT_pose, SC_OT_make_printable, SC_PT_panel, SCPrefs)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.sc_sandbox = bpy.props.PointerProperty(type=SCState)
    bpy.app.timers.register(_initial_search, first_interval=1.0)


def unregister():
    if bpy.app.timers.is_registered(_initial_search):
        bpy.app.timers.unregister(_initial_search)
    if bpy.app.timers.is_registered(poll_queue):
        bpy.app.timers.unregister(poll_queue)
    del bpy.types.WindowManager.sc_sandbox
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
