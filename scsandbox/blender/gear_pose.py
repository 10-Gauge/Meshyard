"""Blender (background) script: pose a StarBreaker package with its landing gear up, its
deployable weapons out or stowed, its landed shape (wings folded) or its VTOL mode, and
write how every moved object's world transform changed.

    blender -b <package>/scene.blend --python gear_pose.py -- out.json [gear|weapons_out|weapons_in|landed|vtol|fins]

Uses the StarBreaker add-on's own animation code (the same call as its "snap" buttons).
Gear up: "retract" clips snap to their last frame, "deploy"/"extend" clips to their
first. Weapons out: "deploy" clips to their last frame, "retract" clips to their first;
weapons in the other way round. Fins (a bomb's or missile's stabilizers out): its
"deploy"/"open" clips to their last frame. Output JSON:
    {"clips": [...], "objects": {name: {"bind": 4x4, "posed": 4x4}}, ...}
with matrices in Blender world space, row-major.
"""

import json
import os
import re
import sys

import addon_utils
import bpy
from mathutils import Vector

# Ships whose "wings_deploy" ends (and "wings_retract" starts) in their landed shape (the
# export's pose), not their flight shape: the Reliant lands with its wings flat and flies
# with them upright.
LANDING_WINGS = re.compile(r"(reliant|corsair)_wings?_(deploy|retract)")
# Wing clips for an alternate flight mode, not the landed shape: the Stingray draws its
# wings in, stands the wingtip fins up and turns its tail boom.
FLIGHT_WINGS = re.compile(r"krig_s65_wing_retract")

# A clip of single landing gear legs, filed under the ship's animations and not named by any
# of its actions: the Ironclad's ".../landinggear/drak_ironclad_landing_gear_side_01_extend_a.caf",
# the Intrepid's ".../crus_intrepid_landinggear_rear_left_deploy.caf".
LEG_CLIP = re.compile(r"(?i)/[^/]*(landing_?gears?|_lg)_([a-z0-9]+_)*?(deploy|retract|extend)(_[a-z0-9]+)?\.caf$")
# a part of a landing gear, by its own name or one it hangs from
GEAR_PART = re.compile(r"(?i)landing_?gear|(^|_)lg_")
# a door or hatch of a landing gear bay (the Starlifter's "Lgear_Hatch_L_03_Geo", the
# Gladius's "BellyGearDoor_Left")
GEAR_DOOR = re.compile(r"(?i)^(?=.*(door|hatch))(?=.*(landing_?gear|(^|_)lg_|(^|_)l_?gear|gear_?(door|hatch)))(?!.*(hardpoint_|helper_|anchor))")


def leaf_swings(doors, legs):
    """How shut gear doors open that no clip moves: {part: (pivot, axis, turn)}, a quarter
    turn around the pivot along that axis (0 or 1). doors: {name: (low corner, high corner,
    {part it could turn with: that part's origin})}, legs: [(low corner, high corner)] of the legs' parts, z up.

    Only where the parts leave no doubt: two flat leaves of one size side by side, each
    hinged at its outer edge, with a leg standing through the seam between them (the nose
    gear of the F7C-M Mk I). They hang straight down then, like the F7C's own clip does it."""
    out = {}
    names = sorted(doors)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for across in (0, 1):
                left, right = sorted((a, b), key=lambda n: doors[n][0][across] + doors[n][1][across])
                (lo, hi, pivots), (lo2, hi2, pivots2) = doors[left], doors[right]
                along = 1 - across
                wide, wide2 = hi[across] - lo[across], hi2[across] - lo2[across]
                long, long2 = hi[along] - lo[along], hi2[along] - lo2[along]
                size = min(wide, wide2)
                seam = (hi[across] + lo2[across]) / 2
                if size <= 0 or max(wide, wide2) > 1.2 * size or max(long, long2) > 1.2 * min(long, long2) \
                        or min(long, long2) < size \
                        or max(hi[2] - lo[2], hi2[2] - lo2[2]) > 0.4 * size \
                        or abs(lo2[across] - hi[across]) > 0.15 * size \
                        or abs(lo[along] - lo2[along]) + abs(hi[along] - hi2[along]) + abs(lo[2] - lo2[2]) > 0.2 * size:
                    continue
                near = lambda p, l, h, edge: abs(p[across] - edge) < 0.3 * size \
                    and l[2] - 0.2 * size <= p[2] <= h[2] + 0.2 * size  # noqa: E731
                hinge = next((n for n, p in pivots.items() if near(p, lo, hi, lo[across])), None)
                hinge2 = next((n for n, p in pivots2.items() if near(p, lo2, hi2, hi2[across])), None)
                if hinge is None or hinge2 is None:
                    continue
                front, back = max(lo[along], lo2[along]), min(hi[along], hi2[along])
                through = [(l[2], h[2]) for l, h in legs
                           if l[across] < seam < h[across] and l[along] < back and h[along] > front]
                if not through or min(l for l, _ in through) > lo[2] - 0.5 * size or max(h for _, h in through) < hi[2]:
                    continue
                # the free edge goes down: the left leaf's right one, the right leaf's left one
                down = 1 if across == 0 else -1
                out[hinge], out[hinge2] = (pivots[hinge], along, down), (pivots2[hinge2], along, -down)
    return out


def quarter_turn(m, pivot, axis, turn):
    """The 4x4 m turned by 90 degrees around a line through pivot along the x (0) or y (1) axis."""
    if axis == 1:
        spin = [[0, 0, turn], [0, 1, 0], [-turn, 0, 0]]
    else:
        spin = [[1, 0, 0], [0, 0, -turn], [0, turn, 0]]
    m = [[float(m[r][c]) - (pivot[r] if c == 3 else 0.0) for c in range(4)] for r in range(3)]
    return [[sum(spin[r][k] * m[k][c] for k in range(3)) + (pivot[r] if c == 3 else 0.0) for c in range(4)]
            for r in range(3)] + [[0.0, 0.0, 0.0, 1.0]]

# a door of a bay that weapons drop from: "Bomb_Bay_Doors_Attach_Left" (Starlifter)
BAY_DOOR = re.compile(r"(?i)(bomb|missile|torpedo|weapon)s?_?bays?_(?:\w+_)?doors?(?![a-z])")

# what a door of a landing gear bay swings on, as a part of its own
GEAR_HINGE = re.compile(r"(?i)^(?=.*hinge)(?=.*(landing_?gear|(^|_)lg_|(^|_)l_?gear))(?!.*(hardpoint_|helper_|anchor))")

# the ship's own mount for a leg, not a part of it
GEAR_MOUNT = re.compile(r"(?i)hardpoint_|helper_|anchor|door|_btn_")

args = sys.argv[sys.argv.index("--") + 1:]
out_path = args[0]
kind = args[1] if len(args) > 1 else "gear"


def mat(m):
    return [[float(m[r][c]) for c in range(4)] for r in range(4)]


result = {"clips": [], "objects": {}, "error": None, "available": []}
try:
    # A Blender that has never had the add-on installed can still use the app's own copy.
    # Appended, so a copy already installed in Blender wins.
    addon_home = os.environ.get("SC_STARBREAKER_ADDON_HOME")
    if addon_home and addon_home not in sys.path:
        sys.path.append(addon_home)
    addon_utils.enable("starbreaker_addon", default_set=False, persistent=False)
    from starbreaker_addon.runtime import package_ops as po

    root = next(o for o in bpy.data.objects if o.get("starbreaker_package_root"))
    package = po._load_package_from_root(root)
    names = list(po.available_package_animation_names(package))
    # The add-on leaves out some landing gear clips that play on the ship's own skeleton:
    # the Stingray's "landinggear_deploy" (its outer wings fold up and become the gear
    # legs). They are in the package's scene.json and play by name.
    # The game tags each clip's uses: the landing gear's "Deploy" and "Retract" actions,
    # each playing a clip forward or backward. The add-on names them "fragment:<i>:<clip>"
    # in that order, and snapping one to its last frame gives the action's end state. So
    # a landing gear "Deploy" fragment ends gear down whatever its clip is called (the
    # Fury's gear clip is "VTOL_Deploy", the Prowler's "landing_mode_deploy_left").
    gear_end = {}       # "fragment:i:clip" -> mode that puts the gear down
    shut_end = {}       # "fragment:i:clip" -> mode that ends its action closed/retracted
    gear_clips = set()  # clips the game uses for the landing gear
    leg_clips = []      # clips of single legs that no landing gear action names
    vtol_clips = []     # clips the game plays for its VTOL action, whatever they are called
    turret_doors = set()    # tagged uses that open or shut the hull doors over a turret
    item_root = {}      # a mounted item's own clip -> the name of that item's root part
    sidecars = {}       # clip -> the file with its bones
    # wing clips the game's records tie to the landing gear (wingends.py): which end is the
    # landed shape, which the flight one. Where they say, a clip's name doesn't matter.
    wing_ends = {}
    here = os.path.dirname(bpy.data.filepath)
    try:
        with open(os.path.join(here, "wing_ends.json"), encoding="utf-8") as f:
            wing_ends = json.load(f).get("clips") or {}
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(os.path.join(os.path.dirname(bpy.data.filepath), "scene.json"), encoding="utf-8") as f:
            entity = json.load(f).get("root_entity") or {}
        listed = entity.get("animations") or []
        # Landing gear the game gives no resting length doesn't hold the ship up: the
        # Prowler's long wing feathers, which stay out in flight.
        result["stay_out"] = [g["bone"] for g in (entity.get("landing") or {}).get("gears") or []
                              if g.get("bone") and (g.get("spring") or {}).get("length_target") == 0]
        # Two clips can share a file name: the F7A Mk II's own "landing_gear_deploy" and the
        # old ".../hornet/f7a/landing_gear_deploy.caf" left in its folder. The game's actions
        # are matched by that name, so both look tagged, but the one listed by its bare name
        # is the ship's. The other was made for different legs and scatters them.
        # A same-named clip for another skeleton is a second half, not a stray: the F7C-M
        # Mk I's bare clip moves its legs, the one listed by path its hull and doors.
        def rigs(a):
            return {str(src.get("skeleton_path") or "").replace("\\", "/").lower() for src in a.get("sources") or []} - {""}

        own = {}
        for a in listed:
            if a.get("fragments") and "/" not in str(a.get("name") or ""):
                own.setdefault(str(a.get("name") or "").lower(), set()).update(rigs(a))
        stray = set()
        for a in listed:
            stem = re.sub(r"\.caf$", "", str(a.get("name") or "").lower().rsplit("/", 1)[-1])
            if "/" in str(a.get("name") or "") and a.get("fragments") and stem in own:
                theirs = rigs(a)
                if not theirs or not own[stem] or theirs & own[stem]:  # older exports don't say
                    stray.add(a["name"])
        listed = [a for a in listed if a.get("name") not in stray]
        names = [n for n in names if re.sub(r"^fragment:\d+:", "", n) not in stray]
        sidecars = {a["name"]: a["sidecar"] for a in listed if a.get("name") and a.get("sidecar")}
        for a in listed:
            if str(a.get("name") or "").startswith("item_") and a.get("sources"):
                path = str(a["sources"][0].get("skeleton_path") or "")
                item_root[a["name"]] = os.path.splitext(path.replace("\\", "/").rsplit("/", 1)[-1])[0]
            frags = [fr for fr in a.get("fragments") or []]
            kinds = [re.sub(r"[^a-z]", "", (fr.get("fragment") or "").lower()) for fr in frags]
            # door, ramp and canopy clips listed only here play by name too (the Railen's
            # cargo door)
            if a.get("name") and a["name"] not in names and \
                    re.search(r"(?i)(door|airlock|hatch|ramp|canopy|cockpit)\w*_(close|open|deploy|retract)", a["name"]):
                names.append(a["name"])
            # each leg's own clip, when the ship's gear clip only moves a dummy (the
            # Basher's ".../landing_gear/glsn_basher_lg_rear_left_landing_gear_retract.caf")
            if a.get("name") and a["name"] not in names and not frags and \
                    re.search(r"(?i)landing_?gear/.*landing_?gear_(deploy|retract)\.caf$", a["name"]):
                names.append(a["name"])
            elif a.get("name") and a["name"] not in names and not frags and LEG_CLIP.search(a["name"]):
                leg_clips.append(a["name"])
            # a clip the game plays for its VTOL action (the Prowler's)
            if a.get("name") and a["name"] not in names and "vtol" in kinds:
                names.append(a["name"])
            if a.get("name") and "vtol" in kinds:
                vtol_clips.append(a["name"])
            for i, fr in enumerate(frags):
                # "TurretDoorTop", "TurretDoors_Bot": the Constellations' clips for them are
                # called "top_turret_deploy" or "..._turret_doors_bot_close"
                tags = {t.lower() for t in fr.get("frag_tags") or []}
                if a.get("name") and "turret" in kinds[i] and re.search("door|hatch", kinds[i]) and len(tags & {"open", "close"}) == 1:
                    key = f"fragment:{i}:{a['name']}"
                    turret_doors.add(key)
                    shut_end[key] = "snap_last" if "close" in tags else "snap_first"
            if not a.get("name") or "landinggear" not in kinds:
                continue
            gear_clips.add(a["name"])
            # The add-on offers one clip for each use. Where the legs and the hull doors over
            # them have a clip each for "Deploy", the doors' is left out: it plays by its bare
            # name, and forward whatever its use says.
            uses = [(i, tags & {"deploy", "retract"}) for i, fr in enumerate(frags) if kinds[i] == "landinggear"
                    for tags in [{t.lower() for t in fr.get("frag_tags") or []}]]
            uses = [(i, *tags) for i, tags in uses if len(tags) == 1]
            if uses and not any(f"fragment:{i}:{a['name']}" in names for i, _ in uses):
                ends = {(tag == "deploy") != any((x.get("speed") or 1) < 0 for x in frags[i].get("animations") or [])
                        for i, tag in uses}
                if len(ends) == 1:      # its uses agree on which end has the gear down
                    gear_end[a["name"]] = "snap_last" if ends.pop() else "snap_first"
            if a["name"] not in names:
                names.append(a["name"])
            for i, fr in enumerate(frags):
                tags = {t.lower() for t in fr.get("frag_tags") or []}
                if len(tags & {"open", "close", "deploy", "retract"}) == 1:
                    shut_end[f"fragment:{i}:{a['name']}"] = "snap_last" if tags & {"close", "retract"} else "snap_first"
                if kinds[i] == "landinggear" and tags & {"deploy", "retract"} and len(tags & {"deploy", "retract"}) == 1:
                    gear_end[f"fragment:{i}:{a['name']}"] = "snap_last" if "deploy" in tags else "snap_first"
    except (OSError, ValueError):
        pass
    result["available"] = names
    plan = []
    # "landing_gear_retract", "lg_extend", the Gatac Railen's "landing_deploy" and the
    # Reclaimer's ".../reclaimer/lg_arm_deploy_main_left.caf"
    gear = re.compile(r"(?i)(landing_?gears?|(^|[_/:])lg_|gear|(^|_|:)landing_(deploy|retract|extend))")

    def is_gear_clip(n):
        return re.sub(r"^fragment:\d+:", "", n) in gear_clips

    def by_record(n):
        return re.sub(r"^fragment:\d+:", "", n) in wing_ends

    def bones_of(n):
        """The bones a clip has moves for; none when its file can't be read."""
        try:
            with open(os.path.join(here, sidecars[re.sub(r"^fragment:\d+:", "", n)]), encoding="utf-8") as f:
                return set(json.load(f).get("bones") or {})
        except (KeyError, OSError, ValueError, AttributeError):
            return set()

    def gear_plan(up):
        out = []
        for n in names:
            low = n.lower()
            if n in gear_end:
                down = gear_end[n]
                out.append((n, ("snap_first" if down == "snap_last" else "snap_last") if up else down))
                continue
            if "compress" in low or "idle" in low or "door" in low:
                continue
            if not is_gear_clip(n) and (not gear.search(low) or "wing" in low or "vtol" in low):
                continue
            if n.startswith("fragment:") and is_gear_clip(n):
                continue  # a tagged use that isn't deploy or retract (compress, idle)
            if "retract" in low:
                out.append((n, "snap_last" if up else "snap_first"))
            elif "deploy" in low or "extend" in low:
                out.append((n, "snap_first" if up else "snap_last"))
        return out

    def vtol_plan():
        # thrusters that swing down for vertical flight: "nacelles_deploy" (Starlifter, Golem,
        # RAFT), "vtol_deploy" (Paladin, Hull B, Asgard, Fury), "nacelles_open" (Starlancer),
        # "vtol_mode_deploy" (Prowler Utility); not the gear's own VTOL variants ("lg_pl_vtol")
        out = []
        for n in names:
            low = n.lower()
            if re.search(r"(^|_|:)lg_|nozzle|flare|compress|idle", low) or is_gear_clip(n):
                continue  # not the Fury's "VTOL_Deploy", which is its landing gear
            # nor the unused other half of a gear clip: the older Constellations' gear action
            # plays "nacelle_bottom_deploy" both ways, and "nacelle_bottom_retract" is left over
            half = re.sub(r"deploy|retract", lambda m: "retract" if m.group(0) == "deploy" else "deploy",
                          re.sub(r"^fragment:\d+:", "", low))
            if half != low and any(half == g.lower() for g in gear_clips):
                continue
            # also the Constellation's "rsi_constellation_nacelle_bottom_deploy"; not the
            # San'tok.yai's component hatches ("components_nacelle_left_open")
            m = re.search(r"(vtol|nacelles?)(_mode|_bottom|_top|_left|_right|_front|_rear)?(_(deploy|open|extend|retract|close))?(\.caf)?$", low)
            if not m or "component" in low:
                continue
            closing = (m.group(4) or "deploy") in ("retract", "close")
            out.append((n, "snap_first" if closing else "snap_last"))
        return out

    def vtol_action():
        """The clips of the game's own VTOL action, for a ship whose names don't give them
        away: the older Constellations open their lift fans in "turbines_deploy". Not legs or
        wings that it moves as well (the MPUV, the Talon): those have their own switches."""
        return [(n, "snap_last") for n in vtol_clips
                if not is_gear_clip(n) and not by_record(n) and not re.search(r"(?i)(^|_)(lg|legs?|wings?)_", n)]

    if kind == "gear":
        plan = gear_plan(True)
    elif kind == "landed":
        # The shape a ship takes on the ground besides its gear: the Guardian moves its
        # wings with the gear ("landing_gear_wings_deploy"), the Talon, Vanguard and Zeus
        # spread theirs for flight ("wings_deploy"), the Eclipse folds its wingtips up in
        # a clip named "aegs_eclipse_gun_bay".
        plan = [(n, ends["landed"]) for n, ends in wing_ends.items()]
        for n in names:
            low = n.lower()
            if by_record(n) or "vtol" in low or "nacelle" in low or LANDING_WINGS.search(low) or FLIGHT_WINGS.search(low):
                continue
            if re.search(r"landing_?gear_wings?_(deploy|extend|open)", low):
                plan.append((n, "snap_last"))
            elif re.search(r"landing_?gear_wings?_(retract|close)", low):
                plan.append((n, "snap_first"))
            elif re.search(r"(^|_)wings?_(retract|fold|close)", low):
                plan.append((n, "snap_last"))
            elif re.search(r"(^|_)wings?_(deploy|extend|unfold|open)", low):
                plan.append((n, "snap_first"))
            elif re.search(r"^fragment:0:aegs_eclipse_gun_bay$", low):
                plan.append((n, "snap_last"))
    elif kind == "closed":
        # doors and airlocks the export leaves open (the Gatac Railen's rear airlock):
        # close them so the hull has no hole
        # and the Railen's "exterior/gama_railen_cargo_door_close.caf", the MPUV's canopy
        # hatches ("left_hatch_deploy"), ramps and canopies left open. Not the landing
        # gear's own doors (they follow the gear) or lockers and seats inside.
        shut = re.compile(r"(?:^|_|:)(?:doors?|airlock|hatch|ramp|canopy|cockpit)(?:_(?:left|right|l|r|\d+))?"
                          r"_(close|open|deploy|retract)(?:_(?:left|right|l|r|\d+))?$")
        inside = re.compile(r"(?i)/interior/|locker|storage|inventory|seat|dash|fuel|component|elevator|shutter|cooler|relay|batter"
                            r"|landing|gear|(^|[_/:])lg_")
        for n in names:
            if n in turret_doors:
                plan.append((n, shut_end[n]))
                continue
            stem = re.sub(r"\.caf$", "", n.lower())
            m = shut.search(stem)
            if not m or inside.search(n) or is_gear_clip(n):
                continue
            if n.startswith("fragment:"):
                # a tagged use may play the clip backwards (the Gladius's "canopy_close"
                # is also its "Open" action): go by the action, or leave it to the
                # plain clip
                if n in shut_end:
                    plan.append((n, shut_end[n]))
                    continue
                if re.sub(r"^fragment:\d+:", "", n) in names:
                    continue
            if re.search(r"(?i)canopy|cockpit", n):
                continue  # canopy clips are often authored opening whatever their name: tags only
            plan.append((n, "snap_last" if m.group(1) in ("close", "retract") else "snap_first"))
    elif kind == "flight":
        # flight mode: the Stingray opens its flaps ("flap_deploy", "fap_retract") and draws
        # its wings in; ships exported in their landed shape spread their wings: the
        # Reliant's stand upright, the Corsair's spread
        plan = [(n, ends["flight"]) for n, ends in wing_ends.items()]
        for n in names:
            if by_record(n):
                continue
            low = n.lower()
            m = re.search(r"(^|_|:)(flaps?|faps?)_(deploy|open|extend|retract|close)$", low)
            if m:
                plan.append((n, "snap_first" if m.group(3) in ("retract", "close") else "snap_last"))
            elif LANDING_WINGS.search(low):
                plan.append((n, "snap_first" if low.endswith("deploy") else "snap_last"))
            elif FLIGHT_WINGS.search(low):
                plan.append((n, "snap_last"))
            elif not is_gear_clip(n) and re.search(r"(^|_|:)wings?_(deploy|extend|unfold|open)(\.caf)?$", low):
                # wings that spread for flight from a folded export: the Scorpius's,
                # the Aurora Mk II's, the Fury's
                plan.append((n, "snap_last"))
            elif not is_gear_clip(n) and re.search(r"(^|_|:)wings?_(retract|fold|close)(\.caf)?$", low):
                plan.append((n, "snap_first"))
        # the guns stay as the Weapons switch has them (the Stingray's cannons too)
    elif kind == "vtol":
        plan = vtol_plan() or vtol_action()
    elif kind == "fins":
        # A bomb or missile opens its stabilizers once dropped. The item has no other
        # moving parts, so its clips are plain: "deploy" (the Colossus and Stormburst
        # bombs: tail fins swing out, the tail and side covers slide back), "open" (the
        # Thunderball), maybe "fins_deploy" or "stabilizers_open" on others.
        for n in names:
            m = re.search(r"(?:^|_|:)(?:(?:fins?|stabili[sz]ers?|wings?|tail)_)?(deploy|open|extend|unfold|retract|close|fold)(\.caf)?$",
                          n.lower())
            if not m:
                continue
            closing = m.group(1) in ("retract", "close", "fold")
            plan.append((n, "snap_first" if closing else "snap_last"))
    else:
        # "cannons_deploy" (Alpha Wolf), "weapons_deploy" and "Missile_deploy" (M80),
        # "guns_retract", "turret_deploy", the Eclipse's "missile_01_deploy", the Hornet's
        # "missile_bay_left_open", the Lightning's "weapon_nose_left_deploy", the
        # Gladiator's "bomber_doors_open", the Sabre's "bay_doors_open"
        weapon = re.compile(
            r"(?i)(?:^|[_/:])(?:weapons?|cannons?|guns?|missiles?|missilebays?|torpedo(?:e?s)?|rockets?|turrets?"
            r"|bomb(?:er)?|bay)(?:_[a-z0-9]+){0,3}?_(deploy|retract|open|close)(?:_(?:left|right|\d+))?(?:\.caf)?$")
        not_weapon = re.compile(r"(?i)seat|enter|exit|ladder|cockpit|canopy|cargo|turret_door|operator|pilot|rack|component|locker")
        out = kind == "weapons_out"
        # Gun covers that open on their own ("weapon_left_close" on the Stingray's top wing
        # guns: the game's open-all-exterior action) stay shut when the ship has a separate
        # clip that brings its guns out; missile and bomb bays still open.
        covers = re.compile(r"(?i)(?:^|[_/:])(?:weapons?|guns?)(?:_(?:left|right|top|\d+))*_(open|close)(?:\.caf)?$")
        has_deploy = any(weapon.search(n) and not not_weapon.search(n)
                         and weapon.search(n).group(1).lower() in ("deploy", "retract") for n in names)
        for n in names:
            m = weapon.search(n)
            if not m or not_weapon.search(n):
                continue
            if has_deploy and covers.search(n):
                continue
            opening = m.group(1).lower() in ("deploy", "open")
            plan.append((n, "snap_last" if opening == out else "snap_first"))
    # The rules above read a clip's direction from its name. A tagged use can play it
    # backwards ("fragment:1:canopy_close" as the "Open" action), so flip those.
    if kind not in ("gear", "closed"):
        fixed = []
        for n, mode in plan:
            if n.startswith("fragment:") and n in shut_end and n not in gear_end:
                stem = re.sub(r"^fragment:\d+:", "", n).lower()
                says_open = bool(re.search(r"deploy|open|extend|unfold", stem))
                acts_open = shut_end[n] == "snap_first"
                if says_open != acts_open:
                    mode = "snap_first" if mode == "snap_last" else "snap_last"
            fixed.append((n, mode))
        plan = fixed
    objs = [o for o in bpy.data.objects if o.type in {"EMPTY", "MESH"}]
    bind = {o.name: o.matrix_world.copy() for o in objs}

    def moved_now():
        bpy.context.view_layer.update()
        out = set()
        for o in objs:
            b, p = bind[o.name], o.matrix_world
            if any(abs(b[r][c] - p[r][c]) > 1e-5 for r in range(4) for c in range(4)):
                out.add(o.name)
        return out

    def reset():
        for n, _ in plan:
            try:
                po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
            except Exception:
                pass
        po._restore_bind_pose(root)

    def most_moved(clips):
        """(most parts one clip moves, how far all the clips lower their parts, summed)"""
        best, drop = 0, 0.0
        for n, mode in clips:
            reset()
            try:
                po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                parts = moved_now()
                best = max(best, len(parts))
                gear_parts.update(parts)
                if parts:
                    dz = [bind[k].translation.z - bpy.data.objects[k].matrix_world.translation.z for k in parts]
                    drop += sum(dz)
                po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
            except Exception:
                pass
        reset()
        return best, drop

    gear_parts: set = set()

    def is_leg(o):
        while o is not None:
            if GEAR_PART.search(o.name) and "door" not in o.name.lower():
                return True
            o = o.parent
        return False

    legs = [o for o in objs if o.type == "MESH" and is_leg(o)]

    def leg_moves(clips):
        """How far these clips raise each landing gear leg mesh they move (meters, down is
        negative): the biggest move any one clip makes."""
        def lowest():
            return {o.name: min((o.matrix_world @ Vector(c)).z for c in o.bound_box) for o in legs}
        reset()
        bpy.context.view_layer.update()
        rest, moves = lowest(), {}
        for n, mode in clips:
            reset()
            try:
                po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                moved = moved_now()
                for k, z in lowest().items():
                    if k in moved and abs(z - rest[k]) >= abs(moves.get(k, 0.0)):
                        moves[k] = z - rest[k]
                po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
            except Exception:
                pass
        reset()
        return moves

    def legs_bend(clips):
        """Do any of these clips move a landing gear leg's parts against each other, or
        against the ship part the leg is mounted on?"""
        def places():
            bpy.context.view_layer.update()
            out = {}
            for o in legs:
                top, up = None, o
                while up is not None:
                    if GEAR_PART.search(up.name) and not GEAR_MOUNT.search(up.name):
                        top = up
                    up = up.parent
                if top is not None:
                    base = top
                    while base.parent is not None and base.parent.parent is not None and GEAR_MOUNT.search(base.parent.name):
                        base = base.parent
                    out[o.name] = base.matrix_world.inverted() @ o.matrix_world
            return out
        reset()
        rest, bends = places(), False
        for n, mode in clips:
            reset()
            try:
                po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                bends = any(abs(m[r][c] - rest[k][r][c]) > 1e-3 for k, m in places().items()
                            for r in range(4) for c in range(4))
                po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
            except Exception:
                pass
            if bends:
                break
        reset()
        return bends

    def farthest(clips):
        """How far these clips move any part (meters)."""
        far = 0.0
        for n, mode in clips:
            reset()
            try:
                po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                for k in moved_now():
                    far = max(far, max(abs(v) for v in bpy.data.objects[k].matrix_world.translation - bind[k].translation))
                po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
            except Exception:
                pass
        reset()
        return far

    if kind == "flight":
        # A ship exported with its thrusters down (the Prowler: the VTOL end of its clip
        # hardly moves a part) swings them back for flight.
        level = [(n, "snap_first" if mode == "snap_last" else "snap_last") for n, mode in vtol_plan()]
        if level and farthest(level) > max(1.0, 10 * farthest(vtol_plan())):
            plan += [c for c in level if c not in plan]

    def gear_doors():
        """{part: its door} for everything in the landing gear's doors. A door starts at
        the highest pivot that carries nothing else."""
        out, other, hinges = {}, set(), {}
        for o in objs:
            chain, door = o, False
            while chain is not None and not door:
                door, chain = bool(GEAR_DOOR.search(chain.name)), chain.parent
            if door:
                out[o.name] = o
            elif o.type == "MESH" and GEAR_HINGE.search(o.name):
                hinges[o.name] = o
        # a hinge that carries a door, and nothing else, is part of it (the Ares's)
        carries = {name: set() for name in hinges}      # hinge -> {is it a door?} for what hangs on it
        for o in objs:
            up = o.parent if o.type == "MESH" and o.name not in hinges else None
            while up is not None:
                if up.name in carries:
                    carries[up.name].add(o.name in out)
                up = up.parent
        out |= {name: o for name, o in hinges.items() if carries[name] == {True}}
        for o in objs:
            if o.name not in out and o.type == "MESH":
                while o is not None:
                    other.add(o.name)
                    o = o.parent
        tops = {}
        for o in out.values():
            top = o
            while top.parent is not None and top.parent.name in bind and top.parent.name not in other:
                top = top.parent
            tops[top.name] = top
        doors = {}
        for o in objs:
            chain = o
            while chain is not None and chain.name not in tops:
                chain = chain.parent
            if chain is not None:
                doors[o.name] = chain.name
        return doors

    def only_gear_doors(parts):
        """Are these moved parts gear doors and nothing else that shows?"""
        doors = gear_doors()
        meshes = {n for n in parts if bpy.data.objects[n].type == "MESH"}
        return bool(meshes) and meshes <= set(doors)

    def door_clips():
        """Clips that move nothing but gear doors, whatever they are called: the
        Starlifter's hatches open in a clip named "CRUS_Starlifter_Turret_Deploy"."""
        out, seen = [], set()
        for n in names:
            stem = re.sub(r"^fragment:\d+:", "", n)
            if stem in seen or is_gear_clip(n):
                continue
            seen.add(stem)
            for mode in ("snap_first", "snap_last"):
                reset()
                try:
                    po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                    if only_gear_doors(moved_now()):
                        out.append((n, mode))
                    po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
                except Exception:
                    pass
        reset()
        return out

    def open_doors():
        """{part: matrix} of gear doors that the export has shut and the gear-down end of
        the ship's clips leaves open (the Hornets'), so the legs don't stand through them.
        Only the doors: that end can fold the wings too. Each keeps its place on its
        mount as exported."""
        doors, best, shut, driven = gear_doors(), {}, {}, set()
        if not doors:
            return {}

        def size(o):
            return sum((max(c[i] for c in o.bound_box) - min(c[i] for c in o.bound_box)) ** 2 for i in range(3))

        panels = {}     # each door's meshes, without the small hinges that swing on their own
        for o in objs:
            if o.type == "MESH" and o.name in doors:
                panels.setdefault(doors[o.name], []).append(o)
        for top, meshes in panels.items():
            most = max(map(size, meshes))
            panels[top] = [o for o in meshes if size(o) >= 0.1 * most]

        def measure(clips, up):
            for n, mode in clips:
                reset()
                try:
                    po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                    bpy.context.view_layer.update()
                    for top in set(doors.values()):
                        o = bpy.data.objects[top]
                        base = o.parent
                        mount = bind[base.name] @ base.matrix_world.inverted() if base is not None and base.name in bind else None
                        put = lambda x: mount @ x.matrix_world if mount is not None else x.matrix_world.copy()  # noqa: E731
                        far = {}
                        for x in panels.get(top, []):
                            m = put(x)
                            far[x.name] = max(abs(v) for c in x.bound_box for v in m @ Vector(c) - bind[x.name] @ Vector(c))
                        driven.update(k for k, v in far.items() if v > 0.01)
                        if up:
                            for k, v in far.items():
                                shut[k] = max(v, shut.get(k, 0.0))
                        elif far and max(far.values()) > max(best[top][0].values() if top in best else [0.0]):
                            best[top] = (far, {x.name: put(x) for x in objs if doors.get(x.name) == top})
                    po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
                except Exception:
                    pass
            reset()

        measure(gear_plan(True), True)
        measure(gear_plan(False), False)
        if not any(v > 0.05 for far, _ in best.values() for v in far.values()):
            # a door clip with one end as exported (shut) opens them at the other
            clips = door_clips()
            ends = [re.sub(r"^fragment:\d+:", "", n) for n, _ in clips]
            measure([c for c, n in zip(clips, ends) if ends.count(n) == 1], False)
        out = {}
        for top, (far, parts) in best.items():
            if any(v > 0.05 and shut.get(k, 0.0) < 0.25 * v for k, v in far.items()):
                out.update(parts)
        leaves = {}
        for top, meshes in panels.items():
            for o in meshes:
                if o.name not in driven:
                    chain, pivots = o, {}
                    while chain is not None and doors.get(chain.name) == top:
                        pivots[chain.name] = tuple(bind[chain.name].translation)
                        chain = chain.parent
                    leaves[o.name] = (*box([o]), pivots)
        for part, (pivot, axis, turn) in leaf_swings(leaves, [box([o]) for o in legs]).items():
            result.setdefault("doors_swung", []).append(part)
            for o in objs:
                chain = o
                while chain is not None and chain.name != part:
                    chain = chain.parent
                if chain is not None:
                    out[o.name] = quarter_turn(bind[o.name], pivot, axis, turn)
        return out

    def box(meshes):
        at = [bind[o.name] @ Vector(c) for o in meshes for c in o.bound_box]
        return tuple(min(p[i] for p in at) for i in range(3)), tuple(max(p[i] for p in at) for i in range(3))

    def carriers_down():
        """{part: matrix} of ship parts that carry landing gear legs and that the game's gear
        action leaves somewhere else than the export: the Constellations slide their lower
        engines forward to land. Everything on such a part goes along as exported, the legs
        too, which are down already."""
        def own_place(o):
            return o.parent.matrix_world.inverted() @ o.matrix_world if o.parent is not None else o.matrix_world.copy()

        above = set()       # what the legs hang from, up to the hull
        for leg in legs:
            top, up = None, leg
            while up is not None:
                if GEAR_PART.search(up.name):
                    top = up
                up = up.parent
            up = top.parent if top is not None else None
            while up is not None and up.parent is not None and up.parent.name in bind:
                if not re.search("(?i)door|hatch", up.name):      # those are open_doors' to open
                    above.add(up.name)
                up = up.parent
        reset()
        bpy.context.view_layer.update()
        rest = {n: own_place(bpy.data.objects[n]) for n in above}
        moved = {}
        for n, mode in gear_plan(False):
            reset()
            try:
                po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                bpy.context.view_layer.update()
                for k in above - set(moved):
                    now = own_place(bpy.data.objects[k])
                    if max(abs(now[r][3] - rest[k][r][3]) for r in range(3)) > 0.05:
                        moved[k] = (bpy.data.objects[k].matrix_world @ bind[k].inverted(), n, mode)
                po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
            except Exception:
                pass
        reset()
        out = {}
        for o in objs if moved else []:
            up = o
            while up is not None and up.name not in moved:
                up = up.parent
            if up is not None:
                out[o.name] = moved[up.name][0] @ bind[o.name]
        for n, mode in sorted({m[1:] for m in moved.values()}):
            result["clips"].append({"name": n, "mode": mode, "objects": len(out), "carriers": sorted(k for k, m in moved.items() if m[1:] == (n, mode))})
        return out

    doors_open = {}
    carried_down = {}
    ground_clips = []   # the landing gear action's clips, when they move the ship but not its legs
    if kind in ("gear", "landed") and leg_clips:
        # The landing gear action can play a clip that leaves the legs alone (the Ironclad's
        # only lifts a dummy, the Intrepid has none): each leg then has clips of its own.
        named = gear_plan(True) + gear_plan(False)
        if not leg_moves(named):
            ground_clips = [(n, mode) for n, mode in gear_plan(False) if "door" not in n.lower()]
            names += leg_clips
            if kind == "gear":
                plan = gear_plan(True)

    if kind == "gear":
        # wings that the game moves along with the gear (the Zeus, Aurora Mk II and
        # Scorpius); on other ships that is the pilot's choice, the Flight mode switch
        plan += [(n, ends["flight"]) for n, ends in wing_ends.items() if ends.get("with_gear")]

    def gear_hangs_below():
        """In the export, does the gear reach below the rest of the ship? Then the export
        has its gear down, whatever the clips say (the F7C-R Mk II plays the F7A's gear
        clip, which fits its legs badly and lowers them from either end)."""
        def lowest(names):
            zs = [(o.matrix_world @ Vector(c)).z for o in objs if o.name in names and o.type == "MESH" for c in o.bound_box]
            return min(zs) if zs else None
        gear_low = lowest(gear_parts)
        hull_low = lowest({o.name for o in objs if o.type == "MESH"} - gear_parts)
        if gear_low is None or hull_low is None:
            return False
        zs = [(o.matrix_world @ Vector(c)).z for o in objs if o.type == "MESH" for c in o.bound_box]
        height = (max(zs) - min(zs)) if zs else 0.0
        return gear_low < hull_low - 0.03 * height

    if kind == "landed":
        # Most ships are exported gear down. A few (the Stingray, the Reclaimer) come gear
        # up: their landed shape puts the gear down as well. Told apart by part counts, or
        # by how far the gear drops: the Reclaimer's clips start from a rest pose that isn't
        # the export's, so both ends move its legs, but the down end lowers them much more.
        (up, up_drop), (down, down_drop) = most_moved(gear_plan(True)), most_moved(gear_plan(False))
        hangs = gear_hangs_below()
        result["gear_check"] = [up, round(up_drop, 1), down, round(down_drop, 1), hangs]
        # The Ironclad's and Basher's clips move whole legs: a handful of parts, all
        # still at rest in the export with the gear up.
        # A ship exported gear down lifts its gear going up (the Gladius: its gear-down end
        # just stretches the struts a little past the export's), so the drop test only
        # counts when going up doesn't lift much.
        # When both ends lower the gear (clips that don't fit the model's own legs: the
        # Reclaimer's rest pose, the F7C-R Mk II borrowing the F7A's clip), only an export
        # whose gear doesn't already hang below the hull is gear up.
        by_drop = down_drop > max(20.0, 1.3 * up_drop) and up_drop > -0.5 * abs(down_drop) \
            and not (hangs and up_drop > 0.5 * down_drop)
        # Gear that hangs below the hull, lifts going up and barely drops going down is
        # down already, however many rig bones the down clip touches (the Mk I Hornets,
        # Archimedes and Skylark: their deploy clips move the whole rig a little).
        already_down = hangs and up_drop < 0 and abs(down_drop) < 20.0
        if not already_down and ((down > 20 and (up * 4 < down or by_drop))
                                 or (up == 0 and down > 0 and down_drop > 0.3)):
            plan += gear_plan(False)
            result["gear_down"] = True
            # The down end can move much more than the up end and still start from legs that
            # are out: the Clipper and Talon fold their wings as they land. Raising the gear
            # lifts such legs well clear, and on a ship really exported gear up it doesn't.
            lifts = leg_moves(gear_plan(True))
            result["legs_lift"] = len(lifts) * 4 >= len(legs) > 0 and sum(lifts.values()) > 0.1 * len(lifts)
            # Legs that no clip bends stay where the export has them. When their own clips
            # aren't in the export (the Prowler's feet), the legs are out all along.
            if legs and not result["legs_lift"] and not legs_bend(gear_plan(True) + gear_plan(False)):
                result["legs_lift"] = True
            result["leg_check"] = [len(legs), len(lifts), round(sum(lifts.values()), 1)]
        else:
            # The legs are down already, but the action still shapes the ship for the
            # ground: the Apollo folds its belly fins and antennas.
            plan += ground_clips
            doors_open = open_doors()
            carried_down = carriers_down()

    def play(n, mode):
        """Put a clip on the ship; returns the parts it moved. A mounted item's own clip
        only moves that item: the add-on matches bones by name, and the Ironclad's docking
        door took hold of a ladder door's hinge ("anim_hinge" for "anim_hinge_02")."""
        def spot(o):
            return tuple(o.location), o.rotation_mode, tuple(o.rotation_quaternion)

        # (missile racks keep the clips of their neighbors, which they share)
        item = str(item_root.get(re.sub(r"^fragment:\d+:", "", n)) or "").lower() if kind == "closed" else ""
        tops = set()
        for o in objs if item else []:
            low = re.sub(r"[._]\d{3}$", "", o.name).lower()
            if low == item or low.endswith("_" + item):
                # the item starts at the anchor its root hangs from
                anchor = o.parent if o.parent is not None and re.search(r"_anchor([._]\d+)?$", o.parent.name) else o
                tops.add(anchor.name)

        def inside(o):
            while o is not None and o.name not in tops:
                o = o.parent
            return o is not None

        others = {o.name: spot(o) for o in objs if not inside(o)} if tops else {}
        po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
        for name, was in others.items():
            o = bpy.data.objects[name]
            if spot(o) != was:
                o.location, o.rotation_mode, o.rotation_quaternion = was
        return moved_now()

    def in_bay_door(o):
        while o is not None and not BAY_DOOR.search(o.name):
            o = o.parent
        return o is not None

    def shifts(n, mode):
        """{mesh: how far this end of the clip takes it (meters)}, and every part it moves"""
        reset()
        try:
            parts = play(n, mode)
            return {k: max(abs(v) for c in bpy.data.objects[k].bound_box for v in
                           bpy.data.objects[k].matrix_world @ Vector(c) - bind[k] @ Vector(c))
                    for k in parts if bpy.data.objects[k].type == "MESH"}, parts
        except Exception:
            return {}, set()
        finally:
            reset()

    def made_for_another(n):
        """Does a clip put its parts far from where the export has them at both ends? It was
        made for another item whose parts share their names: the Starlifter's
        "turret_main_deploy" swaps the guns of its remote turrets around. A weapon's own clip
        has one end at or near the export. (Launchers with a clip for each missile are left
        alone: those carry on from one another.)"""
        if re.match(r"item_|.*missile_\d", n, re.I):
            return False
        near, far = sorted(max(shifts(n, mode)[0].values(), default=0.0) for mode in ("snap_first", "snap_last"))
        return near > 0.5 and near > 0.8 * far

    def other_bay_doors(opened):
        """Clips that open a weapon bay's other door under a name that has nothing to do with
        it: the Starlifter's right bomb bay door opens in "Bomb_Bay_Right_Deploy", its left one
        in "nacelles_retract" (StarBreaker 0.3.2 mixes up clip names). Such a clip moves
        nothing but bay doors that no weapon clip moves, as far as the door it matches."""
        doors = {o.name for o in objs if o.type == "MESH" and in_bay_door(o)}
        moved = set().union(*(parts for _, _, parts in opened)) if opened else set()
        far = [max(m.values()) for m, _ in (shifts(n, mode) for n, mode, parts in opened if parts & doors)
               if m and set(m) <= doors]
        out = []
        if not any(f > 0.05 for f in far) or doors <= moved:
            return out
        for n in names:
            if is_gear_clip(n) or any(n == c[0] for c in opened):
                continue
            for mode in ("snap_last", "snap_first"):
                m, parts = shifts(n, mode)
                if m and set(m) <= doors and not parts & moved and any(abs(max(m.values()) - f) < 0.1 * f for f in far if f > 0.05):
                    out.append((n, mode, parts))
                    moved |= parts
                    break
        return out

    # Clips overlap (a retract, and extend fragments that also carry the doors), and
    # applying one after another lets a later clip undo an earlier one. Try each alone,
    # keep the one that moves the most parts, then add any that move other parts.
    tried = []
    for n, mode in plan:
        reset()
        try:
            tried.append((n, mode, play(n, mode)))
        except Exception as e:  # one bad clip shouldn't stop the others
            result["clips"].append({"name": n, "mode": mode, "error": str(e)})
    reset()
    if kind.startswith("weapons"):  # not a gear door clip under a weapon's name (the Starlifter)
        tried = [t for t in tried if not only_gear_doors(t[2])]
        # nor the VTOL clip under one: the Starlifter's "Weapon_Retract" swings its wings
        def shown(parts):
            return {k for k in parts if bpy.data.objects[k].type == "MESH"}

        vtol = []
        for n, mode in vtol_plan() if tried else []:
            for end in (mode, "snap_first" if mode == "snap_last" else "snap_last"):
                try:
                    po.apply_animation_mode_to_package_root(bpy.context, root, n, end)
                    vtol.append(shown(moved_now()))
                    po.apply_animation_mode_to_package_root(bpy.context, root, n, "none")
                except Exception:
                    pass
                po._restore_bind_pose(root)
        tried = [t for t in tried if not any(v and len(v & shown(t[2])) > 0.9 * len(v | shown(t[2])) for v in vtol)]
        tried = [t for t in tried if not made_for_another(t[0])]
        if kind == "weapons_out":
            tried += other_bay_doors(tried)
    taken, moving = set(), []
    # going up, the gear's own clips come before the wings that follow it
    for n, mode, parts in sorted(tried, key=lambda t: (kind == "gear" and by_record(t[0]), -len(t[2]))):
        # The game plays every clip of its landing gear action at once: the older
        # Constellations raise their lower engines in one and fold the legs under them in
        # another. The legs move in both, so parts don't tell; clips without a bone in common
        # don't undo each other.
        bones = bones_of(n) if kind == "gear" and (is_gear_clip(n) or by_record(n)) else set()
        together = bool(parts & taken) and bool(bones) and all(b and not (b & bones) for b in moving)
        if parts and (together or not (parts & taken)):
            play(n, mode)
            taken |= parts
            moving.append(bones)
            clip = {"name": n, "mode": mode, "objects": len(parts)}
            if together:
                clip["layered"] = True
            if kind == "closed" and n in turret_doors:   # these open again with the weapons out
                result["turret_doors"] = sorted({*result.get("turret_doors", []), *parts})
            root_part = item_root.get(re.sub(r"^fragment:\d+:", "", n))
            if kind == "closed" and root_part:
                clip.update(root=root_part, parts=sorted(parts))  # see gear.keep_mounts
            result["clips"].append(clip)
    if kind == "landed" and result.get("gear_down"):
        # Gear down on a ship exported gear up: the ship's own clip (the Stingray's wing
        # fold) and the gear items' extend clip overlap, but both end gear down. Lay the
        # gear's own clips on top so the struts extend instead of staying compressed.
        base = lambda n: re.sub(r"^fragment:\d+:", "", n).lower()  # noqa: E731
        used = {base(c["name"]) for c in result["clips"]}
        for n, mode, parts in tried:
            if parts and base(n) not in used and (n, mode) in gear_plan(False):
                po.apply_animation_mode_to_package_root(bpy.context, root, n, mode)
                used.add(base(n))
                result["clips"].append({"name": n, "mode": mode, "objects": len(parts), "layered": True})
    bpy.context.view_layer.update()
    for o in objs:
        if kind in ("gear", "landed") and in_bay_door(o):
            continue  # the Starlifter's gear clip opens a bomb bay door too: that's for the Weapons switch
        b, p = bind[o.name], o.matrix_world
        if any(abs(b[r][c] - p[r][c]) > 1e-5 for r in range(4) for c in range(4)):
            result["objects"][o.name] = {"bind": mat(b), "posed": mat(p),
                                         "source": str(o.get("starbreaker_source_node_name", "") or "")}
    for name, m in doors_open.items():
        if name not in result["objects"]:
            o = bpy.data.objects[name]
            result["objects"][name] = {"bind": mat(bind[name]), "posed": mat(m),
                                       "source": str(o.get("starbreaker_source_node_name", "") or "")}
    for name, m in carried_down.items():
        if name not in result["objects"]:
            o = bpy.data.objects[name]
            result["objects"][name] = {"bind": mat(bind[name]), "posed": mat(m),
                                       "source": str(o.get("starbreaker_source_node_name", "") or "")}
    if doors_open:
        result["doors_open"] = sorted(doors_open)
        result["clips"] = result["clips"] or [{"name": "landing gear doors", "mode": "snap_last", "objects": len(doors_open)}]
    # every object's bind position, to align Blender's axes with the GLB's
    result["anchors"] = {o.name: [float(v) for v in bind[o.name].translation] for o in objs}
except Exception as e:
    import traceback
    result["error"] = traceback.format_exc()
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(result, f)
print("GEAR_POSE_DONE", len(result["objects"]), "moved;", result["error"] or "")
