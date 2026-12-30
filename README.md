# Meshyard

Browse the vehicles, weapons, props and armor inside a game you own, look at them in 3D, and turn them into something you can print or open in Blender.

Meshyard reads the packed data files that CryEngine games ship with (`.p4k` archives holding `.cgf`, `.cga` and `.skin` models). Point it at a game's data file, or let it find one for you, and it builds a searchable list of everything inside.

![The Browse page with the Kruger S-65 Stingray selected: Stingray search results on the left, the ship in the middle in its red and dark grey stock paint with landing gear up, weapons deployed and flight mode on, and its details, paint, landing gear, weapons, VTOL, flight mode and 3D print settings on the right](docs/images/app-browse.png)

It runs on your own PC against your own copy of the game. It only ever reads the game's data file. It doesn't talk to any game servers, and it never touches the game client or its anti-cheat.

## Personal use only

The models, textures, names and logos inside a game belong to the company that made it. Everything you view, print or export with Meshyard is for your own personal use. Don't share, upload or sell the files you export, or prints made from them, online or anywhere else. The app asks you to agree to this the first time you open it.

## Supported games

| Game | Data file | What works |
|------|-----------|------------|
| CryEngine Games | `Data.p4k`, with one folder per build (LIVE, PTU and so on) | Everything in this README: the full item list, paints, landing gear and other moving parts, characters, printing and export |

The game menu at the top of the window picks which kind of game to read. Next to it, **Find data files** looks through the usual game folders on every drive and lists every CryEngine data file it finds, so you can pick the one to browse or point it at one yourself. The app also runs that search on its own the first time it starts, so most people never need to touch it.

## Getting started

Grab **[Meshyard.exe](https://github.com/10-Gauge/Meshyard/releases/latest/download/Meshyard.exe)** and double-click it. There's no installer. It's around 200 MB, and the tools it uses to read game files come inside it.

The one thing it doesn't bring along is [Blender](https://www.blender.org/download/). Browsing, previews, 3D printing and most exports work fine without it. You only need it for the landing gear, weapon, VTOL and flight mode switches, for FBX, USDZ and `.blend` export, and for the sandbox. It's free. If the app can't find Blender, it tells you on first launch and gives you a download link. After that a note stays at the top of the window, with a **Check again** button for once you've installed it.

Windows SmartScreen will probably complain the first time because the exe isn't code-signed. Click *More info*, then *Run anyway*.

Every time you open the app it checks GitHub for a newer version. If there is one, a bar at the top says so. Click **Update now** and it downloads the new exe, swaps it in and restarts.

The first launch takes a little longer than usual:

1. It unpacks its tools into `%LOCALAPPDATA%\Meshyard\tools`. That takes a few seconds and only happens once per version.
2. It finds your game (see [Finding your game](#finding-your-game) below). If it can't, click **Find data files** at the top of the window. It lists every CryEngine data file it can find, and **Browse…** lets you pick one yourself.
3. It reads the game's item database and builds a search index. Give it a few minutes. This happens once per patch, and after that searching is instant.

## Using it

The pages down the left side are **Browse**, **Characters**, **Blender sandbox** and **Settings**.

### Browse

Search for anything by name, filter by category, and click a result to load it in the 3D view. Vehicles that come with liveries get a **Paint** list: pick one and the viewer, and anything you export from there, shows it in that paint. Liveries come through whole: each panel takes the color the livery gives it, metallic paints look metallic, and camo and stripe patterns show on the hull. The first time you pick a paint on a vehicle the app reads its liveries from the game, which takes a few seconds. A few liveries that use unusual material setups aren't supported yet. Drag to orbit, scroll to zoom, double-click to reset the camera. **Preview** loads a quick, lighter version; **Full detail** loads the real thing with all its textures.

Vehicles with guns, mining lasers or missile racks also get a **Weapon loadout** section. It has a list for each weapon on the vehicle, including the ones on gimbals and turrets, and each list offers every other item of the same type and size from the game. Swap one and the viewer shows it, and prints and exports use it too. **Back to the default loadout** puts the stock weapons back. The first swap of each weapon takes a few seconds while the app exports it.

If you have more than one build of a game installed (a live build and a test build, say), switch between them with the box at the top. They're indexed separately, so they never get mixed up.

For vehicles there are four switches in the panel on the right:

- **Landing gear** shows the vehicle with its gear up and the gear doors shut, taken from its own retract animation. The first time you do it for a vehicle it takes 10 to 30 seconds; after that it's instant. Some vehicles change shape on the ground, folding their wings or moving engines with their gear, and the app shows that shape with the gear down once you've raised the gear on that vehicle once.
![A ship in the 3D view with its landing gear down, seen from the front](docs/images/gear-down.png)

*A ship in its stock paint with the landing gear down.*

- **Weapons** shows deployable guns out, like hidden cannon pods or folding missile racks. Vehicles with fixed guns just say so.
- **VTOL mode** swings the thrusters down for vertical flight. Vehicles without one just say so.
- **Flight mode** shows vehicles that fly in a different shape, with wings drawn in, spread out or stood upright.

All of them carry through to prints and exports, and you can use them together.

### 3D printing

First pick a size. You can give it either a **Scale** like 1:500 or a **Longest side** in millimeters, and the app fills in the other one from the model's real size in the game. If you're printing a fleet, set the scale once: it sticks as you move from one model to the next, so a small fighter and a large capital ship come out at the right size next to each other.

Click **Export printable file** and you get a single watertight 3MF or STL that drops straight into your slicer. Behind the scenes it does the cleanup you'd otherwise spend an evening on in Blender:

- Removes collision meshes, low-detail copies and shields.
- Cuts the panel details into the hull. Most panel lines, bolts, vents and hatches in the game are drawn on thin decals with a height map, and the gaps around doors are only a few millimeters wide on the real ship, so in a scale model they'd all disappear. The app works out where they show and cuts them in. A resin print gets all of them, hair-thin. A 0.4 mm nozzle would draw the same lines about five times too wide. On engines, guns and landing gear that looks right, so bare metal parts that are full of details keep every pipe, rib and bolt. Painted panels would look scratched, so wings and hull only get the main lines: long panel lines and hatch outlines, evenly spaced, one nozzle wide and shallow. Small shapes there come in once the print is large enough to show them at their real size. Turn off **Panel details** if you want a smooth hull.
- Seals the gaps between hull panels and fills the inside so you get one solid body, no matter how messy the game mesh is.
- Thickens anything too thin to print, like antennas, gun barrels, wings and fins. The default minimum is four nozzle widths, so 1.6 mm for a 0.4 mm nozzle, whichever way up you print it. Wings and fins grow evenly on both sides, and a thin skin over a hollow grows on the inside where it doesn't show. Cables and struts become smooth round rods, and where one runs close beside another part it thins out instead of filling the gap, so the two stay apart as far as they do on the real ship. **Find thin parts…** lists them at your chosen size, in case you'd rather make one thicker or leave it off and use brass rod instead.
- Places it on the bed, Z up.

![A ship exported at 300 mm with a separate peg stand and name plate, opened in 3D Builder](docs/images/print-export.png)

*A ship exported at 300 mm, with the peg stand and a name plate showing its maker's logo.*

**Material** is *Filament (FDM)* or *Resin*. A resin printer shows much finer detail, so for resin the surface follows the game model to within about 0.05 mm: edges stay sharp, small gaps between parts stay open, every panel line comes out hair-thin, and only parts under 0.4 mm get thickened. Picking one fills in the detail and strength settings to match, and the app remembers what you change for each.

**Detail** is the finest detail of the surface: 0.2 mm is a good default for FDM, 0.3 to 0.4 mm is fine for a quick print, and 0.05 mm suits resin. Flat panels get a few large triangles and the small ones go where there's something to show, which keeps files small enough for your slicer. Very large models get up to 4 million triangles.

**Paint colors** (3MF only) paints the print for a multi-color printer. Pick how many filaments you have, from 2 to 16, and the export colors every surface from the model: hull, trim, canopy and markings, reduced to that many colors. In Bambu Studio, import it into a project (File > Import, or Ctrl+I) and Bambu offers to match its colors to your filaments. Opening it as a project instead brings it in without the colors. The app lists the colors and names the closest Bambu PLA Basic color for each, so you know which spools to load. Windows always get a color that stands out from the hull around them, even black glass on a black ship. A small part in a color none of your filaments come close to, like a red hose on a green ship, takes the color of what's around it instead of a wrong one. The app names those colors after the export, and with a few more filaments they show as they are. Pick a **Paint** first and the print comes out in that livery, camo and stripes included. A camo needs a filament for each of its colors, so pick 6 or more for those. On very small prints, a pattern too fine for the nozzle comes out as its average color.

Paint lines are cut right through the mesh where the color changes, so edges come out clean instead of following the triangles. They run where you'd see them on the game model, looking straight at that spot, so a recessed slot keeps its width. Each line is also smoothed out over the smallest paint detail, so a canopy edge or panel line prints as one clean stroke instead of wobbling or stair-stepping, and corners stay corners. A long thin stripe, like the ribs on a fin, is kept whole and never narrower than one and a quarter nozzle widths (0.5 mm for a 0.4 mm nozzle). That's as fine as Bambu Studio's Arachne wall generator prints cleanly, so slice with Arachne: it's under Quality > Wall generator. A finished Bambu Studio project from the app already has it switched on, but when you import a 3MF into a project of your own, you pick it yourself. The classic generator can leave gaps in the finest lines. It grows toward the side that has room, so it doesn't cover a line next to it or squeeze out a small panel it frames. One far too thin for the scale is left out from end to end, and so are bars that would cover up the whole window or hatch behind them. Hoses and cables too thin for a color of their own take the color of the part they run over, so they don't cut into its outline. Where a model has the same colors left and right, so does the print. Slicers only change color at a corner of a layer's outline, and on a smooth hull they pick one up to 0.2 mm away, a different one on every layer, which is where jagged paint edges come from. So every paint line also gets a ridge 0.015 mm high, far too small to see or feel, that gives each layer a corner in the right spot. **Smallest paint detail** sets how small a color patch can be before it takes the color around it. The default of 0.5 mm keeps everything a 0.4 mm nozzle can print and clears specks where one hull layer peeks through another. Go up to 1 or 2 mm for even cleaner panels, or pick Keep all to hold on to tiny lights and decals.

### Printing in pieces

Thin barrels and long supports don't mix: the barrel usually snaps when the support comes off. Under **Pieces**, pick what prints on its own:

- **Turrets separate** takes off the real turrets, guns and all, and lays them right on the plate.
- **Turrets and single guns separate** also takes off guns that sit on a hardpoint of their own.
- **Kit** adds missile racks, tool arms and landing gear.

**Large engines separate** works with any of these. Engines that stand out on both sides of the ship, like the ones on the Cutter or the Cutlass Black, come off with their housings and pin back on, so the hull prints with less support under it. Guns and turrets that sit on such an engine go with it. Engines sunk into the hull stay where they are.

Point defense turrets always print as part of the hull, and so does anything built into it. **Choose what comes off** lists the turrets, guns, racks, gear and large engines on the ship, so you can split one off, keep it on the hull or leave it out of the print. Anything too small or too thin to hold a pin stays on the hull, and the result says so.

Each part is cut off flat at its neck, the narrowest spot where it meets the hull, and the hull keeps its own shape underneath. A turret's pin sits on the point it turns on in the game, so you can glue it on facing another way for a scene, as far as nothing on the hull is in its way.

Every piece gets a pin hole with a matching hole in the hull. Bigger joints use printed pins that come on the plate with the parts, with a spare of each size. Small ones take a short piece of 1.75 mm filament, and a large engine gets two pins where there is room, so it can't turn. A small gun with no room for a pin has a little peg of its own instead, so if a gun ever breaks you can print just that one again. The result lists what you need. The holes are a little wider than the pins, by an amount that suits your nozzle size, and shaped so that no support ends up inside them. The pins slide in by hand, and a drop of glue keeps them there.

**Cut the hull to fit my printer** is for prints bigger than the plate. Pick your printer (the Bambu Lab ones are listed) or type in its build volume, and choose how the hull prints: horizontal, vertical, or at 45 degrees, nose up or down. The hull is then cut into as few pieces as will fit, evenly left and right, with pins to line them up. Each piece stands on its flat cut wherever that prints better, so the back half of a ship printed nose up comes out nose down. A cut moves a little along the ship, by up to 5% of its length, when that keeps the end of a gun or an engine whole.

The pieces are cut after painting, so every one keeps its colors, right up to the edges of a cut. Inside those edges a cut face is all one color, which saves filament changes. If Bambu Studio is installed on the same PC, a 3MF comes out as a finished project for your printer, with each hull piece on its own plate and the small parts sharing one. Open it with File > Open Project (don't import it). It comes with supports switched on, because nearly every ship needs some, and with the Arachne wall generator, which prints fine paint lines best. Without Bambu Studio you get a folder with one 3MF per plate. A stand is only ever built for the hull, with one set of sockets.

Some other options worth knowing:

- **Stand.** *Separate stand, pegs into a socket* prints a base and post, and cuts a matching socket under the model so you can print it flat and press it on. The other option fuses the stand to the model. The app puts the peg under the model's balance point on a broad part of the underside, clear of fins. The viewer shows where it will go, as an orange socket and a see-through post, and follows along when you change **Peg forward** or **Peg right** to move it somewhere else. Turn on **Show on stand** to see the whole model sitting on the stand those settings make, seen from the stand's front: base, post height, incline and tilt included. The front edge (where the name plate goes) shows lighter, with FRONT on the floor in front of it. A few seconds after you change a setting, the viewer swaps in the exact stand the export will build: plate, lettering, logo, posts and colors. Click **Refresh stand** to build it again right away after changing the plate text, logo, colors or base size.
- **Base.** *Round*, or *Rectangle with name plate*. The name plate has a sloped front with raised lettering: the name, an optional smaller second line (a nickname, a motto, a date), and the maker's logo from the game files embossed beside the text. Lettering and logo stand on a thin foot in the base's color, so the narrow gaps in a logo don't fill up with the logo's color when it's sliced. Turn on **Scale on the plate** to add the print scale too, like 1:85.
- **On the stand, the nose points to the right** when you face the stand's front (the name plate side), with the right wing toward you.
- **Base width** and **Base depth** set the base size (0 sizes it from the model). **Posts** adds a second post, fore and aft, for long or heavy prints. The note under the stand settings says how far the model's balance point sits inside the base edge, and warns if it would tip over.
- With **Paint colors** on, **Base color**, **Peg color**, **Logo color**, **Text color** and **Second line color** pick the stand's filaments from the Bambu PLA Basic colors. The peg color covers the whole post that holds the model up. Pick *Clear* and load a clear filament in that slot to make the model look like it floats. They're added to the 3MF's filament list, reusing a model color that matches.
- **Incline** lifts the nose (negative dips it). **Tilt** banks the model: positive drops the right wing toward the front of the stand, negative drops the left wing away from it. The socket still comes out full depth at any angle.

![A ship on its stand in the 3D view, seen from the stand's front: landing gear up, weapons deployed, a black rectangular base with the maker's logo and the name in white, inclined 10 degrees and tilted 15 degrees](docs/images/show-on-stand.png)

*Show on stand: gear up and weapons deployed, on a black name plate base with the logo and name in white, at 10° incline and 15° tilt.*

![An example export of the ship above as a pre-painted Bambu 3MF: the ship in its filament colors and the separate black stand with the white logo and name, side by side on the build plate](docs/images/painted-3mf.png)

*An example export of the model shown on its stand above, with the same settings. It's a Bambu 3MF that comes pre-painted: the model is split into four filament colors taken from the livery picked in the **Paint** list (here the stock paint), and the stand prints in black with the logo and name in white. Import it into a Bambu Studio project and Bambu matches each color to a filament. Exported at 150 mm (1:142).*

- **Hollow walls** for resin prints. Remember to add drain holes in your slicer.
- **Separate parts (kit)** gives you every part as its own body instead of one solid, for painting or building it up like a model kit.

Finished files go to `%LOCALAPPDATA%\Meshyard\exports`, and **Show in folder** takes you straight there. A percentage shows how far a print export is. Export the same thing twice and the second file gets a (1) after its name, so nothing you made earlier is replaced.

Every print export is also written to a log (`print-log.csv` in the same folder), so you can always look up what scale you printed something at. The print panel shows when you last printed the selected item and at what scale, and **Print history…** lists everything. From the command line it's `meshyard prints`.

### Exporting models

**Export 3D model** writes the full model with textures as GLB, glTF, OBJ, Collada, PLY, STL or 3MF, and through Blender as FBX, USDZ or a `.blend` file. GLB, glTF, OBJ, DAE, FBX, USDZ and `.blend` keep the game's units (meters) and orientation. STL, 3MF and PLY come out in millimeters with Z up, which is what slicers and CAD programs expect.

### Characters

The character builder puts a figure together from the armor and clothing in the game. Pick a male or female body and a head, then whatever you want them wearing: undersuit, helmet, torso, arms, legs, clothing, hair. Click **Build character** and the print and export panels work on the figure just like they do on a vehicle. For a figure, the size is its height (75 mm is a good place to start) and it stands right on the stand's base, with no post. An attached stand prints as one piece with the figure. A separate one has pins hidden in the feet, or a flat base to glue the figure to when the feet are too small for pins.

**Pose** has five options: standing with arms at the sides, aiming (standing or kneeling), and low ready (standing or kneeling). **Weapon** picks what they're holding, from every hand-held gun in the game, plus all their skins.

The poses come from the game itself. Each gun is held the way the game holds that type of weapon, using the game's own animations:

- Rifles, SMGs, shotguns, snipers, LMGs and grenade launchers get the rifle stance.
- Pistols get a two-handed stance.
- Heavy weapons and rocket launchers sit on the shoulder.
- The gun sits in the hand where the game puts it, and the other hand goes to that gun's own grip point.

Low ready holds the gun lowered across the body, stock at the chest and muzzle down to the left. Arms at the sides is the game's standing idle, with a rifle hanging down the back stock up, a heavy weapon hanging muzzle up on the right, or a pistol holstered on the thigh.

A few weapons don't have proper game animations, so they use a stance we built by hand. Every skin of a gun is held exactly like the base gun.

### Blender sandbox

Open the sandbox and Blender starts with a test scene: a ground grid, a sun, a camera and a 1.8 m figure for scale. Back in the app, choose **Spawn in Blender sandbox** on any asset and it appears in the scene, standing on the ground with the view centered on it. Anything you spawned before opening the sandbox loads too. In Blender, press `N` and open the *Meshyard* tab to search for more, or untick **Spawn from Meshyard** to stop new models coming in.

**Spawn animated** brings a vehicle in with its animations, so you can work the landing gear, cargo doors, ramps and canopies from the *StarBreaker* tab.

Keep the app open while you use the sandbox. Blender talks to it to fetch the models.

The sandbox runs in the Blender you have installed. When you open it, the app adds two add-ons to that Blender: its own, and StarBreaker's.

## Finding your game

The app checks these places, in order:

1. Any game data you've picked yourself with **Find data files**, or under **Settings > Game**.
2. Game launchers' own settings and logs, which record where they installed their games.
3. If none of that turns anything up, it looks a few folders deep in the usual game folders on every drive from C: to Z: (the drive itself, Program Files, Games, and Steam and Epic libraries) and remembers what it finds.

When a game keeps several builds side by side (a live build and test builds), the app picks up each one. Most builds carry a small manifest file that says exactly which build it is. That's how the app notices a new patch and rebuilds its index for you, in the background, without being asked.

## When a patch lands

Usually you don't need to do anything. The new build is picked up and indexed on its own, and old caches are cleared out (two builds per channel are kept).

If a big patch changes the game's file formats and something stops working, go to **Settings > Tools** and click **Download or update** to get the newest StarBreaker and cgf-converter. Once you've updated a tool that way, the app keeps your newer version.

## Where things live

Everything the app writes goes in `%LOCALAPPDATA%\Meshyard`: settings, the tools, the search index for each build, cached models, and your exports. Versions before 1.7.0 used `%LOCALAPPDATA%\sc-sandbox`, and the first time a newer version starts it moves everything over, settings and all. Delete the Meshyard folder and you're back to a clean start. Nothing is written anywhere else, and nothing in your game folder is ever changed.

## The tools behind it

The app stands on the shoulders of some excellent free tools. StarBreaker and cgf-converter are included unchanged, each with its license and a note pointing to its source code. Blender is the one you install yourself.

| Tool | What it does here | License |
|------|-------------------|---------|
| [StarBreaker](https://github.com/diogotr7/StarBreaker) | Reads `.p4k` archives and the game database inside them, and exports vehicles with their loadouts. Its Blender add-on decodes the landing gear and weapon animations. | MIT |
| [cgf-converter](https://github.com/Markemp/Cryengine-Converter) | Converts single model files, character skeletons and animation files | GPL-2.0 |
| [Blender](https://www.blender.org) (not included) | The sandbox, the landing gear, weapon, VTOL and flight mode switches, and the FBX, USDZ and `.blend` exports | GPL-3.0 |
| [three.js](https://threejs.org) | The 3D view | MIT |

## Thanks

A big thank you to **Subproxy** and **Zultek** for testing Meshyard and sending feedback. The app is better for it.

## For developers

Clone the repo and run the setup script. You'll need Python 3.10 or newer.

```powershell
git clone https://github.com/10-Gauge/Meshyard
cd Meshyard
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

That sets up a virtual environment and downloads StarBreaker and cgf-converter. After that you can run the browser version with **Meshyard.cmd** (it opens in your web browser at http://127.0.0.1:8765), or use the command line:

```text
meshyard installs                          list the game builds found and whether each is indexed
meshyard update [-c PTU | --all]           index the current build
meshyard search fighter [-c PTU]           search the index
meshyard model <entity> --out model.glb    export a model as GLB
meshyard print <name> --size 200           printable 3MF, 200 mm long
meshyard print <name> --scale 100          printable 3MF at 1:100
meshyard print <name> --material resin     finer detail, for a resin printer
meshyard print <name> --mode parts --format stl    one STL per part
meshyard print <name> --stand peg --list-thin      list parts too thin to print at that size
meshyard print <name> --pieces turrets --stand peg    turrets on their own plate, pinned back on
meshyard print <name> --engines --stand peg    large engines on their own too
meshyard print <name> --scale 100 --fit --printer H2C    cut to fit the printer, one piece per plate
meshyard print <name> --list-items         list the turrets, guns, racks and engines that can come off
meshyard print my_model.glb --glb          make any GLB printable
meshyard export <name> -f fbx              FBX, OBJ, glTF, DAE, USDZ and so on
meshyard blender install | open            set up or open the Blender sandbox
meshyard tools update                      update StarBreaker and cgf-converter
meshyard schedule --time 09:00             re-index every day with Task Scheduler
meshyard config show | set KEY VALUE       settings (%LOCALAPPDATA%\Meshyard\settings.json)
```

If your game is somewhere unusual, tell it where: `meshyard config add-root "D:\Games\<game folder>"`.

### How it fits together

The desktop app (`desktop/`, C# and WinUI 3) is a front end. The real work happens in a Python engine (`scsandbox/`) that the app starts in the background and talks to over localhost. The 3D view is a three.js page in a WebView2 panel. When you close the window, the engine stops too.

- `installs.py` finds games and works out which build each one is.
- `catalog.py` builds the search index.
- `models.py` exports models, and `gear.py` poses landing gear, weapons, folded wings, VTOL and flight mode.
- `printprep.py` is the print pipeline. `split.py` cuts a print into pieces, `cutfaces.py` paints the faces a cut leaves, and `bambu.py` writes Bambu Studio projects.
- `characters.py` and `rig.py` build and pose figures.
- `server.py` and `web/` are the API and the viewer.
- `blender/` holds the sandbox add-on.

The command templates for StarBreaker and cgf-converter live in `settings.json` under `commands`. If a tool renames a flag, you can fix it there without touching the code.

### Building the exe

You'll need the [.NET 10 SDK](https://dot.net). Then run:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
```

That builds the engine with PyInstaller, publishes the app as a single file, and adds the tools to the end of it. `packaging\bundle_tools.py` collects the tools, which are the latest StarBreaker and cgf-converter releases. Two switches change what goes in:

- `-WithBlender` puts a portable Blender inside as well. That adds about 400 MB. It's downloaded from blender.org or one of its mirrors, checked against Blender's published checksum, and cached in `build\cache`.
- `-NoTools` leaves the tools out altogether, and the app downloads StarBreaker and cgf-converter on first run instead.

GitHub Actions runs the tests and builds the exe on every push, then publishes it as the rolling `desktop-latest` pre-release. Pushing a tag like `v1.0.0` builds the same way and publishes a numbered release, with its notes taken from `packaging\release-notes`.

### Tests

```bash
pip install -e .[dev]
pytest
```

The tests run the whole pipeline against a fake game install and a stand-in for StarBreaker, so you don't need any game, or even Windows, to run them.

## License

The code in this repo is under the [MIT License](LICENSE). That covers the code only. Game files, and anything you pull out of them, belong to the companies that made those games. Meshyard isn't made by, endorsed by or connected to any game developer or publisher. The bundled tools keep their own licenses, listed in [The tools behind it](#the-tools-behind-it).
