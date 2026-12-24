# BF Twin Viewer (Unity)

A Unity 6.7 LTS (6000.7.1f1) viewer for the twin service in `twin/service`: the live 2D section and a 3D cutaway of the
furnace coloured by any streamed field, its uncertainty, the cohesive zone, sensor markers and faults, KPIs, calibration
and what-if runs. Windows player (Mono) first, WebGL second. Built-in render pipeline, IMGUI, no scene setup.

```
twin/unity/
  BFTwinViewer/                  the Unity project (open this folder)
    Assets/BFTwin/Core/          protocol, decoding, colours, meshes; plain C#, no UnityEngine (asmdef BFTwin.Core)
    Assets/BFTwin/Runtime/       Bootstrap, Viewer, Hud, OrbitCamera, AutoTest, WebGLTransport (asmdef BFTwin.Runtime)
    Assets/BFTwin/Plugins/WebGL/ BFTwinSocket.jslib: the browser WebSocket
    Assets/BFTwin/Resources/     unlit vertex-colour shaders (opaque, transparent)
    Assets/BFTwin/Editor/        Build.cs: menu "BF Twin" and batch builds (asmdef BFTwin.Editor)
  dotnet/                        checks that run without Unity (see below)
  trial.py                       build (optional), start a server, run the player's self-test, print the result
```

## Open, play, build

1. Start the twin: `python twin/service/server.py` (serves `ws://localhost:8765`; see `twin/service/README.md`).
2. Unity Hub > Projects > Add > Add project from disk > `twin/unity/BFTwinViewer`. The first open imports the project
   (1-4 min; 3.6 min measured on a busy 16 GB PC); `com.unity.nuget.newtonsoft-json` 3.2.2 ships with the editor, so no
   network is needed (an offline import was tested). It creates the `.meta` files, `ProjectSettings/*` and
   `Packages/packages-lock.json` (keep them in git) and `Library/`, `Temp/`, `Logs/`, `UserSettings/` (ignored).
3. Press Play in the empty scene: the bootstrap creates the camera, viewer and HUD and connects.
4. Build: menu **BF Twin > Build Windows Player** writes `twin/unity/Build/Windows/BFTwinViewer.exe`
   (**BF Twin > Build WebGL** writes `twin/unity/Build/WebGL/`). From a shell:
   `Unity.exe -batchmode -quit -projectPath twin/unity/BFTwinViewer -executeMethod BFTwin.EditorTools.Build.Player -logFile build.log`
   (exit code 0 = built; the first player build took 4 min, a WebGL build 8 min). The build creates
   `Assets/Scenes/Main.unity` (empty) if it is missing and sets the player settings (1600 x 900, no splash screen).
5. Run: `BFTwinViewer.exe [-twinUrl ws://host:port]` (default `ws://localhost:8765`), windowed 1600 x 900, resizable.

## Trial (self-test)

```
python twin/unity/trial.py [--player twin/unity/Build/Windows/BFTwinViewer.exe] [--port 8769] [--speed 600]
                           [--fault-at 60] [--seconds 180] [--out twin/unity/trials/<timestamp>] [--build] [--unity <Unity.exe>]
```

`--build` first builds the player in batch mode (editor from `--unity`, else `~/Unity/Editors/<ProjectVersion.txt>/Editor/Unity.exe`,
log `<out>/build.log`). The script starts `twin/service/server.py` on `--port` at below-normal priority (`--speed`
simulated seconds per real second, scripted wall-TC fault at `--fault-at` minutes), waits until it accepts connections,
runs the player with `-autotest <out> -autotestFault -autotestSeconds <seconds> -twinUrl ws://localhost:<port>`,
stops the server and prints `autotest.json`. Exit code 0 only when the self-test passed.

The player's self-test (`-autotest <dir>`, desktop players only) waits for meta and a state, then saves
`01_section.png` (2D, `T_solid_C` or the first field), `02_cutaway.png` (3D), `03_field2.png` (`P_bar` or another field),
`04_whatif.png` (first bounded input moved to 80 % of its range, reply shown) and with `-autotestFault`
`05_fault.png` (first sensor fault, waits up to `-autotestSeconds`). `autotest.json` has `ok`, `errors`, `url`, grid and
mesh sizes, `states_received`, `first_state_s`, `fps_mean`, `decode_ok`, `cz_segments`, `whatif_latency_s`,
`fault {id, t_min}` and the screenshot paths. `player.log` and `server.log` are in the same folder.

## Controls

- Left panel: connection status, simulated time, colour bar (field, unit, min/max), field picker (every field in meta),
  2D section / 3D cutaway, show std (twin uncertainty), show what-if, lock colour range, cohesive zone (only if the
  plant streams `softening` or `in_cz`), reset view, KPIs (mean ± std; with a what-if shown also the change).
- Right panel: **Sensors** (id, unit, measured, predicted, z-score, FAULT), **What-if** (a slider per input within the
  ROM bounds, starting at the current inputs; Run sends only the inputs you moved; server errors appear in red),
  **Calibration** (mean ± std of each calibrated parameter).
- Mouse in the middle: left-drag orbits (3D) or pans (2D), right/middle-drag pans, wheel zooms. Hovering the 2D section
  shows r, z and the value. Markers: grey = no reading, white = ok, amber = |z| > 4, red = fault (labelled).
- The HUD is laid out for 1600 x 900 (also the WebGL canvas size) and scales up on taller windows.

## Geometry-agnostic

Everything comes from the `meta` message: cell centres `r`, `z`, the active-cell `mask`, `fields`, `kpis`, `sensors`
(with optional r, z), `inputs`, `cal`, `bounds`, `default_fields`, and `field_units`/`kpi_units` when present (else
the unit is read from the name suffix, e.g. `_C`, `_bar`, `_kg_tHM`). Nothing about the 24 x 60 mesh, the sensor list or
field names is built in. Cell edges follow `viewer.html`. The 2D section is a quad per active cell, mirrored about the
axis. The 3D cutaway is the active region revolved about the axis with a 90 degree wedge removed: the two cut planes carry
the field, every boundary edge of the region (wall, steps, burden top, hearth floor) is revolved, so any outline gives a
closed shell. The cohesive zone is where 0.05 < `softening` < 0.995, the solver's `in_cz` rule (else the 0.5 contour of
`in_cz`, which the ROM smears; hidden if neither exists), carried on to the axis: lines on both halves (2D) or both cut
planes (3D) plus a semi-transparent orange surface across the open wedge. Preferred defaults (`T_solid_C`, `P_bar`) fall
back to the first fields. A new meta (server restart, other plant) rebuilds everything.

## WebGL

Install "Web Build Support" for 6000.7.1f1 in Unity Hub, then **BF Twin > Build WebGL**. The build is uncompressed,
so any static server works: `python -m http.server 8000 --directory twin/unity/Build/WebGL`, open `http://<host>:8000`.

- The page connects to `?ws=ws://host:port` if given, else to the page's host on port 8765.
- A browser on another machine needs the twin server listening on all interfaces: `server.py --host 0.0.0.0`
  (and the port open in the firewall).
- `ws://` only works from an `http://` page; an `https://` page would need `wss://`.
- The browser WebSocket is used through `BFTwinSocket.jslib`; messages are parsed on the main thread, it reconnects
  every 2 s, and a hidden tab keeps only the newest state.

## Checks without Unity

Use the per-user .NET SDK by full path, and run the check through `dotnet <dll>` (the `.exe` may pick an older
system-wide runtime):

```
cd twin/unity/dotnet
dotnet build BFTwin.Core -c Release                        # Core alone: .NET Standard 2.1, C# 9, Newtonsoft 13
dotnet build BFTwinCheck -c Release
dotnet BFTwinCheck/bin/Release/net10.0/BFTwinCheck.dll --fixture BFTwinCheck/fixture.jsonl
dotnet BFTwinCheck/bin/Release/net10.0/BFTwinCheck.dll --url ws://localhost:8765 --seconds 20
dotnet build UnityCompileCheck -c Release --no-incremental -p:Part=player   # also webgl, editor
```

`BFTwinCheck` prints PASS/FAIL lines and exits 1 on any failure. `--fixture` replays a recorded meta and two states;
`--url` talks to a running server (reconnect, selection, what-if incl. every slider at its end, error replies, decoding,
meshes, timings, shutdown). `UnityCompileCheck` compiles the Runtime and Editor scripts against the installed editor's
assemblies (`-p:UnityEditorDir=<...>/Editor` for another install) with Windows-player, WebGL or editor defines and
Unity's own analyzers (the editor's `UAC` warnings).

## Troubleshooting

- Status stays "disconnected ..., retrying": the server is not running, the port or host is wrong, or a firewall blocks
  it. The desktop client never uses a proxy.
- "waiting for <field>": the server has not yet sent the newly selected field (next state), or the shown what-if was run
  before the selection changed (run it again or untick "show what-if").
- Compile errors about `Newtonsoft.Json`: the package did not resolve; Package Manager > + > Add package by name >
  `com.unity.nuget.newtonsoft-json`, version 3.2.2 (bundled with 6000.7; another editor may need its own bundled version).
- Pink meshes: the shaders in `Assets/BFTwin/Resources` failed to compile; see the Console.
- Self-test fails with "no meta and state within 60 s": check `server.log` and the `-twinUrl` in `player.log`.
- WebGL page stays "connecting": open the browser console; usually a wrong host/port, `https://` page or a server bound
  to localhost only.
