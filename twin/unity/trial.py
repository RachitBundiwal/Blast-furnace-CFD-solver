"""Self-test of the Unity viewer against a fresh twin server.

    python twin/unity/trial.py [--player twin/unity/Build/Windows/BFTwinViewer.exe] [--port 8769] [--speed 600]
                               [--fault-at 60] [--seconds 180] [--out twin/unity/trials/<timestamp>] [--build] [--unity <Unity.exe>]

Optionally builds the Windows player with Unity in batch mode (--build), starts twin/service/server.py on the port at
below-normal priority, waits until it accepts connections, runs the player with -autotest (screenshots + autotest.json
in --out), stops the server it started and prints the result. Exit code 0 when the self-test passed, else 1.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, PROJECT = HERE.parent.parent, HERE / "BFTwinViewer"


def listening(port):
    try:
        with socket.create_connection(("localhost", port), timeout=1):
            return True
    except OSError:
        return False


def build(unity, out):
    if not unity:
        version = (PROJECT / "ProjectSettings/ProjectVersion.txt").read_text().split("m_EditorVersion:")[1].split()[0]
        unity = Path.home() / "Unity/Editors" / version / "Editor/Unity.exe"
    if not Path(unity).exists():
        sys.exit(f"Unity editor not found: {unity} (pass --unity)")
    print(f"building the Windows player with {unity}, log {out / 'build.log'} ...", flush=True)
    code = subprocess.run([str(unity), "-batchmode", "-quit", "-projectPath", str(PROJECT),
                           "-executeMethod", "BFTwin.EditorTools.Build.Player", "-logFile", str(out / "build.log")], timeout=3600).returncode
    if code:
        sys.exit(f"build failed (exit {code}), see {out / 'build.log'}")


def main():
    a = argparse.ArgumentParser(description="Run the Unity viewer's -autotest against a fresh twin server.")
    a.add_argument("--player", default=str(HERE / "Build/Windows/BFTwinViewer.exe"), help="viewer executable")
    a.add_argument("--port", type=int, default=8769, help="port for the server this script starts")
    a.add_argument("--speed", type=float, default=600, help="server: simulated seconds per real second")
    a.add_argument("--fault-at", type=float, default=60, help="server: simulated minute the scripted wall-TC fault starts")
    a.add_argument("--seconds", type=float, default=180, help="player: real seconds to wait for a sensor fault")
    a.add_argument("--out", help="result folder (default twin/unity/trials/<timestamp>)")
    a.add_argument("--build", action="store_true", help="build the Windows player with Unity in batch mode first")
    a.add_argument("--unity", help="Unity.exe for --build (default: ~/Unity/Editors/<ProjectVersion.txt>/Editor/Unity.exe)")
    o = a.parse_args()
    out = Path(o.out or HERE / "trials" / time.strftime("%Y%m%d-%H%M%S")).resolve()
    if o.build:
        out.mkdir(parents=True, exist_ok=True)
        build(o.unity, out)
    player = Path(o.player).resolve()
    if not player.exists():
        sys.exit(f"player not found: {player}\nbuild it first: Unity menu BF Twin > Build Windows Player, or run with --build")
    if listening(o.port):
        sys.exit(f"port {o.port} is already in use; pick another with --port")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    with open(out / "server.log", "w") as log:
        server = subprocess.Popen([sys.executable, str(ROOT / "twin/service/server.py"), "--port", str(o.port), "--speed", str(o.speed),
                                   "--fault-at", str(o.fault_at)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        code = None
        try:
            end = time.time() + 180
            while not listening(o.port) and server.poll() is None and time.time() < end:
                time.sleep(0.5)
            if not listening(o.port):
                sys.exit(f"the server did not open port {o.port}, see {out / 'server.log'}")
            print(f"server pid {server.pid} on port {o.port}; running {player.name} -autotest {out}", flush=True)
            args = [str(player), "-autotest", str(out), "-autotestFault", "-autotestSeconds", str(o.seconds),
                    "-twinUrl", f"ws://localhost:{o.port}", "-screen-fullscreen", "0", "-screen-width", "1600",
                    "-screen-height", "900", "-logFile", str(out / "player.log")]
            try:
                code = subprocess.run(args, timeout=o.seconds + 300).returncode
            except subprocess.TimeoutExpired:
                print("the player did not finish in time and was stopped")
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
            print(f"server pid {server.pid} stopped")
    report = out / "autotest.json"
    if not report.exists():
        sys.exit(f"no autotest.json (player exit {code}); see {out / 'player.log'}")
    r = json.loads(report.read_text())
    print(f"autotest {'PASSED' if r.get('ok') else 'FAILED'} (player exit {code})")
    for k in ("url", "nr", "nz", "active_cells", "sensors", "fields", "states_received", "first_state_s", "fps_mean", "decode_ok",
              "section_vertices", "cutaway_vertices", "cz_segments", "whatif_latency_s", "fault"):
        print(f"  {k:18} {r.get(k)}")
    for e in r.get("errors", []):
        print("  error:", e)
    for s in r.get("screenshots", []):
        print("  screenshot:", s)
    sys.exit(0 if r.get("ok") and code == 0 else 1)


if __name__ == "__main__":
    main()
