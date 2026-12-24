// Creates the camera, viewer and HUD after the first scene loads (unless the scene has a viewer) and connects.
// Desktop: -twinUrl ws://host:port (default ws://localhost:8765), -autotest <dir> [-autotestFault] [-autotestSeconds N].
// Browser: ?ws=ws://host:port on the page URL, else the page's host on port 8765.
using System;
using System.Globalization;
using System.IO;
using BFTwin.Core;
using UnityEngine;

namespace BFTwin.Runtime
{
    public static class Bootstrap
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Init()
        {
            if (UnityEngine.Object.FindAnyObjectByType<Viewer>() != null) return;
            Application.runInBackground = true;
            var cam = Camera.main;
            if (cam == null) cam = new GameObject("Main Camera") { tag = "MainCamera" }.AddComponent<Camera>();
            var go = new GameObject("BF Twin");
            var viewer = go.AddComponent<Viewer>();
            viewer.Orbit = cam.gameObject.AddComponent<OrbitCamera>();
            var hud = go.AddComponent<Hud>();
            (hud.Viewer, hud.Orbit) = (viewer, viewer.Orbit);
#if UNITY_WEBGL && !UNITY_EDITOR
            viewer.Begin(new TwinClient(new WebGLTransport()), Launch.FromPage(Application.absoluteURL));
#else
            Application.targetFrameRate = 60;                                 // desktop only: browsers pace frames themselves
            var args = Environment.GetCommandLineArgs();
            var dir = Launch.Arg(args, "-autotest");
            if (dir != null && !Application.isEditor)
            {
                var t = go.AddComponent<AutoTest>();
                (t.Dir, t.Fault) = (Path.GetFullPath(dir), Launch.Has(args, "-autotestFault"));
                if (float.TryParse(Launch.Arg(args, "-autotestSeconds"), NumberStyles.Float, CultureInfo.InvariantCulture, out var s)) t.Seconds = s;
            }
            viewer.Begin(new TwinClient(new WebSocketTransport()), Launch.Arg(args, "-twinUrl") ?? $"ws://localhost:{Launch.Port}");
#endif
        }
    }
}
