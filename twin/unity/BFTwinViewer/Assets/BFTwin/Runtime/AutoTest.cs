// Desktop player self-test (-autotest <dir>): drives the viewer through each view, saves screenshots and autotest.json,
// then quits with exit code 0 (all steps passed) or 1. A deadline in Update ends it even if a step hangs.
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using BFTwin.Core;
using UnityEngine;

namespace BFTwin.Runtime
{
    public sealed class AutoTest : MonoBehaviour
    {
        public string Dir;
        public bool Fault;
        public float Seconds = 180;                                     // wait for a sensor fault (with -autotestFault)
        readonly List<string> errors = new List<string>(), shots = new List<string>();
        Viewer viewer;
        Hud hud;
        double? latency;
        object fault;
        int frame0, cz;
        float time0, deadline;
        bool done;

        IEnumerator Start()
        {
            viewer = GetComponent<Viewer>();
            hud = GetComponent<Hud>();
            Directory.CreateDirectory(Dir);
            deadline = Time.realtimeSinceStartup + 240 + (Fault ? Seconds : 0);
            Debug.Log("BF Twin autotest: writing to " + Dir);
            yield return Until(() => viewer.Meta != null && viewer.State != null, 60, "no meta and state within 60 s");
            if (viewer.State == null) { Finish(); yield break; }
            (frame0, time0) = (Time.frameCount, Time.realtimeSinceStartup);
            var m = viewer.Meta;
            string first = m.Fields.Contains("T_solid_C") ? "T_solid_C" : m.Fields[0];
            string second = m.Fields.Contains("P_bar") ? "P_bar" : m.Fields.FirstOrDefault(f => f != first) ?? first;
            yield return Show(first, false, 0, "01_section.png");
            yield return Show(first, true, 0, "02_cutaway.png");
            cz = viewer.CzSegments;
            yield return Show(second, true, 2, "03_field2.png");
            var input = m.Inputs.FirstOrDefault(viewer.Sliders.ContainsKey);
            if (input == null) errors.Add("no input with bounds for the what-if");
            else
            {
                yield return Show(first, false, 1, null);                    // a what-if reply carries the fields selected when it was sent
                var b = m.Bounds[input];
                double now = viewer.State.Inputs.GetValueOrDefault(input) ?? b[0];
                viewer.Slide(input, (float)(b[0] + ((now - b[0]) / (b[1] - b[0]) > 0.7 ? 0.2 : 0.8) * (b[1] - b[0])));
                int before = viewer.WhatIfs;
                float sent = Time.realtimeSinceStartup;
                viewer.RunWhatIf();
                yield return Until(() => viewer.WhatIfs > before, 30, "no what-if reply within 30 s");
                if (viewer.WhatIfs > before) latency = Time.realtimeSinceStartup - sent;
                yield return Show(first, false, 1, "04_whatif.png");
            }
            if (Fault)
            {
                viewer.ShowWhatIf = false;
                yield return Until(() => viewer.FaultId != null, Seconds, $"no sensor fault within {Seconds} s");
                if (viewer.FaultId != null)
                {
                    fault = new Dictionary<string, object> { ["id"] = viewer.FaultId, ["t_min"] = viewer.FaultT / 60 };
                    yield return Show(first, false, 0, "05_fault.png");
                }
            }
            Finish();
        }

        void Update()
        {
            if (!done && Time.realtimeSinceStartup > deadline && deadline > 0) { errors.Add("autotest deadline passed"); Finish(); }
        }

        IEnumerator Until(Func<bool> ok, float seconds, string error)
        {
            float end = Time.realtimeSinceStartup + seconds;
            while (!ok() && Time.realtimeSinceStartup < end) yield return null;
            if (!ok()) errors.Add(error);
        }

        /// <summary>Puts the field on screen in the given view and right-panel tab, then saves a screenshot (file not null).</summary>
        IEnumerator Show(string field, bool threeD, int tab, string file)
        {
            hud.Tab = tab;
            if (viewer.ThreeD != threeD) { viewer.ThreeD = threeD; viewer.Frame(); }
            if (viewer.Selected != field) viewer.Select(field);
            else viewer.Changed();
            yield return Until(() => viewer.Showing(field), 30, $"{field} not on screen within 30 s");
            if (file == null) yield break;
            for (int k = 0; k < 3; k++) yield return null;                      // meshes and HUD drawn with the new data
            var path = Path.Combine(Dir, file);
            if (File.Exists(path)) File.Delete(path);
            ScreenCapture.CaptureScreenshot(path);
            yield return Until(() => File.Exists(path) && new FileInfo(path).Length > 0, 10, $"screenshot {file} not written");
            for (int k = 0; k < 3; k++) yield return null;
            if (File.Exists(path)) { shots.Add(path); Debug.Log("BF Twin autotest: saved " + path); }
        }

        void Finish()
        {
            if (done) return;
            done = true;
            var m = viewer.Meta;
            if (viewer.Errors > 0) errors.Add($"{viewer.Errors} error message(s), last: {viewer.Error}");
            float span = Time.realtimeSinceStartup - time0;
            var report = new Dictionary<string, object>
            {
                ["ok"] = errors.Count == 0, ["errors"] = errors, ["url"] = viewer.Url,
                ["nr"] = m?.Nr, ["nz"] = m?.Nz, ["active_cells"] = m?.Active, ["sensors"] = m?.Sensors.Count, ["fields"] = m?.Fields.Count,
                ["states_received"] = viewer.States, ["first_state_s"] = viewer.FirstState < 0 ? (double?)null : viewer.FirstState,
                ["fps_mean"] = time0 > 0 && span > 0 ? (Time.frameCount - frame0) / span : (double?)null,
                ["decode_ok"] = viewer.DecodeOk && viewer.States > 0, ["section_vertices"] = viewer.SectionVertices,
                ["cutaway_vertices"] = viewer.CutawayVertices, ["cz_segments"] = cz, ["whatif_latency_s"] = latency,
                ["fault"] = fault, ["screenshots"] = shots
            };
            File.WriteAllText(Path.Combine(Dir, "autotest.json"), Message.ToJson(report));
            Debug.Log($"BF Twin autotest: {(errors.Count == 0 ? "ok" : "FAILED: " + string.Join("; ", errors))}");
            Application.Quit(errors.Count == 0 ? 0 : 1);
        }
    }
}
