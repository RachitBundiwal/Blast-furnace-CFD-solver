// IMGUI overlay: status, colour bar, field picker, view toggles, KPIs (left); sensors, what-if sliders, calibration (right);
// 2D hover read-out and labels of faulty sensors in between. Laid out in 1600 x 900 units, scaled up on taller screens.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using BFTwin.Core;
using UnityEngine;

namespace BFTwin.Runtime
{
    public sealed class Hud : MonoBehaviour
    {
        public const float Panel = 430, Pad = 8;
        public static float Scale => Mathf.Max(1, Screen.height / 900f);
        public static float FreeFraction => Mathf.Clamp((Screen.width - 2 * (Panel + 2 * Pad) * Scale) / Mathf.Max(1, Screen.width), 0.2f, 1);
        public Viewer Viewer;
        public OrbitCamera Orbit;
        public int Tab;                                                   // right panel: 0 sensors, 1 what-if, 2 calibration
        static readonly string[] Tabs = { "Sensors", "What-if", "Calibration" }, Views = { "2D section", "3D cutaway" };
        GUIStyle text, small, head, right, red, panel;
        Texture2D bar;
        Vector2 leftScroll, rightScroll;
        Action later;                                                     // changes that alter the layout wait for the end of OnGUI
        int drag = -1;

        void OnGUI()
        {
            if (Viewer == null || Orbit == null) return;
            Styles();
            GUI.matrix = Matrix4x4.identity;
            Mouse(Event.current);
            float s = Scale, w = Screen.width / s, h = Screen.height / s;
            GUI.matrix = Matrix4x4.Scale(new Vector3(s, s, 1));
            GUILayout.BeginArea(new Rect(Pad, Pad, Panel, h - 2 * Pad), panel);
            Left();
            GUILayout.EndArea();
            GUILayout.BeginArea(new Rect(w - Panel - Pad, Pad, Panel, h - 2 * Pad), panel);
            Right();
            GUILayout.EndArea();
            Middle(w, s);
            later?.Invoke();
            later = null;
        }

        void Styles()
        {
            if (text != null) return;
            var bg = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            bg.SetPixel(0, 0, new Color(0.07f, 0.08f, 0.1f, 0.88f));
            bg.Apply(false, false);
            panel = new GUIStyle(GUI.skin.box) { padding = new RectOffset(10, 10, 8, 8) };
            panel.normal.background = bg;
            text = new GUIStyle(GUI.skin.label) { fontSize = 14, wordWrap = false };
            text.normal.textColor = new Color(0.92f, 0.92f, 0.92f);
            small = new GUIStyle(text) { fontSize = 12, wordWrap = true };
            head = new GUIStyle(text) { fontSize = 15, fontStyle = FontStyle.Bold };
            right = new GUIStyle(text) { alignment = TextAnchor.UpperRight };
            red = new GUIStyle(text) { fontStyle = FontStyle.Bold };
            red.normal.textColor = new Color(1, 0.35f, 0.3f);
            bar = new Texture2D(256, 1, TextureFormat.RGBA32, false) { wrapMode = TextureWrapMode.Clamp };
            var rgba = new byte[4];
            bar.SetPixels32(Enumerable.Range(0, 256).Select(k => { Core.Field.Turbo(k / 255.0, rgba, 0); return new Color32(rgba[0], rgba[1], rgba[2], 255); }).ToArray(), 0);
            bar.Apply(false, false);
        }

        /// <summary>Camera control from mouse events outside the panels, in screen pixels.</summary>
        void Mouse(Event e)
        {
            float edge = (Panel + 2 * Pad) * Scale;
            bool free = e.mousePosition.x > edge && e.mousePosition.x < Screen.width - edge;
            if (e.type == EventType.MouseDown) { drag = free ? e.button : -1; if (free) e.Use(); }
            else if (e.type == EventType.MouseDrag && drag >= 0) { Orbit.Drag(drag, e.delta); e.Use(); }
            else if (e.type == EventType.MouseUp && drag >= 0) { drag = -1; e.Use(); }
            else if (e.type == EventType.ScrollWheel && free) { Orbit.Zoom(e.delta.y); e.Use(); }
        }

        void Left()
        {
            var v = Viewer;
            var m = v.Meta;
            GUILayout.Label("BF Twin Viewer", head);
            GUILayout.Label(v.Client?.Status ?? "", small);
            GUILayout.Label(m == null ? "waiting for meta" : $"t = {Names.Clock(v.State?.T)}   states {v.States}   grid {m.Nr} x {m.Nz}", text);
            if (m == null) return;
            bool wi = v.ShowWhatIf && v.WhatIf != null;                  // colour bar of what is on screen
            GUILayout.Label(v.Waiting ? $"waiting for {v.Shown}" + (wi ? " (run the what-if again)" : "")
                : (wi ? "what-if: " : "") + v.Shown + (v.Unit == "" ? "" : $" ({v.Unit})") + (v.LockRange ? "  [range locked]" : ""), head);
            GUI.DrawTexture(GUILayoutUtility.GetRect(Panel - 20, 16, GUILayout.ExpandWidth(true)), bar);
            GUILayout.BeginHorizontal();
            GUILayout.Label(Names.Fmt(v.Lo), text);
            GUILayout.Label(Names.Fmt(v.Hi), right);
            GUILayout.EndHorizontal();
            leftScroll = GUILayout.BeginScrollView(leftScroll);
            GUILayout.Label("Field", head);
            var names = m.Fields.ToArray();
            int k = Array.IndexOf(names, v.Selected), pick = GUILayout.SelectionGrid(k, names, 3);
            if (pick != k && pick >= 0) later += () => v.Select(names[pick]);
            int view = GUILayout.SelectionGrid(v.ThreeD ? 1 : 0, Views, 2);
            if (view != (v.ThreeD ? 1 : 0)) later += () => { v.ThreeD = view == 1; v.Frame(); };
            GUILayout.BeginHorizontal();
            Toggle(ref v.ShowStd, "show std");
            Toggle(ref v.ShowWhatIf, "show what-if");
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            Toggle(ref v.LockRange, "lock colour range");
            if (Core.Geometry.CzField(m) != null) Toggle(ref v.ShowCz, "cohesive zone");   // only for plants that stream one
            GUILayout.EndHorizontal();
            if (GUILayout.Button("Reset view")) later += v.Frame;
            GUILayout.Label("mouse: left-drag orbit (3D) or pan (2D), right-drag pan, wheel zoom", small);
            GUILayout.Space(6);
            GUILayout.Label(v.ShowWhatIf && v.WhatIf != null ? "KPIs (mean ± std, change by what-if)" : "KPIs (mean ± std)", head);
            foreach (var n in m.Kpis)
            {
                double? mean = v.State?.KpisMean.GetValueOrDefault(n), w = v.WhatIf?.KpisMean.GetValueOrDefault(n);
                string delta = v.ShowWhatIf && mean != null && w != null ? (w >= mean ? "+" : "") + Names.Fmt(w - mean, 3) : "";
                GUILayout.BeginHorizontal();
                GUILayout.Label(Names.Label(n), small, GUILayout.Width(150));
                GUILayout.Label(Names.Pm(mean, v.State?.KpisStd.GetValueOrDefault(n)), text, GUILayout.Width(100));
                GUILayout.Label(m.Unit("kpi", n), small, GUILayout.Width(50));
                GUILayout.Label(delta, text);
                GUILayout.EndHorizontal();
            }
            GUILayout.EndScrollView();
        }

        void Toggle(ref bool value, string label)
        {
            bool now = GUILayout.Toggle(value, label, GUILayout.Width(170));
            if (now != value) { value = now; Viewer.Changed(); }
        }

        void Right()
        {
            var v = Viewer;
            var m = v.Meta;
            int tab = GUILayout.SelectionGrid(Tab, Tabs, 3);
            if (tab != Tab) later += () => Tab = tab;
            if (m == null) return;
            rightScroll = GUILayout.BeginScrollView(rightScroll);
            if (Tab == 0) Sensors(v, m);
            else if (Tab == 1) WhatIf(v, m);
            else
                foreach (var n in m.Cal)
                {
                    GUILayout.BeginHorizontal();
                    GUILayout.Label(Names.Label(n), small, GUILayout.Width(170));
                    GUILayout.Label(Names.Pm(v.State?.CalMean.GetValueOrDefault(n), v.State?.CalStd.GetValueOrDefault(n)) + " " + m.Unit("cal", n), text);
                    GUILayout.EndHorizontal();
                }
            GUILayout.EndScrollView();
        }

        void Sensors(Viewer v, Meta m)
        {
            Row(small, "id", "unit", "measured", "predicted", "z", "");
            foreach (var x in m.Sensors)
            {
                var r = v.ReadingOf(x.Id);
                bool fault = r != null && r.Fault;
                Row(fault ? red : small, x.Id, x.Unit ?? "", Names.Fmt(r?.Measured), Names.Fmt(r?.Predicted), r?.ZScore?.ToString("F2", CultureInfo.InvariantCulture) ?? "-", fault ? "FAULT" : "");
            }
            GUILayout.Label("grey marker = no reading, white = ok, amber = |z| > 4, red = fault", small);
        }

        static void Row(GUIStyle style, params string[] cells)
        {
            GUILayout.BeginHorizontal();
            float[] widths = { 100, 44, 60, 60, 44, 48 };
            for (int k = 0; k < cells.Length; k++) GUILayout.Label(cells[k], style, GUILayout.Width(widths[k]));
            GUILayout.EndHorizontal();
        }

        void WhatIf(Viewer v, Meta m)
        {
            GUILayout.Label("Inputs (current -> what-if)", head);
            foreach (var n in m.Inputs.Where(v.Sliders.ContainsKey))
            {
                var b = m.Bounds[n];
                GUILayout.Label($"{Names.Label(n)}  {m.Unit("input", n)}   {Names.Fmt(v.State?.Inputs.GetValueOrDefault(n))} -> {Names.Fmt(v.Sliders[n])}{(v.Moved.Contains(n) ? "  (moved)" : "")}", small);
                v.Slide(n, GUILayout.HorizontalSlider(v.Sliders[n], (float)b[0], (float)b[1]));
                GUILayout.Space(4);
            }
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Run what-if")) later += v.RunWhatIf;
            if (GUILayout.Button("Reset sliders")) later += v.ResetSliders;
            GUILayout.EndHorizontal();
            GUILayout.Label(v.WhatIfNote, Time.realtimeSinceStartup - v.ErrorTime < 10 ? red : small);
        }

        /// <summary>Between the panels: the 2D hover read-out and the ids of faulty sensors next to their markers.</summary>
        void Middle(float w, float s)
        {
            var v = Viewer;
            if (v.Meta == null) return;
            var cam = Orbit.Cam;
            var mouse = Event.current.mousePosition;                    // GUI units (matrix applied)
            float edge = Panel + 2 * Pad, h = Screen.height / s;
            if (!v.ThreeD && mouse.x > edge && mouse.x < w - edge)
            {
                var p = cam.ScreenToWorldPoint(new Vector3(mouse.x * s, Screen.height - mouse.y * s, cam.nearClipPlane));
                if (v.Sample(Mathf.Abs(p.x), p.y, out var value))
                    Label(mouse, 16, 12, $"r {Names.Fmt(Mathf.Abs(p.x))} m  z {Names.Fmt(p.y)} m   {Names.Fmt(value)} {v.Unit}", text, w, h);
            }
            for (int k = 0; k < v.Markers.Length; k++)
            {
                var x = v.Meta.Sensors[k];
                if (float.IsNaN(v.Markers[k].x) || v.ReadingOf(x.Id)?.Fault != true) continue;
                var sp = cam.WorldToScreenPoint(v.transform.TransformPoint(v.Markers[k]));
                if (sp.z > 0) Label(new Vector2(sp.x / s, h - sp.y / s), 12, -11, x.Id + " FAULT", red, w, h);
            }
        }

        static void Label(Vector2 a, float dx, float dy, string label, GUIStyle style, float w, float h) =>
            GUI.Label(Beside(a, style.CalcSize(new GUIContent(label)), dx, dy, w, h), label, style);

        /// <summary>Rect of the given size dx right of anchor a and dy below it, on the other side of a where it would reach the right
        /// panel or the bottom, kept between the panels and on screen (w x h GUI units).</summary>
        static Rect Beside(Vector2 a, Vector2 size, float dx, float dy, float w, float h) =>
            new Rect(Side(a.x, dx, size.x, Panel + 2 * Pad, w - Panel - 2 * Pad), Side(a.y, dy, size.y, 0, h), size.x, size.y);

        static float Side(float a, float d, float size, float lo, float hi) => Mathf.Clamp(a + d + size > hi ? a - d - size : a + d, lo, Mathf.Max(lo, hi - size));
    }
}
