// Applies the twin's messages on the main thread: builds Unity meshes from meta, recolours them from each state.
using System;
using System.Collections.Generic;
using System.Linq;
using BFTwin.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace BFTwin.Runtime
{
    public sealed class Viewer : MonoBehaviour
    {
        [NonSerialized] public TwinClient Client;                         // [NonSerialized]: plain C# types (Unity analyzer UAC1001)
        public OrbitCamera Orbit;
        public string Url, Selected, Shown, Error = "", WhatIfNote = "";   // Shown: key on screen (field or field_std)
        [NonSerialized] public Meta Meta;
        [NonSerialized] public State State, WhatIf;
        public bool ShowStd, ShowWhatIf, LockRange, ThreeD, ShowCz = true, Waiting, DecodeOk = true;
        public double Lo, Hi;
        public int States, WhatIfs, Errors, CzSegments, SectionVertices, CutawayVertices;
        public float FirstState = -1, ErrorTime = -100;
        public Vector3[] Markers = new Vector3[0];                        // per meta sensor; NaN when it has no position
        public readonly Dictionary<string, float> Sliders = new Dictionary<string, float>();   // what-if inputs
        public readonly HashSet<string> Moved = new HashSet<string>();                         // sliders the user moved
        public string FaultId;                                            // first sensor fault seen, at simulated time FaultT (s)
        [NonSerialized] public double? FaultT;
        public string Unit => Meta == null || Selected == null ? "" : Meta.Unit("field", Selected);

        static readonly Color32 Grey = new Color32(150, 150, 150, 255), White = new Color32(255, 255, 255, 255),
            Amber = new Color32(255, 176, 0, 255), Red = new Color32(230, 40, 40, 255), Black = new Color32(0, 0, 0, 255);
        readonly Dictionary<string, Reading> readings = new Dictionary<string, Reading>();
        MeshData section, cutaway;
        Mesh secMesh, cutMesh, lineMesh, czMesh, markerMesh;
        GameObject secGo, cutGo, lineGo, czGo;
        Color32[] secCols, cutCols;
        byte[] rgba;
        float[] shown;
        double[] re, ze;
        string rangeKey;
        bool dirty, czReady;

        public void Begin(TwinClient client, string url)
        {
            Client = client;
            Url = url;
            Client.Connect(url);
            Debug.Log("BF Twin: connecting to " + url);
        }

        void Awake()
        {
            var opaque = Resources.Load<Shader>("BFTwinUnlit");
            var transparent = Resources.Load<Shader>("BFTwinUnlitTransparent");
            if (opaque == null || transparent == null) Debug.LogError("BF Twin: shaders missing from Resources");
            secGo = Part("Section", new Material(opaque), out secMesh);
            cutGo = Part("Cutaway", new Material(opaque), out cutMesh);
            lineGo = Part("Cohesive zone lines", new Material(opaque) { color = new Color(0.05f, 0.05f, 0.05f) }, out lineMesh);
            czGo = Part("Cohesive zone surface", new Material(transparent) { color = new Color(1f, 0.5f, 0.05f, 0.35f) }, out czMesh);
            Part("Sensors", new Material(opaque), out markerMesh);
        }

        GameObject Part(string name, Material mat, out Mesh mesh)
        {
            var g = new GameObject(name);
            g.transform.SetParent(transform, false);
            g.AddComponent<MeshFilter>().sharedMesh = mesh = new Mesh();
            g.AddComponent<MeshRenderer>().sharedMaterial = mat;
            mesh.MarkDynamic();
            return g;
        }

        void Update()
        {
            if (Client == null) return;
            foreach (var m in Client.Poll())
                try { Apply(m); }
                catch (Exception e) { Debug.LogException(e); Fail("viewer: " + e.Message); }
            if (dirty) Recolour();
        }

        void OnDestroy() => Client?.Dispose();

        void Apply(Message m)
        {
            if (m.Type == "meta")                                            // server restart or another plant: nothing of the old one stays
            {
                (Meta, State, WhatIf, FaultId, FaultT, WhatIfNote) = (m.Meta, null, null, null, null, "");
                Sliders.Clear(); Moved.Clear(); readings.Clear(); Build(); SendSelection();
            }
            else if (m.Type == "error") Fail(m.Error);
            else if (Meta == null || m.State == null) return;
            else if (m.Type == "state")
            {
                State = m.State;
                States++;
                if (FirstState < 0) FirstState = Time.realtimeSinceStartup;
                readings.Clear();
                foreach (var r in State.Sensors) if (r.Id != null) readings[r.Id] = r;
                var f = State.Sensors.FirstOrDefault(r => r.Fault);
                if (FaultId == null && f != null) (FaultId, FaultT) = (f.Id, State.T);
                foreach (var n in Meta.Inputs)                                   // sliders not moved follow the current inputs
                    if (!Moved.Contains(n) && Meta.Bounds.ContainsKey(n) && State.Inputs.TryGetValue(n, out var u) && u != null)
                        Sliders[n] = (float)Meta.Clamp(n, u.Value);
            }
            else if (m.Type == "whatif") { WhatIf = m.State; WhatIfs++; ShowWhatIf = true; WhatIfNote = $"what-if at t = {Names.Clock(WhatIf.T)}"; }
            if (m.State != null) DecodeOk &= m.State.Fields.Values.All(v => v.Length == Meta.Mask.Length && v.Select((x, c) => float.IsNaN(x) == !Meta.Mask[c]).All(ok => ok));
            dirty = true;
        }

        void Fail(string message) { Error = message; ErrorTime = Time.realtimeSinceStartup; Errors++; WhatIfNote = message; Debug.LogWarning("BF Twin: " + message); }

        void Build()
        {
            re = Core.Field.Edges(Meta.R);
            ze = Core.Field.Edges(Meta.Z);
            section = Core.Geometry.Section(Meta);
            cutaway = Core.Geometry.Cutaway(Meta);
            secCols = Fill(ToMesh(secMesh, section), Grey);
            cutCols = Fill(ToMesh(cutMesh, cutaway), Grey);
            SectionVertices = section.Vertices;
            CutawayVertices = cutaway.Vertices;
            if (Selected == null || !Meta.Fields.Contains(Selected))
                Selected = Meta.DefaultFields.FirstOrDefault(Meta.Fields.Contains) ?? Meta.Fields.FirstOrDefault();
            float s = 0.012f * (float)(ze[Meta.Nz] - ze[0]), e = 0.004f * s / 0.012f;   // marker size, offset toward the camera
            Markers = Meta.Sensors.Select(x => double.IsFinite(x.R + x.Z ?? double.NaN) ? new Vector3((float)x.R.Value, (float)x.Z.Value, -e)
                : new Vector3(float.NaN, 0, 0)).ToArray();                   // r or z null, NaN or infinite: no marker (one NaN made the mesh bounds NaN)
            var pos = new List<Vector3>();
            var tri = new List<int>();
            foreach (var p in Markers.Where(p => !float.IsNaN(p.x)))
                foreach (var (size, depth) in new[] { (1.5f * s, 0f), (s, -e / 2) })     // black outline, then the coloured diamond
                {
                    int k = pos.Count;
                    var c = p + new Vector3(0, 0, depth);
                    pos.AddRange(new[] { c + new Vector3(0, size, 0), c + new Vector3(size, 0, 0), c + new Vector3(0, -size, 0), c + new Vector3(-size, 0, 0) });
                    tri.AddRange(new[] { k, k + 1, k + 2, k, k + 2, k + 3 });
                }
            ToMesh(markerMesh, new MeshData { Pos = pos.SelectMany(v => new[] { v.x, v.y, v.z }).ToArray(), Tri = tri.ToArray() });
            Fill(markerMesh, White);
            Bounds flat = secMesh.bounds, solid = cutMesh.bounds;
            foreach (var p in Markers.Where(p => !float.IsNaN(p.x))) { flat.Encapsulate(p); solid.Encapsulate(p); }   // centres: markers outside the outline framed, inside ones change nothing
            Orbit?.SetBounds(flat, solid);
            Frame();
            Debug.Log($"BF Twin: meta {Meta.Nr} x {Meta.Nz} ({Meta.Active} active), {Meta.Fields.Count} fields, {Meta.Sensors.Count} sensors; " +
                      $"section {SectionVertices} vertices, cutaway {CutawayVertices} vertices");
        }

        static Mesh ToMesh(Mesh mesh, MeshData d)
        {
            mesh.Clear(false);
            mesh.indexFormat = IndexFormat.UInt32;
            var v = new Vector3[d.Vertices];
            for (int k = 0; k < v.Length; k++) v[k] = new Vector3(d.Pos[3 * k], d.Pos[3 * k + 1], d.Pos[3 * k + 2]);
            mesh.SetVertices(v);
            mesh.SetIndices(d.Tri, MeshTopology.Triangles, 0, true, 0);
            return mesh;
        }

        static Color32[] Fill(Mesh mesh, Color32 c)
        {
            var cols = Enumerable.Repeat(c, mesh.vertexCount).ToArray();
            mesh.SetColors(cols);
            return cols;
        }

        public void Frame() { Orbit?.Preset(ThreeD); Changed(); }

        public void Changed()
        {
            dirty = true;
            secGo.SetActive(!ThreeD);
            cutGo.SetActive(ThreeD);
            lineGo.SetActive(ShowCz);
            czGo.SetActive(ShowCz && ThreeD);
        }

        /// <summary>Streamed fields: [field, field_std, cohesive-zone field], no duplicates, only names the server has.</summary>
        public void Select(string field)
        {
            Selected = field;
            SendSelection();
            Changed();
        }

        void SendSelection()
        {
            if (Meta == null || Selected == null) return;
            Client.SelectFields(new[] { Selected, Selected + "_std", Core.Geometry.CzField(Meta) }.Where(n => n != null && Exists(n)).Distinct());
        }

        bool Exists(string n) => Meta.Fields.Contains(n) || n.EndsWith("_std") && Meta.Fields.Contains(n.Substring(0, n.Length - 4));

        /// <summary>The field (or its std) and the cohesive-zone field of the state or what-if reply are on screen.</summary>
        public bool Showing(string field) => !dirty && !Waiting && czReady && Shown == (ShowStd ? field + "_std" : field);

        void Recolour()
        {
            dirty = false;
            if (Meta == null) return;
            var src = ShowWhatIf && WhatIf != null ? WhatIf : State;
            Shown = ShowStd ? Selected + "_std" : Selected;
            shown = src != null && Shown != null && src.Fields.TryGetValue(Shown, out var v) && v.Length == Meta.Mask.Length ? v : null;
            Waiting = shown == null;
            if (shown != null)
            {
                if ((!LockRange || rangeKey != Shown) && Core.Field.Range(shown, out var lo, out var hi)) { Lo = lo; Hi = hi; rangeKey = Shown; }
                rgba = Core.Field.Colours(shown, Lo, Hi, rgba);
                Paint(secMesh, section, secCols);
                Paint(cutMesh, cutaway, cutCols);
            }
            var czName = Core.Geometry.CzField(Meta);
            float[] cz = null;
            bool hasCz = czName != null && src != null && src.Fields.TryGetValue(czName, out cz) && cz.Length == Meta.Mask.Length;
            czReady = czName == null || hasCz;
            CohesiveZone(ShowCz && hasCz ? Core.Geometry.Contour(Meta, Core.Geometry.CzFlag(czName, cz), 0.5) : new double[0]);
            PaintMarkers();
        }

        void Paint(Mesh mesh, MeshData d, Color32[] cols)
        {
            for (int k = 0; k < cols.Length; k++) { int c = 4 * d.Cell[k]; cols[k] = new Color32(rgba[c], rgba[c + 1], rgba[c + 2], 255); }
            mesh.SetColors(cols);
        }

        /// <summary>Ribbons along the cohesive-zone contour: both halves in 2D; both cut planes in 3D, plus the contour revolved
        /// across the removed wedge (inside the kept 270 degrees it would be hidden by the opaque shell).</summary>
        void CohesiveZone(double[] seg)
        {
            CzSegments = seg.Length / 4;
            float h = (float)(ze[Meta.Nz] - ze[0]), w = 0.004f * h, e = 0.002f * h;
            var maps = ThreeD
                ? new Func<float, float, Vector3>[] { (r, z) => new Vector3(r, z, -e), (r, z) => new Vector3(e, z, -r) }
                : new Func<float, float, Vector3>[] { (r, z) => new Vector3(r, z, -e), (r, z) => new Vector3(-r, z, -e) };
            var pos = new List<float>();
            var tri = new List<int>();
            foreach (var map in maps)
                for (int s = 0; s + 3 < seg.Length; s += 4)
                {
                    float r1 = (float)seg[s], z1 = (float)seg[s + 1], r2 = (float)seg[s + 2], z2 = (float)seg[s + 3], l = Mathf.Sqrt((r2 - r1) * (r2 - r1) + (z2 - z1) * (z2 - z1));
                    if (l <= 0) continue;
                    float ur = (r2 - r1) / l * w / 2, uz = (z2 - z1) / l * w / 2;    // half width along and (rotated) across the segment
                    int k = pos.Count / 3;
                    foreach (var p in new[] { map(r1 - ur - uz, z1 - uz + ur), map(r2 + ur - uz, z2 + uz + ur), map(r2 + ur + uz, z2 + uz - ur), map(r1 - ur + uz, z1 - uz - ur) })
                        pos.AddRange(new[] { p.x, p.y, p.z });
                    tri.AddRange(new[] { k, k + 1, k + 2, k, k + 2, k + 3 });
                }
            Fill(ToMesh(lineMesh, new MeshData { Pos = pos.ToArray(), Tri = tri.ToArray() }), White);
            if (ThreeD) Fill(ToMesh(czMesh, Core.Geometry.Revolve(seg, Core.Geometry.KeepDeg, 360 - Core.Geometry.KeepDeg)), White);
        }

        public Reading ReadingOf(string id) => id != null && readings.TryGetValue(id, out var r) ? r : null;

        void PaintMarkers()
        {
            var cols = new List<Color32>();
            for (int k = 0; k < Markers.Length; k++)
                if (!float.IsNaN(Markers[k].x))
                {
                    var r = ReadingOf(Meta.Sensors[k].Id);
                    var c = r == null || r.Measured == null ? Grey : r.Fault ? Red : Math.Abs(r.ZScore ?? 0) > 4 ? Amber : White;
                    cols.AddRange(new[] { Black, Black, Black, Black, c, c, c, c });
                }
            if (cols.Count == markerMesh.vertexCount) markerMesh.SetColors(cols.ToArray());
        }

        /// <summary>Value of the shown field at (r, z) in m, for the 2D hover read-out.</summary>
        public bool Sample(float r, float z, out float value)
        {
            value = float.NaN;
            if (shown == null || re == null) return false;
            int i = Core.Field.Find(re, r), j = Core.Field.Find(ze, z);
            if (i >= 0 && j >= 0) value = shown[j * Meta.Nr + i];
            return !float.IsNaN(value);
        }

        /// <summary>A slider set by the user (HUD or self-test) stops following the current input.</summary>
        public void Slide(string input, float value)
        {
            if (value == Sliders[input]) return;
            Sliders[input] = value;
            Moved.Add(input);
        }

        /// <summary>Sends only the inputs whose sliders were moved, clamped to the server's double bounds.</summary>
        public void RunWhatIf()
        {
            if (Meta == null || State == null) { WhatIfNote = "no state yet"; return; }
            var changed = Moved.Where(Sliders.ContainsKey).ToDictionary(n => n, n => Meta.Clamp(n, Sliders[n]));
            if (changed.Count == 0) { WhatIfNote = "move a slider first"; return; }
            Client.WhatIf(changed);
            WhatIfNote = $"sent: {string.Join(", ", changed.Select(kv => Names.Label(kv.Key) + " " + Names.Fmt(kv.Value)))}";
        }

        public void ResetSliders() => Moved.Clear();                      // the next state moves them back to the inputs
    }
}
