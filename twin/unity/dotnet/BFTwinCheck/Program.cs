// Proves the Unity viewer's C# core (BFTwin.Core) without Unity, against a recorded fixture or the live twin service.
//   dotnet run --project twin/unity/dotnet/BFTwinCheck -- --fixture twin/unity/dotnet/BFTwinCheck/fixture.jsonl
//   dotnet run --project twin/unity/dotnet/BFTwinCheck -- --url ws://localhost:8766 --seconds 20
// Prints PASS/FAIL per check (like twin/service/client_test.py); exit code 1 if anything failed.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using BFTwin.Core;

static class Program
{
    static int pass, fail;
    struct C32 { public byte R, G, B, A; }                  // stands in for UnityEngine.Color32

    static void Check(string name, bool ok, string detail = "")
    {
        if (ok) pass++; else fail++;
        Console.WriteLine($"{(ok ? "PASS" : "FAIL")}  {name}" + (detail == "" ? "" : $"  ({detail})"));
    }

    static string F(double v) => v.ToString("0.###", CultureInfo.InvariantCulture);

    static int Main(string[] args)
    {
        string fixture = Launch.Arg(args, "--fixture"), url = Launch.Arg(args, "--url");
        double seconds = double.TryParse(Launch.Arg(args, "--seconds"), NumberStyles.Float, CultureInfo.InvariantCulture, out var s) ? s : 20;
        if (fixture == null && url == null) { Console.WriteLine("usage: BFTwinCheck --fixture <jsonl> | --url ws://host:port [--seconds N]"); return 2; }
        try
        {
            if (fixture != null) Offline(fixture);
            if (url != null) Live(url, seconds);
        }
        catch (Exception e) { Check("no unexpected exception", false, e.ToString()); }
        Console.WriteLine($"\n{pass}/{pass + fail} checks passed");
        return fail > 0 ? 1 : 0;
    }

    // ---------------------------------------------------------------- offline: recorded meta + states
    static void Offline(string path)
    {
        var lines = File.ReadAllLines(path).Where(l => l.Trim().Length > 0).ToList();
        var msgs = lines.Select(Message.Parse).ToList();
        var meta = msgs[0].Meta;
        Check("fixture: first line is meta", msgs[0].Type == "meta" && meta != null, $"{lines.Count} lines");
        Check("meta: r, z, mask shapes", meta.Nr > 1 && meta.Nz > 1 && meta.Mask.Length == meta.Nr * meta.Nz && meta.Active > 0,
            $"nr {meta.Nr}, nz {meta.Nz}, {meta.Active} active cells, {meta.Fields.Count} fields, {meta.Kpis.Count} KPIs, " +
            $"{meta.Sensors.Count} sensors, {meta.Inputs.Count} inputs, {meta.Bounds.Count} bounds");
        var states = msgs.Where(m => m.Type == "state").Select(m => m.State).ToList();
        Check("fixture: states parse (t, KPIs, sensors; nulls kept)", states.Count >= 2 && states.All(x => x.T != null && x.KpisMean.Count == meta.Kpis.Count
            && x.Sensors.Count == meta.Sensors.Count), $"{states.Count} states, t = {string.Join(", ", states.Select(x => F(x.T.Value / 60)))} min, " +
            $"{states.Sum(x => x.Sensors.Count(r => r.Measured == null))} readings null, {states.Sum(x => x.Sensors.Count(r => r.Fault))} faults");
        Decoding(meta, states, "fixture");
        Geometry(meta, states[states.Count - 1], "fixture");
        Helpers(meta);
        Polling(lines);
    }

    static void Decoding(Meta m, List<State> states, string tag)
    {
        foreach (var name in states.SelectMany(s => s.Fields.Keys).Distinct())
        {
            var vs = states.Where(s => s.Fields.ContainsKey(name)).Select(s => s.Fields[name]).ToList();
            bool shape = vs.All(v => v.Length == m.Nr * m.Nz);
            bool nan = shape && vs.All(v => v.Select((x, c) => float.IsNaN(x) == !m.Mask[c]).All(b => b));
            var unit = m.Unit("field", name.EndsWith("_std") ? name.Substring(0, name.Length - 4) : name);
            double lo = double.MaxValue, hi = double.MinValue;
            foreach (var v in vs) if (Field.Range(v, out var a, out var b)) { lo = Math.Min(lo, a); hi = Math.Max(hi, b); }
            var (pl, ph) = name.EndsWith("_std") ? (0.0, 1e4) : unit == "C" ? (-100.0, 3000.0) : unit == "bar" ? (0.0, 50.0) : unit == "m/s" ? (-100.0, 100.0)
                : unit == "" ? (-1.0, 2.0) : (double.NegativeInfinity, double.PositiveInfinity);           // other units (another plant): no range
            Check($"{tag}: decode {name}", shape && nan && lo >= pl && hi <= ph,
                $"{vs.Count} x {m.Nz}x{m.Nr} float32, NaN {(nan ? "exactly" : "NOT")} outside the mask, {F(lo)}..{F(hi)} {unit} (plausible {F(pl)}..{F(ph)})");
        }
    }

    static void Geometry(Meta m, State st, string tag)
    {
        foreach (var (name, c) in new[] { ("r", m.R), ("z", m.Z) })
        {
            var e = Field.Edges(c);
            int n = c.Length;
            bool rule = e.Length == n + 1 && e[0] == Math.Max(0, c[0] - (c[1] - c[0]) / 2) && e[n] == c[n - 1] + (c[n - 1] - c[n - 2]) / 2
                && Enumerable.Range(1, n - 1).All(i => e[i] == (c[i - 1] + c[i]) / 2);
            Check($"{tag}: edges {name} (viewer.html rule, strictly increasing)", rule && e.Zip(e.Skip(1), (a, b) => b > a).All(x => x), $"{F(e[0])}..{F(e[n])} m");
        }
        double[] re = Field.Edges(m.R), ze = Field.Edges(m.Z);
        var sec = BFTwin.Core.Geometry.Section(m);
        double cellArea = 0;
        for (int c = 0; c < m.Mask.Length; c++) if (m.Mask[c]) cellArea += (re[c % m.Nr + 1] - re[c % m.Nr]) * (ze[c / m.Nr + 1] - ze[c / m.Nr]);
        double area = Area(sec), xs = Enumerable.Range(0, sec.Vertices).Max(v => sec.Pos[3 * v]), xm = Enumerable.Range(0, sec.Vertices).Min(v => sec.Pos[3 * v]);
        Check($"{tag}: section mesh = 2 x 4 vertices per active cell", sec.Vertices == 8 * m.Active && sec.Tri.Length == 12 * m.Active && Valid(m, sec),
            $"{sec.Vertices} vertices, {sec.Tri.Length / 3} triangles; indices in range, positions finite, every vertex's cell active");
        Check($"{tag}: section covers both halves, depth 0", Math.Abs(area - 2 * cellArea) < 1e-4 * area && Math.Abs(xs + xm) < 1e-5 * xs
            && Enumerable.Range(0, sec.Vertices).All(v => sec.Pos[3 * v + 2] == 0), $"area {F(area)} m2 = 2 x {F(cellArea)} m2, x {F(xm)}..{F(xs)} m");
        var cut = BFTwin.Core.Geometry.Cutaway(m);
        var (odd, degenerate, edges) = Closure(cut, 1e-6 * ze[m.Nz]);
        int holed = Closure(new MeshData { Pos = cut.Pos, Tri = cut.Tri.Skip(3).ToArray() }, 1e-6 * ze[m.Nz]).odd;   // negative control
        double rmax = re[m.Nr] * (1 + 1e-6), tol = 1e-6 * rmax;
        bool inside = Enumerable.Range(0, cut.Vertices).All(v => Math.Sqrt(cut.Pos[3 * v] * cut.Pos[3 * v] + cut.Pos[3 * v + 2] * cut.Pos[3 * v + 2]) <= rmax
            && cut.Pos[3 * v + 1] >= ze[0] - tol && cut.Pos[3 * v + 1] <= ze[m.Nz] + tol && !(cut.Pos[3 * v] > tol && cut.Pos[3 * v + 2] < -tol));
        Check($"{tag}: cutaway mesh valid", Valid(m, cut) && inside, $"{cut.Vertices} vertices, {cut.Tri.Length / 3} triangles; indices in range, " +
            "positions finite, every vertex's cell active, all within the furnace and none in the removed 270-360 degree wedge");
        Check($"{tag}: cutaway shell closed", odd == 0 && degenerate == 0 && holed == 3, $"{edges} distinct edges (positions to 1e-6 of the height), each shared by an even number " +
            $"of triangles: {odd} odd; {degenerate} degenerate triangles; control: one triangle removed -> {holed} odd edges");
        var cz = BFTwin.Core.Geometry.CzField(m);
        var field = cz != null && st.Fields.ContainsKey(cz) ? cz : st.Fields.ContainsKey("softening") ? "softening" : null;
        if (field == null) { Check($"{tag}: cohesive zone {(cz == null ? "not in meta (no softening, in_cz), so none drawn" : "field streamed")}", cz == null, cz == null ? "" : $"want {cz}"); return; }
        var v = BFTwin.Core.Geometry.CzFlag(field, st.Fields[field]);                     // what the viewer contours
        var seg = BFTwin.Core.Geometry.Contour(m, v, 0.5);
        int bad = 0, axis = 0;
        for (int k = 0; k < seg.Length; k += 2)
            if (seg[k] == re[0] && OnCrossing(m, v, m.R[0], seg[k + 1], 0.5)) axis++;      // first-column crossing carried on to the axis
            else if (!OnCrossing(m, v, seg[k], seg[k + 1], 0.5)) bad++;
        Check($"{tag}: contour of the {field} flag = 0.5 (marching squares)", seg.Length >= 8 && bad == 0, $"{seg.Length / 4} segments{(field != cz ? $" ({cz} not in this state)" : "")}; " +
            $"{bad} of {seg.Length / 2} end points off a centre-grid edge whose values straddle 0.5 or off the interpolated crossing; {axis} on the axis");
        double keep = BFTwin.Core.Geometry.KeepDeg, step = BFTwin.Core.Geometry.StepDeg;
        var rev = BFTwin.Core.Geometry.Revolve(seg);
        var wedge = BFTwin.Core.Geometry.Revolve(seg, keep, 360 - keep);                // as the viewer draws it
        bool ok(MeshData d, double deg) => d.Vertices == seg.Length / 4 * 2 * ((int)Math.Ceiling(deg / step) + 1) && d.Tri.All(i => i >= 0 && i < d.Vertices) && d.Pos.All(float.IsFinite);
        bool open = Enumerable.Range(0, wedge.Vertices).All(k => wedge.Pos[3 * k] >= -tol && wedge.Pos[3 * k + 2] <= tol);
        Check($"{tag}: contour revolved (cutaway angles; removed wedge)", ok(rev, keep) && ok(wedge, 360 - keep) && open,
            $"{rev.Vertices} and {wedge.Vertices} vertices, {rev.Tri.Length / 3} and {wedge.Tri.Length / 3} triangles; the wedge surface lies in x >= 0, z <= 0");
    }

    static bool Valid(Meta m, MeshData d) => d.Tri.Length % 3 == 0 && d.Tri.All(i => i >= 0 && i < d.Vertices) && d.Pos.All(float.IsFinite)
        && d.Cell.Length == d.Vertices && d.Cell.All(c => c >= 0 && c < m.Mask.Length && m.Mask[c]);

    static double Area(MeshData d)
    {
        double a = 0;
        for (int t = 0; t < d.Tri.Length; t += 3)
        {
            int p = 3 * d.Tri[t], q = 3 * d.Tri[t + 1], r = 3 * d.Tri[t + 2];
            a += Math.Abs((d.Pos[q] - d.Pos[p]) * (d.Pos[r + 1] - d.Pos[p + 1]) - (d.Pos[r] - d.Pos[p]) * (d.Pos[q + 1] - d.Pos[p + 1])) / 2;
        }
        return a;
    }

    /// <summary>Watertightness: the triangles' edges (end points rounded to q) must each be used an even number of times.</summary>
    static (int odd, int degenerate, int edges) Closure(MeshData d, double q)
    {
        var count = new Dictionary<((long, long, long), (long, long, long)), int>();
        (long, long, long) P(int v) => ((long)Math.Round(d.Pos[3 * v] / q), (long)Math.Round(d.Pos[3 * v + 1] / q), (long)Math.Round(d.Pos[3 * v + 2] / q));
        int degenerate = 0;
        for (int t = 0; t < d.Tri.Length; t += 3)
        {
            var p = new[] { P(d.Tri[t]), P(d.Tri[t + 1]), P(d.Tri[t + 2]) };
            if (p[0] == p[1] || p[1] == p[2] || p[0] == p[2]) { degenerate++; continue; }
            for (int k = 0; k < 3; k++)
            {
                var (a, b) = (p[k], p[(k + 1) % 3]);
                var key = a.CompareTo(b) < 0 ? (a, b) : (b, a);
                count[key] = count.TryGetValue(key, out var n) ? n + 1 : 1;
            }
        }
        return (count.Values.Count(n => n % 2 != 0), degenerate, count.Count);
    }

    /// <summary>The point lies on a centre-grid edge whose two values straddle the level, at the linear crossing.</summary>
    static bool OnCrossing(Meta m, float[] v, double r, double z, double level)
    {
        double V(int j, int i) => v[j * m.Nr + i];
        bool At(double a, double b, double t) => (a - level) * (b - level) <= 0 && Math.Abs(a + t * (b - a) - level) < 1e-6;
        for (int i = 0; i < m.Nr; i++)
            if (m.R[i] == r) for (int j = 0; j + 1 < m.Nz; j++)
                    if (z >= m.Z[j] && z <= m.Z[j + 1] && At(V(j, i), V(j + 1, i), (z - m.Z[j]) / (m.Z[j + 1] - m.Z[j]))) return true;
        for (int j = 0; j < m.Nz; j++)
            if (m.Z[j] == z) for (int i = 0; i + 1 < m.Nr; i++)
                    if (r >= m.R[i] && r <= m.R[i + 1] && At(V(j, i), V(j, i + 1), (r - m.R[i]) / (m.R[i + 1] - m.R[i]))) return true;
        return false;
    }

    static void Helpers(Meta m)
    {
        var px = new byte[4];
        string T(double x) { Field.Turbo(x, px, 0); return string.Join(",", px); }
        Check("colormap: Turbo endpoints = viewer.html", T(0) == "35,23,27,255" && T(0.5) == "149,251,81,255" && T(1) == "144,12,0,255"
            && T(-3) == T(0) && T(7) == T(1) && T(double.NaN) == T(0), $"0 -> {T(0)}, 0.5 -> {T(0.5)}, 1 -> {T(1)}; clamped outside [0, 1]");
        var rgba = Field.Colours(new[] { 10f, float.NaN, 20f }, 10, 20);
        Check("colours: lo/hi map to the ends, NaN grey", string.Join(",", rgba) == "35,23,27,255,128,128,128,255,144,12,0,255");
        bool r1 = Field.Range(new[] { float.NaN, 2f, -1f, float.PositiveInfinity, 5f }, out var lo, out var hi), r2 = Field.Range(new[] { float.NaN }, out _, out _);
        Check("range helper ignores NaN and infinities", r1 && lo == -1 && hi == 5 && !r2, $"[NaN, 2, -1, inf, 5] -> {lo}..{hi}; all NaN -> none");
        var k = m.Kpis.FirstOrDefault(n => n.EndsWith("_C")) ?? m.Kpis[0];
        var bare = new Meta { Units = new Dictionary<string, Dictionary<string, string>>(), Bounds = new Dictionary<string, double[]> { ["in_x"] = new[] { 0.7, 1.1 } } };
        Check("float32 slider ends clamped to the double bounds", bare.Clamp("in_x", (float)0.7) == 0.7 && bare.Clamp("in_x", (float)1.1) == 1.1 && bare.Clamp("in_y", 5) == 5,
            $"(float)0.7 = {(double)(float)0.7:R}, (float)1.1 = {(double)(float)1.1:R} -> 0.7, 1.1");
        Check("labels and units (meta tables, else the name: u_* m/s or the suffix)", Names.Label("out_hot_metal_temperature_C") == "hot metal temperature" && Names.Label("in_blast_rate_Nm3_min") == "blast rate"
            && bare.Unit("kpi", "out_hot_metal_temperature_C") == "C" && bare.Unit("kpi", "out_hm_silicon_pct") == "%" && bare.Unit("field", "x_CO") == "" && bare.Unit("field", "u_z") == "m/s"
            && Names.SuffixUnit("in_coke_rate_kg_s") == "kg/s" && Names.Pm(1550.83, 33.04) == "1551 ± 33" && Names.Fmt(0.0012345) == "0.001234" && Names.Clock(29400) == "8:10",
            $"{k}: '{Names.Label(k)}' [{m.Unit("kpi", k)}], meta tables: {string.Join(", ", m.Units.Keys)}");
        Check("start-up URL: -twinUrl, ?ws=, page host", Launch.Arg(new[] { "x", "-twinUrl", "ws://a:1" }, "-twinurl") == "ws://a:1" && Launch.Has(new[] { "-autotestFault" }, "-autotestfault")
            && Launch.FromPage("http://h:8000/index.html?x=1&ws=ws%3A%2F%2Fplant%3A9000") == "ws://plant:9000" && Launch.FromPage("http://plant-pc:8000/") == "ws://plant-pc:8765"
            && Launch.FromPage("file:///C:/b/index.html") == "ws://localhost:8765" && Launch.FromPage(null) == "ws://localhost:8765");
        using (var t = new WebSocketTransport()) { t.Connect("ws://host:port"); Check("malformed -twinUrl: status says so", t.Status.StartsWith("not a URL"), t.Status); }
        var w = Message.Parse(Message.WhatIf(new Dictionary<string, double> { ["in_x"] = 1.5 }));
        var e = Message.Parse("{\"type\":\"error\",\"message\":\"boom\",\"extra\":[1]}");
        var n = Message.Parse("{\"type\":\"state\",\"t\":null,\"kpis_mean\":{\"a\":null,\"b\":\"x\"},\"sensors\":[{\"id\":\"s\",\"fault\":true,\"z_score\":null}],\"x\":{}}");
        Check("messages: requests, nulls, unknown keys", Message.Fields(new[] { "a", "b_std" }) == "{\"type\":\"fields\",\"names\":[\"a\",\"b_std\"]}"
            && w.State.Inputs["in_x"] == 1.5 && e.Error == "boom" && n.State.T == null && n.State.KpisMean["a"] == null && n.State.KpisMean["b"] == null
            && n.State.Sensors[0].Fault && n.State.Sensors[0].ZScore == null && n.State.Fields.Count == 0);
    }

    sealed class FakeTransport : ITransport
    {
        public Action<string> Received { get; set; }
        public string Status => "fake";
        public void Connect(string url) { }
        public void Send(string text) { }
        public void Pump() { }
        public void Dispose() { }
    }

    static void Polling(List<string> lines)
    {
        var t = new FakeTransport();
        var c = new TwinClient(t);
        foreach (var s in new[] { lines[0], lines[1], "{bad json", "{\"type\":\"fields\",\"names\":[\"P_bar\"]}", lines[2] }) t.Received(s);
        var got = c.Poll();
        Check("client: queue order kept, only the newest state, bad JSON -> error", string.Join(",", got.Select(x => x.Type)) == "meta,error,fields,state"
            && got[3].State.T == Message.Parse(lines[2]).State.T && c.Poll().Count == 0, string.Join(", ", got.Select(x => x.Type)));
        foreach (var s in Enumerable.Repeat(lines[1], 64).Append(lines[2]).Append("{\"type\":\"fields\",\"names\":[]}")) t.Received(s);
        got = c.Poll();                                                 // main thread stalled: the 65th state is dropped, the rest kept
        Check("client: at most 64 states wait, other messages always", got.Count == 2 && got[0].State.T == Message.Parse(lines[1]).State.T && got[1].Type == "fields");
    }

    // ---------------------------------------------------------------- live: the twin service through TwinClient
    static void Live(string url, double seconds)
    {
        var dead = new TwinClient(new WebSocketTransport());
        dead.Connect("ws://localhost:9");                          // nothing listens there
        var seen = new List<string>();
        for (var t = Stopwatch.StartNew(); t.ElapsedMilliseconds < 15000 && seen.Count < 3; Thread.Sleep(20))
            if (seen.Count == 0 || seen[seen.Count - 1] != dead.Status.Split(' ')[0]) seen.Add(dead.Status.Split(' ')[0]);
        Check("live: closed port -> disconnected, retried after 2 s", string.Join(" -> ", seen) == "connecting -> disconnected -> connecting", string.Join(" -> ", seen));
        dead.Dispose();

        var client = new TwinClient(new WebSocketTransport());
        var sw = Stopwatch.StartNew();
        var all = new List<Message>();
        var pending = new Queue<Message>();
        Message Next(Func<Message, bool> want, double timeout)
        {
            double end = sw.Elapsed.TotalSeconds + timeout;
            while (sw.Elapsed.TotalSeconds < end)
            {
                if (pending.Count == 0) foreach (var x in client.Poll()) { pending.Enqueue(x); all.Add(x); }
                while (pending.Count > 0) { var x = pending.Dequeue(); if (want(x)) return x; }
                Thread.Sleep(10);
            }
            return null;
        }
        client.Connect(url);
        var first = Next(x => true, 20);
        Check("live: first message is meta", first?.Type == "meta", first == null ? client.Status : $"{first.Type}, {client.Status}");
        if (first?.Type != "meta") { client.Dispose(); return; }
        var m = first.Meta;
        var states = Enumerable.Range(0, 3).Select(_ => Next(x => x.Type == "state", 15)).ToList();
        bool three = states.All(x => x != null);
        Check("live: >= 3 states, t increasing", three && states.Zip(states.Skip(1), (a, b) => b.State.T > a.State.T).All(x => x),
            three ? "t = " + string.Join(", ", states.Select(x => F(x.State.T.Value / 60))) + " min" : client.Status);
        if (!three) { client.Dispose(); return; }
        var dflt = m.DefaultFields.Where(m.Fields.Contains).ToList();
        Check("live: default fields streamed", dflt.Count > 0 && states[2].State.Fields.Keys.OrderBy(x => x).SequenceEqual(dflt.OrderBy(x => x)), string.Join(", ", states[2].State.Fields.Keys));

        var f = dflt.FirstOrDefault() ?? m.Fields[0];
        var sel = new[] { f, f + "_std", BFTwin.Core.Geometry.CzField(m) }.Where(x => x != null).Distinct().ToList();     // the viewer's selection rule
        client.SelectFields(sel);
        var ack = Next(x => x.Type == "fields" || x.Type == "error", 10);
        Check("live: fields selection acknowledged", ack?.Type == "fields" && ack.Names.SequenceEqual(sel), ack == null ? "timeout" : $"{ack.Type}: {string.Join(", ", ack.Names ?? new List<string> { ack.Error })}");
        var s1 = Next(x => x.Type == "state", 15);
        Check("live: next state carries exactly the selection", s1 != null && s1.State.Fields.Keys.OrderBy(x => x).SequenceEqual(sel.OrderBy(x => x)), s1 == null ? "timeout" : string.Join(", ", s1.State.Fields.Keys));

        var name = m.Inputs.First(m.Bounds.ContainsKey);
        double lo = m.Bounds[name][0], hi = m.Bounds[name][1], val = lo + 0.8 * (hi - lo), tq = sw.Elapsed.TotalSeconds;
        client.WhatIf(new Dictionary<string, double> { [name] = val });
        var wi = Next(x => x.Type == "whatif" || x.Type == "error", 30);
        double lat = sw.Elapsed.TotalSeconds - tq;
        bool echo = wi?.Type == "whatif" && wi.State.Inputs.TryGetValue(name, out var got) && got != null && Math.Abs(got.Value - val) < 1e-6 * (1 + Math.Abs(val));
        Check("live: what-if reply echoes the changed input", echo && wi.State.Fields.Keys.OrderBy(x => x).SequenceEqual(sel.OrderBy(x => x)),
            wi == null ? "timeout" : wi.Type == "error" ? wi.Error : $"{name} = {F(val)}, {F(lat)} s, fields follow the selection");
        var hmt = m.Kpis.FirstOrDefault(k => k.Contains("hot_metal_temperature"));
        if (echo && hmt != null && s1 != null) Console.WriteLine($"      {name} {Names.Fmt(s1.State.Inputs.GetValueOrDefault(name))} -> {Names.Fmt(val)}: " +
            $"{hmt} {Names.Fmt(s1.State.KpisMean.GetValueOrDefault(hmt))} -> {Names.Fmt(wi.State.KpisMean.GetValueOrDefault(hmt))}");
        var ends = m.Inputs.Where(m.Bounds.ContainsKey).ToList();             // every float slider dragged to one end, sent as the viewer does
        int outside = ends.Count(n => (float)m.Bounds[n][0] < m.Bounds[n][0] || (float)m.Bounds[n][1] > m.Bounds[n][1]);
        foreach (int e in new[] { 0, 1 })
        {
            client.WhatIf(ends.ToDictionary(n => n, n => m.Clamp(n, (float)m.Bounds[n][e])));
            var r = Next(x => x.Type == "whatif" || x.Type == "error", 30);
            Check($"live: what-if with every slider at its {(e == 0 ? "lower" : "upper")} end accepted", r?.Type == "whatif", r == null ? "timeout"
                : r.Error ?? $"{ends.Count} inputs, float32 ends clamped to the double bounds ({outside} inputs have a float32 end outside them)");
        }

        foreach (var (label, text) in new[] { ("malformed JSON", "{not json"), ("unknown field", Message.Fields(new[] { "no_such_field" })),
                     ("out-of-range input", Message.WhatIf(new Dictionary<string, double> { [name] = hi + 10 * (hi - lo) })) })
        {
            client.SendRaw(text);
            var er = Next(x => x.Type == "error" || x.Type == "whatif" || x.Type == "fields", 10);
            Check($"live: error reply for {label}", er?.Type == "error" && !string.IsNullOrEmpty(er.Error), er == null ? "timeout" : er.Error ?? er.Type);
        }
        var s2 = Next(x => x.Type == "state", 15);
        Check("live: still streaming after bad messages", s2 != null, s2 == null ? client.Status : $"t = {F(s2.State.T.Value / 60)} min");

        while (sw.Elapsed.TotalSeconds < seconds) Next(x => false, Math.Min(0.5, seconds - sw.Elapsed.TotalSeconds));
        var live = all.Where(x => x.Type == "state").Select(x => x.State).ToList();
        Decoding(m, live, "live");
        Geometry(m, s2?.State ?? live.Last(), "live");
        var sec = BFTwin.Core.Geometry.Section(m);
        var cut = BFTwin.Core.Geometry.Cutaway(m);
        C32[] cs = new C32[sec.Vertices], cc = new C32[cut.Vertices];
        byte[] rgba = null;
        var parse = all.Where(x => x.State != null).Select(x => x.ParseMs).OrderBy(x => x).ToList();
        var paint = live.Where(x => x.Fields.ContainsKey(f)).Select(x =>
        {
            var t = Stopwatch.StartNew();
            Field.Range(x.Fields[f], out var a, out var b);
            rgba = Field.Colours(x.Fields[f], a, b, rgba);
            Paint(sec, rgba, cs); Paint(cut, rgba, cc);
            return t.Elapsed.TotalMilliseconds;
        }).OrderBy(x => x).ToList();
        Check("live: timings per state (parse + decode on the receive thread; recolour section + cutaway)", parse.Count > 0 && paint.Count > 0 && parse[parse.Count / 2] < 50 && paint[paint.Count / 2] < 20,
            $"{live.Count} states in {F(sw.Elapsed.TotalSeconds)} s; parse+decode median {F(parse[parse.Count / 2])} ms, max {F(parse.Last())} ms; " +
            $"recolour median {F(paint[paint.Count / 2])} ms for {sec.Vertices + cut.Vertices} vertices");
        client.Dispose();
        var stop = Stopwatch.StartNew();
        while (client.Status != "stopped" && stop.ElapsedMilliseconds < 3000) Thread.Sleep(10);
        Check("live: clean shutdown via CancellationToken", client.Status == "stopped", $"{client.Status} after {stop.ElapsedMilliseconds} ms");
    }

    static void Paint(MeshData d, byte[] rgba, C32[] dst)
    {
        for (int k = 0; k < dst.Length; k++) { int c = 4 * d.Cell[k]; dst[k] = new C32 { R = rgba[c], G = rgba[c + 1], B = rgba[c + 2], A = 255 }; }
    }
}
