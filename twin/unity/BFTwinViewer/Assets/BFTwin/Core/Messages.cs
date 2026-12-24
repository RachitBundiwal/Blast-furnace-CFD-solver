// Messages of the twin service (twin/CONTRACT.md section 4) and their parsing. Plain C#: no UnityEngine.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace BFTwin.Core
{
    public sealed class SensorInfo { public string Id, Kind, Unit; public double? R, Z; }

    public sealed class Reading { public string Id; public double? Measured, Predicted, ZScore; public bool Fault; }

    public sealed class Meta
    {
        public double[] R, Z;                     // cell centres (m): r from the axis, z up from the hearth floor
        public bool[] Mask;                       // active cells, index j * Nr + i
        public List<string> Fields, Kpis, Inputs, Cal, DefaultFields;
        public List<SensorInfo> Sensors;
        public Dictionary<string, double[]> Bounds;                  // name -> {lo, hi}
        public Dictionary<string, Dictionary<string, string>> Units; // optional "<kind>_units" tables, e.g. kpi_units
        public int Nr => R.Length;
        public int Nz => Z.Length;
        public int Active => Mask.Count(a => a);

        /// <summary>Unit from meta["kind_units"] when the server sends it, else from the name (CONTRACT: u_* m/s, else the suffix); "-" shows as "".</summary>
        public string Unit(string kind, string name)
        {
            if (Units.TryGetValue(kind + "_units", out var t) && t.TryGetValue(name, out var u) && u != null) return u == "-" ? "" : u;
            return name.StartsWith("u_", StringComparison.Ordinal) ? "m/s" : Names.SuffixUnit(name);
        }

        /// <summary>v inside the input's bounds: a float slider's end can lie just outside the double range the server checks.</summary>
        public double Clamp(string input, double v) => Bounds.TryGetValue(input, out var b) ? Math.Min(b[1], Math.Max(b[0], v)) : v;
    }

    public sealed class State
    {
        public double? T;                                            // s
        public Dictionary<string, double?> Inputs, CalMean, CalStd, KpisMean, KpisStd;
        public Dictionary<string, float[]> Fields;                   // decoded, row-major (nz, nr), NaN outside the mask
        public List<Reading> Sensors;
    }

    /// <summary>One server message: Type is meta, state, whatif (State holds the reply), fields (Names) or error (Error).</summary>
    public sealed class Message
    {
        public string Type, Error;
        public Meta Meta;
        public State State;
        public List<string> Names;
        public double ParseMs;                                       // parse + decode time, set by TwinClient

        public static Message Parse(string json)
        {
            var o = JObject.Load(new JsonTextReader(new StringReader(json)) { DateParseHandling = DateParseHandling.None });
            var m = new Message { Type = Str(o["type"]) ?? "" };
            if (m.Type == "meta") m.Meta = ParseMeta(o);
            else if (m.Type == "state" || m.Type == "whatif") m.State = ParseState(o);
            else if (m.Type == "fields") m.Names = Strs(o["names"]);
            else if (m.Type == "error") m.Error = Str(o["message"]) ?? "error";
            return m;
        }

        static Meta ParseMeta(JObject o)
        {
            var m = new Meta
            {
                R = Nums(o["r"]), Z = Nums(o["z"]), Fields = Strs(o["fields"]), Kpis = Strs(o["kpis"]), Inputs = Strs(o["inputs"]),
                Cal = Strs(o["cal"]), DefaultFields = Strs(o["default_fields"]),
                Sensors = Objs(o["sensors"]).Select(s => new SensorInfo
                    { Id = Str(s["id"]), Kind = Str(s["kind"]), Unit = Str(s["unit"]), R = Num(s["r"]), Z = Num(s["z"]) }).ToList(),
                Bounds = (o["bounds"] as JObject)?.Properties().Select(p => (p.Name, b: Nums(p.Value)))
                    .Where(x => x.b.Length == 2 && x.b[1] > x.b[0]).ToDictionary(x => x.Name, x => x.b) ?? new Dictionary<string, double[]>(),
                Units = o.Properties().Where(p => p.Name.EndsWith("_units", StringComparison.Ordinal) && p.Value is JObject)
                    .ToDictionary(p => p.Name, p => ((JObject)p.Value).Properties().ToDictionary(q => q.Name, q => Str(q.Value)))
            };
            m.Mask = new bool[m.Nz * m.Nr];
            var rows = o["mask"] as JArray;
            for (int j = 0; j < m.Nz && rows != null && j < rows.Count; j++)
                if (rows[j] is JArray row)
                    for (int i = 0; i < m.Nr && i < row.Count; i++) m.Mask[j * m.Nr + i] = Num(row[i]) > 0;
            return m;
        }

        static State ParseState(JObject o) => new State
        {
            T = Num(o["t"]), Inputs = Dict(o["inputs"]), CalMean = Dict(o["cal_mean"]), CalStd = Dict(o["cal_std"]),
            KpisMean = Dict(o["kpis_mean"]), KpisStd = Dict(o["kpis_std"]),
            Fields = (o["fields"] as JObject)?.Properties().Where(p => p.Value.Type == JTokenType.String)
                .ToDictionary(p => p.Name, p => Field.Decode((string)p.Value)) ?? new Dictionary<string, float[]>(),
            Sensors = Objs(o["sensors"]).Select(s => new Reading { Id = Str(s["id"]), Measured = Num(s["measured"]),
                Predicted = Num(s["predicted"]), ZScore = Num(s["z_score"]), Fault = Num(s["fault"]) > 0 }).ToList()
        };

        static double? Num(JToken t)
        {
            try { return t == null || t.Type == JTokenType.Null ? null : (double?)t; }
            catch (Exception) { return null; }          // not a number: treated as missing
        }

        static string Str(JToken t) => t is JValue v && v.Value != null ? Convert.ToString(v.Value, CultureInfo.InvariantCulture) : null;
        static double[] Nums(JToken t) => t is JArray a ? a.Select(x => Num(x) ?? double.NaN).ToArray() : Array.Empty<double>();
        static List<string> Strs(JToken t) => t is JArray a ? a.Select(Str).Where(s => s != null).ToList() : new List<string>();
        static IEnumerable<JObject> Objs(JToken t) => t is JArray a ? a.OfType<JObject>() : Enumerable.Empty<JObject>();
        static Dictionary<string, double?> Dict(JToken t) =>
            t is JObject o ? o.Properties().ToDictionary(p => p.Name, p => Num(p.Value)) : new Dictionary<string, double?>();

        /// <summary>Client -> server messages.</summary>
        public static string Fields(IEnumerable<string> names) => new JObject { ["type"] = "fields", ["names"] = new JArray(names.ToArray()) }.ToString(Formatting.None);

        public static string WhatIf(IDictionary<string, double> inputs)
        {
            var o = new JObject();
            foreach (var kv in inputs) o[kv.Key] = kv.Value;
            return new JObject { ["type"] = "whatif", ["inputs"] = o }.ToString(Formatting.None);
        }

        /// <summary>Plain values (dictionaries, lists, strings, numbers, null) as indented JSON; NaN/infinity become null.</summary>
        public static string ToJson(object o) => Tok(o).ToString(Formatting.Indented);

        static JToken Tok(object o) => o switch
        {
            null => JValue.CreateNull(),
            double d when double.IsNaN(d) || double.IsInfinity(d) => JValue.CreateNull(),
            float f when float.IsNaN(f) || float.IsInfinity(f) => JValue.CreateNull(),
            string s => new JValue(s),
            IDictionary<string, object> d => new JObject(d.Select(kv => new JProperty(kv.Key, Tok(kv.Value)))),
            System.Collections.IEnumerable e => new JArray(e.Cast<object>().Select(Tok)),
            _ => new JValue(o)
        };
    }

    /// <summary>Display helpers for names that follow the twin's conventions (out_/in_/cal_ prefix, unit suffix).</summary>
    public static class Names
    {
        static readonly string[][] Suffixes =
        {
            new[] { "_kg_tHM", "kg/tHM" }, new[] { "_Nm3_min", "Nm3/min" }, new[] { "_g_Nm3", "g/Nm3" }, new[] { "_t_per_day", "t/d" },
            new[] { "_kg_s", "kg/s" }, new[] { "_m_s", "m/s" }, new[] { "_pct", "%" }, new[] { "_bar", "bar" }, new[] { "_MW", "MW" },
            new[] { "_C", "C" }, new[] { "_K", "K" }, new[] { "_m", "m" }
        };

        static string[] Suffix(string name) => Suffixes.FirstOrDefault(s => name.EndsWith(s[0], StringComparison.Ordinal) && name.Length > s[0].Length);
        public static string SuffixUnit(string name) => Suffix(name)?[1] ?? "";

        /// <summary>"out_hot_metal_temperature_C" -> "hot metal temperature".</summary>
        public static string Label(string name)
        {
            foreach (var p in new[] { "out_", "in_", "cal_" })
                if (name.StartsWith(p, StringComparison.Ordinal)) { name = name.Substring(p.Length); break; }
            var s = Suffix(name);
            return (s == null ? name : name.Substring(0, name.Length - s[0].Length)).Replace('_', ' ');
        }

        /// <summary>About 4 significant digits, invariant culture; null/NaN -> "-".</summary>
        public static string Fmt(double? v, int sig = 4) => v == null || double.IsNaN(v.Value) ? "-" : v.Value.ToString("F" + Decimals(v.Value, sig), CultureInfo.InvariantCulture);

        /// <summary>"mean ± std" with the std at the mean's precision.</summary>
        public static string Pm(double? m, double? s)
        {
            if (m == null || double.IsNaN(m.Value)) return "-";
            var f = "F" + Decimals(m.Value, 4);
            return m.Value.ToString(f, CultureInfo.InvariantCulture) + (s == null ? "" : " ± " + s.Value.ToString(f, CultureInfo.InvariantCulture));
        }

        static int Decimals(double v, int sig) => v == 0 || double.IsInfinity(v) ? 0 : Math.Min(6, Math.Max(0, sig - 1 - (int)Math.Floor(Math.Log10(Math.Abs(v)))));

        /// <summary>Simulated time in s -> "h:mm".</summary>
        public static string Clock(double? t) => t == null ? "-" : $"{(int)(t.Value / 3600)}:{(int)(t.Value % 3600 / 60):00}";
    }
}
