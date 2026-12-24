// Field decoding, colour mapping and mesh builders that return plain arrays (Unity turns them into Meshes).
// Everything comes from the meta message: no mesh size, field or sensor name is assumed.
using System;
using System.Collections.Generic;

namespace BFTwin.Core
{
    /// <summary>Pos = x, y, z per vertex; Tri = triangle indices; Cell = field index j * nr + i that colours each vertex (null: none).</summary>
    public sealed class MeshData
    {
        public float[] Pos;
        public int[] Tri, Cell;
        public int Vertices => Pos.Length / 3;
    }

    public static class Field
    {
        /// <summary>base64 of little-endian float32, row-major (nz, nr): cell (j, i) at j * nr + i, NaN outside the mask.</summary>
        public static float[] Decode(string b64)
        {
            var bytes = Convert.FromBase64String(b64);
            if (!BitConverter.IsLittleEndian) for (int k = 0; k + 3 < bytes.Length; k += 4) Array.Reverse(bytes, k, 4);
            var v = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, v, 0, v.Length * 4);
            return v;
        }

        /// <summary>Cell edges from centres, as viewer.html edges(): first max(0, c0 - (c1 - c0) / 2), midpoints, last half a cell out.</summary>
        public static double[] Edges(double[] c)
        {
            int n = c.Length;
            double d0 = n > 1 ? c[1] - c[0] : 2 * Math.Abs(c[0]), d1 = n > 1 ? c[n - 1] - c[n - 2] : d0;
            var e = new double[n + 1];
            e[0] = Math.Max(0, c[0] - d0 / 2);
            for (int i = 1; i < n; i++) e[i] = (c[i - 1] + c[i]) / 2;
            e[n] = c[n - 1] + d1 / 2;
            return e;
        }

        /// <summary>Index k with e[k] <= x < e[k + 1], or -1.</summary>
        public static int Find(double[] e, double x)
        {
            for (int k = 0; k + 1 < e.Length; k++) if (x >= e[k] && x < e[k + 1]) return k;
            return -1;
        }

        /// <summary>Min and max ignoring NaN and infinities; false when there is no finite value.</summary>
        public static bool Range(float[] v, out double lo, out double hi)
        {
            lo = double.PositiveInfinity; hi = double.NegativeInfinity;
            foreach (var x in v)
                if (!float.IsNaN(x) && !float.IsInfinity(x)) { lo = Math.Min(lo, x); hi = Math.Max(hi, x); }
            return lo <= hi;
        }

        /// <summary>Turbo colormap, the polynomial of viewer.html, x clamped to [0, 1]; writes RGBA at rgba[k..k+3].</summary>
        public static void Turbo(double x, byte[] rgba, int k)
        {
            x = double.IsNaN(x) ? 0 : Math.Min(1, Math.Max(0, x));
            double r = 0.1357 + x * (4.5974 - x * (42.3277 - x * (130.5887 - x * (150.5666 - x * 58.1375))));
            double g = 0.0914 + x * (2.1856 + x * (4.8052 - x * (14.0195 - x * (4.2109 + x * 2.7747))));
            double b = 0.1067 + x * (12.5925 - x * (60.1097 - x * (109.0745 - x * (88.5066 - x * 26.8183))));
            rgba[k] = Byte(r); rgba[k + 1] = Byte(g); rgba[k + 2] = Byte(b); rgba[k + 3] = 255;
        }

        static byte Byte(double v) => (byte)Math.Floor(255 * Math.Min(1, Math.Max(0, v)) + 0.5);   // = JS Math.round

        /// <summary>RGBA per cell for values mapped from [lo, hi]; NaN cells grey.</summary>
        public static byte[] Colours(float[] v, double lo, double hi, byte[] rgba = null)
        {
            if (rgba == null || rgba.Length != 4 * v.Length) rgba = new byte[4 * v.Length];
            double span = hi > lo ? hi - lo : 1;
            for (int c = 0; c < v.Length; c++)
                if (float.IsNaN(v[c])) { rgba[4 * c] = rgba[4 * c + 1] = rgba[4 * c + 2] = 128; rgba[4 * c + 3] = 255; }
                else Turbo((v[c] - lo) / span, rgba, 4 * c);
            return rgba;
        }
    }

    public static class Geometry
    {
        public const double KeepDeg = 270, StepDeg = 3;               // cutaway: angles 0..270 kept, 3 degrees per segment

        /// <summary>Cohesive-zone field, drawn as the 0.5 contour of CzFlag: softening, else in_cz (the ROM smears it), else null.</summary>
        public static string CzField(Meta m) => m.Fields.Contains("softening") ? "softening" : m.Fields.Contains("in_cz") ? "in_cz" : null;

        /// <summary>softening -> 1 where 0.05 &lt; s &lt; 0.995 (the solver's in_cz rule, cpp/src/CohesiveZone.cpp), else 0; NaN kept.</summary>
        public static float[] CzFlag(string field, float[] v) => field != "softening" ? v : Array.ConvertAll(v, x => float.IsNaN(x) ? x : x > 0.05f && x < 0.995f ? 1f : 0f);

        /// <summary>2D section in the plane depth 0 (x = r, y = z): a quad per active cell, right half and mirrored left half.</summary>
        public static MeshData Section(Meta m)
        {
            double[] re = Field.Edges(m.R), ze = Field.Edges(m.Z);
            var b = new Builder();
            for (int j = 0; j < m.Nz; j++)
                for (int i = 0; i < m.Nr; i++)
                {
                    int c = j * m.Nr + i;
                    if (!m.Mask[c]) continue;
                    for (int s = 1; s >= -1; s -= 2)
                        b.Quad(b.V(s * re[i], ze[j], 0, c), b.V(s * re[i + 1], ze[j], 0, c), b.V(s * re[i + 1], ze[j + 1], 0, c), b.V(s * re[i], ze[j + 1], 0, c));
                }
            return b.Done(true);
        }

        /// <summary>3D cutaway: the solid of revolution about the y axis with the wedge KeepDeg..360 removed, (r, z, theta) ->
        /// (r cos theta, z, r sin theta). Faces: the two cut planes (a quad per active cell at theta = 0 and KeepDeg) and every
        /// boundary edge of the active (r, z) region revolved, except on the axis: outer wall, annular steps where the wall
        /// radius changes, burden top, hearth floor and any inner boundary. Together a closed shell.</summary>
        public static MeshData Cutaway(Meta m)
        {
            double[] re = Field.Edges(m.R), ze = Field.Edges(m.Z);
            double tol = 1e-6 * re[m.Nr];
            for (int i = 0; i <= m.Nr; i++) if (re[i] <= tol) re[i] = 0;                 // snap the first edge onto the axis
            var (cs, sn) = Angles();
            int[] cuts = { 0, cs.Length - 1 };
            var b = new Builder();
            bool On(int j, int i) => j >= 0 && j < m.Nz && i >= 0 && i < m.Nr && m.Mask[j * m.Nr + i];
            int P(double r, double z, int k, int c) => b.V(r * cs[k], z, r * sn[k], c);
            for (int j = 0; j < m.Nz; j++)
                for (int i = 0; i < m.Nr; i++)
                {
                    if (!On(j, i)) continue;
                    int c = j * m.Nr + i;
                    foreach (int k in cuts)
                        b.Quad(P(re[i], ze[j], k, c), P(re[i + 1], ze[j], k, c), P(re[i + 1], ze[j + 1], k, c), P(re[i], ze[j + 1], k, c));
                    if (!On(j, i + 1)) Strip(b, re[i + 1], ze[j], re[i + 1], ze[j + 1], c, cs, sn);
                    if (!On(j, i - 1) && re[i] > 0) Strip(b, re[i], ze[j], re[i], ze[j + 1], c, cs, sn);
                    if (!On(j + 1, i)) Strip(b, re[i], ze[j + 1], re[i + 1], ze[j + 1], c, cs, sn);
                    if (!On(j - 1, i)) Strip(b, re[i], ze[j], re[i + 1], ze[j], c, cs, sn);
                }
            return b.Done(true);
        }

        /// <summary>Marching squares on the cell centres: segments (r1, z1, r2, z2, ...) where v crosses level; squares with a NaN
        /// corner (outside the mask) are skipped, saddles are split by the square's mean. A crossing on the first column goes on to
        /// the inner edge (the axis, where the radial gradient is zero), so the mirrored halves meet.</summary>
        public static double[] Contour(Meta m, float[] v, double level)
        {
            var seg = new List<double>();
            var f = new double[4];
            var p = new double[8];
            double r0 = Field.Edges(m.R)[0];
            for (int j = 0; j + 1 < m.Nz; j++)
                for (int i = 0; i + 1 < m.Nr; i++)
                {
                    int[] ci = { i, i + 1, i + 1, i }, cj = { j, j, j + 1, j + 1 };   // corners counter-clockwise
                    bool ok = true;
                    for (int k = 0; k < 4; k++) ok &= !double.IsNaN(f[k] = v[cj[k] * m.Nr + ci[k]]);
                    if (!ok) continue;
                    var hit = new int[4];                                          // crossing on edge k (corner k -> k + 1)?
                    for (int k = 0; k < 4; k++)
                    {
                        int q = (k + 1) % 4;
                        double a = f[k] - level, d = f[q] - level;
                        if ((a >= 0) == (d >= 0)) continue;
                        double t = a / (a - d);
                        p[2 * k] = m.R[ci[k]] + t * (m.R[ci[q]] - m.R[ci[k]]);
                        p[2 * k + 1] = m.Z[cj[k]] + t * (m.Z[cj[q]] - m.Z[cj[k]]);
                        hit[k] = 1;
                    }
                    int count = hit[0] + hit[1] + hit[2] + hit[3];
                    if (i == 0 && hit[3] == 1 && m.R[0] > r0) seg.AddRange(new[] { p[6], p[7], r0, p[7] });   // edge 3 lies on the first column
                    if (count == 2)
                    {
                        int e0 = Array.IndexOf(hit, 1), e1 = Array.LastIndexOf(hit, 1);
                        seg.AddRange(new[] { p[2 * e0], p[2 * e0 + 1], p[2 * e1], p[2 * e1 + 1] });
                    }
                    else if (count == 4)
                    {
                        bool joined = (f[0] >= level) == ((f[0] + f[1] + f[2] + f[3]) / 4 >= level);   // corners 0 and 2 connected
                        int[] pairs = joined ? new[] { 0, 1, 2, 3 } : new[] { 3, 0, 1, 2 };
                        for (int k = 0; k < 4; k += 2)
                            seg.AddRange(new[] { p[2 * pairs[k]], p[2 * pairs[k] + 1], p[2 * pairs[k + 1]], p[2 * pairs[k + 1] + 1] });
                    }
                }
            return seg.ToArray();
        }

        /// <summary>Segments (r1, z1, r2, z2, ...) revolved from startDeg over spanDeg into a surface (no cell colouring);
        /// by default over the cutaway's angles, (KeepDeg, 360 - KeepDeg) fills the removed wedge.</summary>
        public static MeshData Revolve(double[] seg, double startDeg = 0, double spanDeg = KeepDeg)
        {
            var (cs, sn) = Angles(startDeg, spanDeg);
            var b = new Builder();
            for (int s = 0; s + 3 < seg.Length; s += 4) Strip(b, seg[s], seg[s + 1], seg[s + 2], seg[s + 3], -1, cs, sn);
            return b.Done(false);
        }

        static (double[] cs, double[] sn) Angles(double startDeg = 0, double spanDeg = KeepDeg)
        {
            int n = Math.Max(1, (int)Math.Ceiling(spanDeg / StepDeg - 1e-9));
            double[] cs = new double[n + 1], sn = new double[n + 1];
            for (int k = 0; k <= n; k++)
            {
                double a = (startDeg + spanDeg * k / n) * Math.PI / 180;
                cs[k] = Math.Round(Math.Cos(a), 12); sn[k] = Math.Round(Math.Sin(a), 12);   // exact cut planes on the axes
            }
            return (cs, sn);
        }

        /// <summary>The segment (r1, z1) - (r2, z2) revolved over all angles; an end on the axis gives a fan, not slivers.</summary>
        static void Strip(Builder b, double r1, double z1, double r2, double z2, int cell, double[] cs, double[] sn)
        {
            int s = b.Count;
            for (int k = 0; k < cs.Length; k++) { b.V(r1 * cs[k], z1, r1 * sn[k], cell); b.V(r2 * cs[k], z2, r2 * sn[k], cell); }
            for (int k = 0; k + 1 < cs.Length; k++)
            {
                int a = s + 2 * k;                                   // a: (r1, k), a + 1: (r2, k), a + 2: (r1, k + 1), a + 3: (r2, k + 1)
                if (r2 > 0) b.Tri(a, a + 1, a + 3);
                if (r1 > 0) b.Tri(a, a + 3, a + 2);
            }
        }

        sealed class Builder
        {
            readonly List<float> p = new List<float>();
            readonly List<int> t = new List<int>(), c = new List<int>();
            public int Count => c.Count;

            public int V(double x, double y, double z, int cell)
            {
                p.Add((float)x); p.Add((float)y); p.Add((float)z); c.Add(cell);
                return c.Count - 1;
            }

            public void Tri(int a, int b, int d) { t.Add(a); t.Add(b); t.Add(d); }
            public void Quad(int a, int b, int d, int e) { Tri(a, b, d); Tri(a, d, e); }
            public MeshData Done(bool cells) => new MeshData { Pos = p.ToArray(), Tri = t.ToArray(), Cell = cells ? c.ToArray() : null };
        }
    }
}
