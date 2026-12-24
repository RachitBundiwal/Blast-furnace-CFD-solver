// Connection to the twin service: a small transport interface, the desktop/editor WebSocket transport and the client
// that parses messages off the main thread and hands them over through a queue. No Unity API is touched here.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace BFTwin.Core
{
    /// <summary>Text-message transport. Received may be raised on any thread; Pump runs on the main thread each frame.</summary>
    public interface ITransport : IDisposable
    {
        Action<string> Received { set; }
        string Status { get; }
        void Connect(string url);
        void Send(string text);
        void Pump();
    }

    /// <summary>System.Net.WebSockets client for desktop players and the editor: reconnects every 2 s, assembles
    /// multi-frame text messages on a background task, sends in order, stops on Dispose.</summary>
    public sealed class WebSocketTransport : ITransport
    {
        readonly CancellationTokenSource cts = new CancellationTokenSource();
        readonly object gate = new object();
        Task chain = Task.CompletedTask;
        volatile ClientWebSocket ws;
        volatile string status = "not started";
        public Action<string> Received { private get; set; }
        public string Status => status;
        public void Pump() { }

        public void Connect(string url)
        {
            if (!Uri.TryCreate(url, UriKind.Absolute, out var uri)) { status = $"not a URL: '{url}' (use ws://host:port)"; return; }
            status = "connecting " + uri;
            Task.Run(() => Loop(uri, cts.Token));
        }

        async Task Loop(Uri uri, CancellationToken ct)
        {
            var buf = new byte[1 << 16];
            var msg = new MemoryStream();
            while (!ct.IsCancellationRequested)
            {
                using (var s = new ClientWebSocket())
                    try
                    {
                        status = "connecting " + uri;
                        s.Options.Proxy = null;                               // plant network: always direct
                        await s.ConnectAsync(uri, ct);
                        ws = s;
                        status = "connected " + uri;
                        while (s.State == WebSocketState.Open)
                        {
                            var r = await s.ReceiveAsync(new ArraySegment<byte>(buf), ct);
                            if (r.MessageType == WebSocketMessageType.Close) break;
                            msg.Write(buf, 0, r.Count);
                            if (!r.EndOfMessage) continue;
                            if (r.MessageType == WebSocketMessageType.Text) Received?.Invoke(Encoding.UTF8.GetString(msg.GetBuffer(), 0, (int)msg.Length));
                            msg.SetLength(0);
                        }
                        status = "disconnected (closed by server), retrying " + uri;
                    }
                    catch (Exception) when (ct.IsCancellationRequested) { break; }
                    catch (Exception e) { status = $"disconnected ({e.GetBaseException().Message}), retrying {uri}"; }
                    finally { ws = null; msg.SetLength(0); }
                try { await Task.Delay(2000, ct); } catch (OperationCanceledException) { break; }
            }
            status = "stopped";
        }

        public void Send(string text)
        {
            var s = ws;
            if (s == null) return;
            var data = new ArraySegment<byte>(Encoding.UTF8.GetBytes(text));
            lock (gate)
                chain = chain.ContinueWith(async _ =>
                {
                    try { await s.SendAsync(data, WebSocketMessageType.Text, true, cts.Token); }
                    catch (Exception) { }                                    // a lost connection shows in Status
                }, TaskScheduler.Default).Unwrap();
        }

        public void Dispose() { cts.Cancel(); try { ws?.Abort(); } catch (Exception) { } }
    }

    /// <summary>Parses every message where it arrives (a background thread on desktop) and queues it for the main thread.</summary>
    public sealed class TwinClient : IDisposable
    {
        readonly ITransport transport;
        readonly ConcurrentQueue<Message> queue = new ConcurrentQueue<Message>();
        public TwinClient(ITransport t) { transport = t; t.Received = OnText; }
        public string Status => transport.Status;
        public void Connect(string url) => transport.Connect(url);
        public void SelectFields(IEnumerable<string> names) => transport.Send(Message.Fields(names));
        public void WhatIf(IDictionary<string, double> inputs) => transport.Send(Message.WhatIf(inputs));
        public void SendRaw(string text) => transport.Send(text);
        public void Dispose() => transport.Dispose();

        void OnText(string text)
        {
            var sw = Stopwatch.StartNew();
            Message m;
            try { m = Message.Parse(text); }
            catch (Exception e) { m = new Message { Type = "error", Error = "unreadable message from the server: " + e.Message }; }
            m.ParseMs = sw.Elapsed.TotalMilliseconds;
            if (m.Type != "state" || queue.Count < 64) queue.Enqueue(m);     // bounded: a stalled main thread (editor paused) holds <= 64 states
        }

        /// <summary>Main thread: the queued messages in arrival order, keeping only the newest state.</summary>
        public List<Message> Poll()
        {
            transport.Pump();
            var list = new List<Message>();
            while (queue.TryDequeue(out var m)) list.Add(m);
            var newest = list.LastOrDefault(m => m.Type == "state");
            list.RemoveAll(m => m.Type == "state" && m != newest);
            return list;
        }
    }

    /// <summary>Start-up arguments: -twinUrl ws://host:port, -autotest dir, ...; in a browser ?ws=... or the page's host.</summary>
    public static class Launch
    {
        public const int Port = 8765;
        static int Index(string[] args, string name) => Array.FindIndex(args, a => string.Equals(a, name, StringComparison.OrdinalIgnoreCase));
        public static bool Has(string[] args, string name) => Index(args, name) >= 0;

        public static string Arg(string[] args, string name)
        {
            int k = Index(args, name);
            return k >= 0 && k + 1 < args.Length ? args[k + 1] : null;
        }

        public static string FromPage(string page)
        {
            if (!Uri.TryCreate(page ?? "", UriKind.Absolute, out var u)) return $"ws://localhost:{Port}";
            foreach (var kv in u.Query.TrimStart('?').Split('&'))
                if (kv.StartsWith("ws=", StringComparison.Ordinal) && kv.Length > 3) return Uri.UnescapeDataString(kv.Substring(3));
            return $"ws://{(string.IsNullOrEmpty(u.Host) ? "localhost" : u.Host)}:{Port}";
        }
    }
}
