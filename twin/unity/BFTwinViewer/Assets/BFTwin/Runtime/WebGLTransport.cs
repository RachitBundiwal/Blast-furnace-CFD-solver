// WebGL builds: the browser's WebSocket through Plugins/WebGL/BFTwinSocket.jslib (the web player has no sockets of its own).
// Messages wait in JavaScript until Pump pulls them on the main thread; there they are parsed by TwinClient.
#if UNITY_WEBGL && !UNITY_EDITOR
using System;
using System.Runtime.InteropServices;
using BFTwin.Core;

namespace BFTwin.Runtime
{
    public sealed class WebGLTransport : ITransport
    {
        [DllImport("__Internal")] static extern void BFTwinOpen(string url);
        [DllImport("__Internal")] static extern void BFTwinSend(string text);
        [DllImport("__Internal")] static extern void BFTwinClose();
        [DllImport("__Internal")] static extern string BFTwinStatus();
        [DllImport("__Internal")] static extern string BFTwinNext();     // next message or null

        public Action<string> Received { private get; set; }
        public string Status { get; private set; } = "not started";
        public void Connect(string url) { BFTwinOpen(url); Status = BFTwinStatus(); }
        public void Send(string text) => BFTwinSend(text);
        public void Dispose() => BFTwinClose();

        public void Pump()
        {
            Status = BFTwinStatus();
            for (var s = BFTwinNext(); s != null; s = BFTwinNext()) Received?.Invoke(s);
        }
    }
}
#endif
