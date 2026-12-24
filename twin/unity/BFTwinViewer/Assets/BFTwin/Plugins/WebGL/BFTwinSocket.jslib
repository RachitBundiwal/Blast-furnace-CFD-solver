// Browser WebSocket for the BF Twin viewer (WebGL builds, ES5). Messages wait here until C# pulls them each frame with
// BFTwinNext; only the newest state is kept, so a hidden tab (no frames) cannot pile up states. Reconnects every 2 s.
mergeInto(LibraryManager.library, {
  BFTwinOpen: function (url) {
    var t = Module["BFTwin"] = { url: UTF8ToString(url), queue: [], state: null, status: "", ws: null, closed: false, timer: 0 };
    function connect() {
      if (t.closed) return;
      t.status = "connecting " + t.url;
      var ws;
      try { ws = new WebSocket(t.url); }
      catch (e) { t.status = "disconnected (" + e.message + "), retrying " + t.url; t.timer = setTimeout(connect, 2000); return; }
      t.ws = ws;
      ws.onopen = function () { t.state = null; t.status = "connected " + t.url; };
      ws.onmessage = function (e) {
        if (typeof e.data !== "string") return;
        if (/^\s*\{\s*"type"\s*:\s*"state"/.test(e.data)) t.state = e.data; else t.queue.push(e.data);
      };
      ws.onclose = function (e) {
        t.ws = null;
        if (t.closed) { t.status = "stopped"; return; }
        t.status = "disconnected (code " + e.code + "), retrying " + t.url;
        t.timer = setTimeout(connect, 2000);
      };
    }
    connect();
  },

  BFTwinSend: function (text) {
    var t = Module["BFTwin"];
    if (t && t.ws && t.ws.readyState === 1) t.ws.send(UTF8ToString(text));
  },

  BFTwinClose: function () {
    var t = Module["BFTwin"];
    if (!t) return;
    t.closed = true;
    clearTimeout(t.timer);
    if (t.ws) t.ws.close();
  },

  BFTwinStatus: function () {
    var t = Module["BFTwin"], s = t ? t.status : "not started";
    var n = lengthBytesUTF8(s) + 1, p = _malloc(n);
    stringToUTF8(s, p, n);
    return p;
  },

  BFTwinNext: function () {
    var t = Module["BFTwin"], s = null;
    if (t && t.queue.length) s = t.queue.shift();
    else if (t && t.state !== null) { s = t.state; t.state = null; }
    if (s === null) return 0;
    var n = lengthBytesUTF8(s) + 1, p = _malloc(n);
    stringToUTF8(s, p, n);
    return p;
  }
});
