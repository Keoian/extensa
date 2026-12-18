"""Runs the extensa engine in this console and serves the chat page while it runs.

start-chat-auto.cmd calls this after the preflight:

    python chat_launcher.py --engine-port 8087 --page-port 8088 --web <folder with index.html> -- <engine command...>

- The page server binds 127.0.0.1:<page-port> and answers only "/" and "/index.html" with <web>/index.html; every
  other path is 404, so nothing else in the launcher or package folder (extensa.exe, models) is ever served.
- If <page-port> is taken, it is reused only when it already serves this chat page (index.html carries the
  marker name="extensa-chat-page"); otherwise this stops with a message before starting the engine.
- The engine is a child process in the same console, so its output stays visible here. When it exits (Ctrl+C, an
  error, or the console window being closed), the page server stops with it: it is a thread of this process, so no
  separate server process is ever left behind and no other process is touched.

With --open-if-running it only checks whether an engine already answers on <engine-port>: exit 0 after opening the
page if it does (and the page is served), 1 if the engine runs without our page, 2 if no engine runs.
Set EXTENSA_NO_BROWSER=1 to skip opening the browser.
"""

import http.server
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

MARKER = b'name="extensa-chat-page"'
DEFAULT_ENGINE_PORT = 8087


def say(msg):
    print("[chat] " + msg, flush=True)


def http_get(url, timeout=2.0, limit=65536):
    """Returns (status, body) or (None, b'') when nothing answers. Never uses a proxy (127.0.0.1 only)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as r:
            return r.status, r.read(limit)
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception:
        return None, b""


def engine_running(port):
    status, _ = http_get("http://127.0.0.1:%d/health" % port)
    return status == 200


def page_is_ours(port):
    status, body = http_get("http://127.0.0.1:%d/" % port)
    return status == 200 and MARKER in body


def page_url(page_port, engine_port):
    url = "http://127.0.0.1:%d/" % page_port
    if engine_port != DEFAULT_ENGINE_PORT:
        url += "?port=%d" % engine_port
    return url


def open_browser(url):
    if os.environ.get("EXTENSA_NO_BROWSER") == "1":
        say("EXTENSA_NO_BROWSER=1: not opening the browser. Open " + url)
        return
    webbrowser.open(url)


class PageServer(http.server.ThreadingHTTPServer):
    # Windows SO_REUSEADDR would let this bind a port another server already listens on; ask for the port
    # exclusively instead, so "port taken" is detected.
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_handler(index_path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, head_only):
            path = self.path.split("?", 1)[0].split("#", 1)[0]
            if path not in ("/", "/index.html"):
                self.send_error(404)
                return
            try:
                with open(index_path, "rb") as f:
                    body = f.read()
            except OSError:
                self.send_error(500, "index.html missing")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def do_GET(self):
            self._send(False)

        def do_HEAD(self):
            self._send(True)

        def log_message(self, fmt, *args):  # keep the engine's console output readable
            pass

    return Handler


def parse_args(argv):
    opts = {"engine_port": DEFAULT_ENGINE_PORT, "page_port": 8088, "web": None, "open_if_running": False}
    engine_cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, engine_cmd = argv[:i], argv[i + 1:]
    it = iter(argv)
    for a in it:
        if a == "--engine-port":
            opts["engine_port"] = int(next(it))
        elif a == "--page-port":
            opts["page_port"] = int(next(it))
        elif a == "--web":
            opts["web"] = next(it)
        elif a == "--open-if-running":
            opts["open_if_running"] = True
        else:
            raise ValueError("unknown argument " + a)
    for k in ("engine_port", "page_port"):
        if not 1 <= opts[k] <= 65535:
            raise ValueError("%s out of range: %d" % (k, opts[k]))
    return opts, engine_cmd


def main():
    try:
        opts, engine_cmd = parse_args(sys.argv[1:])
    except (ValueError, StopIteration) as e:
        say("bad arguments: %s" % e)
        return 2
    eport, pport = opts["engine_port"], opts["page_port"]
    url = page_url(pport, eport)

    if opts["open_if_running"]:
        if not engine_running(eport):
            return 2
        if page_is_ours(pport):
            say("extensa is already running on port %d; opening the chat page." % eport)
            open_browser(url)
            return 0
        say("An engine already answers on 127.0.0.1:%d, but port %d does not serve the chat page." % (eport, pport))
        say("Close that engine first, or set EXTENSA_PORT to another port, then run this again.")
        return 1

    if not engine_cmd or not opts["web"]:
        say("usage: chat_launcher.py --engine-port N --page-port N --web DIR -- ENGINE COMMAND...")
        return 2
    index_path = os.path.join(opts["web"], "index.html")
    if not os.path.isfile(index_path):
        say("chat page not found: " + index_path)
        return 1

    httpd = None
    try:
        httpd = PageServer(("127.0.0.1", pport), make_handler(index_path))
    except OSError as e:
        if page_is_ours(pport):
            say("Port %d already serves the chat page (another launcher); using it." % pport)
        else:
            say("Port %d is in use by another program (%s)." % (pport, e.strerror or e))
            say("Close that program, or pick another port for the chat page, e.g.  set CHAT_PORT=8090  then run this")
            say("again from the same window.")
            return 1
    if httpd is not None:
        threading.Thread(target=httpd.serve_forever, name="chat-page", daemon=True).start()
        say("Chat page: %s (serves %s only)" % (url, index_path))

    try:
        engine = subprocess.Popen(engine_cmd)
    except OSError as e:
        say("could not start the engine (%s): %s" % (e, engine_cmd[0]))
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        return 1
    say("Engine started (PID %d). It takes about a minute to load; the page shows \"Ready\" when it can answer." % engine.pid)
    open_browser(url)

    rc = None
    stop_deadline = None
    stop_requested = False
    while rc is None:
        try:
            rc = engine.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            if stop_deadline is not None and time.monotonic() > stop_deadline:
                say("The engine did not stop in time; ending it.")
                engine.terminate()
                stop_deadline = None
        except KeyboardInterrupt:
            # Ctrl+C reaches the engine too (same console); give it time to stop cleanly.
            if not stop_requested:
                say("Stopping...")
                stop_requested = True
                stop_deadline = time.monotonic() + 20.0

    if httpd is not None:
        httpd.shutdown()
        httpd.server_close()
        say("Chat page server stopped.")
    # Windows reports NTSTATUS codes such as 0xC000013A (closed with Ctrl+C) as large unsigned numbers.
    say("Engine exited with code %d%s." % (rc, " (0x%08X)" % (rc & 0xFFFFFFFF) if not 0 <= rc <= 255 else ""))
    if stop_requested:
        return 0  # stopped on purpose with Ctrl+C: not an error
    return rc if 0 <= rc <= 255 else 1


if __name__ == "__main__":
    sys.exit(main())
