#!/usr/bin/env python3
"""Lightweight read-only HTTP server + periodic snapshot updater for live HTML monitoring."""
import argparse
import fcntl
import functools
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
viz_mod = importlib.import_module("07_build_monitor_and_viz")


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()


def refresh_loop(exp_dir: Path, interval: int, stop_ev: threading.Event):
    while not stop_ev.is_set():
        try:
            viz_mod.write_monitor_snapshot(exp_dir)
        except Exception as e:
            print(f"[monitor] snapshot error: {e}", flush=True)
        stop_ev.wait(interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--port", type=int, default=0, help="0 = auto choose free loopback port")
    ap.add_argument("--interval", type=int, default=15)
    args = ap.parse_args()

    mon_dir = args.exp_dir / "monitor"
    mon_dir.mkdir(parents=True, exist_ok=True)
    lock_fd = (mon_dir / "monitor.lock").open("w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[monitor] another monitor_server is already running", flush=True)
        return

    (mon_dir / "monitor.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    viz_mod.write_monitor_snapshot(args.exp_dir)

    handler = functools.partial(QuietHandler, directory=str(mon_dir))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    actual_port = server.server_address[1]
    (mon_dir / "port.txt").write_text(f"{actual_port}\n", encoding="utf-8")
    print(f"Live HTML monitor at http://127.0.0.1:{actual_port}/index.html", flush=True)

    stop_ev = threading.Event()
    t = threading.Thread(target=refresh_loop, args=(args.exp_dir, args.interval, stop_ev), daemon=True)
    t.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        server.server_close()


if __name__ == "__main__":
    main()
