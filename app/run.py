"""Start the EduGuard AI web app and open it in the browser.

    python app/run.py                 # http://127.0.0.1:8000
    python app/run.py --port 8080 --no-browser
    python app/run.py --host 0.0.0.0  # let other devices on the same Wi-Fi open it
"""

import argparse
import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn


def open_when_ready(url, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "health", timeout=2) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(0.5)


def port_free(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "::") else host, port)) != 0


def eduguard_running(url):
    try:
        with urllib.request.urlopen(url + "health", timeout=2) as response:
            return "models_loaded" in json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description="Run the EduGuard AI web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown}:{args.port}/"
    if not port_free(args.host, args.port):
        if eduguard_running(url):
            print(f"EduGuard AI is already running on {url}; opening it.")
            if not args.no_browser:
                webbrowser.open(url)
            return
        busy = args.port
        args.port = next((p for p in range(busy + 1, busy + 20) if port_free(args.host, p)), None)
        if args.port is None:
            sys.exit(f"Port {busy} and the next 19 ports are busy. Pass a free one with --port.")
        url = f"http://{shown}:{args.port}/"
        print(f"Port {busy} is used by another program, so EduGuard AI will use {args.port}.")
    print(f"Starting EduGuard AI on {url} (loading the five stored models once, about 5 s)...")
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
