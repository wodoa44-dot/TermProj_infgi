"""Start the local Room Planner application and inference API."""

import argparse
import json
import os
import threading
import time
import webbrowser

from urllib.error import URLError
from urllib.request import urlopen

import uvicorn


def check_model_readiness():
    """Check whether the required AI model assets are prepared."""

    from server import health

    status = health()
    floorplan = status.get("floorplan", {})
    final_model = floorplan.get("final", {})

    if final_model.get("status") != "ready":
        print("[ERROR] Required AI model assets are missing.")
        print("Please run setup.bat before starting Room Planner.")
        return False

    print("[OK] CubiCasa and HAWP model assets are ready.")
    return True


def open_browser_when_ready(server, host, port):
    """Open the browser after the local server becomes available."""

    browser_host = host

    if host == "0.0.0.0":
        browser_host = "127.0.0.1"
    elif host == "::":
        browser_host = "[::1]"
    elif ":" in host:
        browser_host = f"[{host}]"

    base_url = f"http://{browser_host}:{port}"
    health_url = f"{base_url}/api/health"

    deadline = time.monotonic() + 60

    while time.monotonic() < deadline:

        if server.should_exit:
            return

        if server.started:
            try:
                with urlopen(health_url, timeout=2) as response:

                    data = json.load(response)

                    if (
                        data.get("application") == "Room Planner"
                        and data.get("status") == "ok"
                    ):
                        print("[OK] AI server connected.")
                        print(f"[OK] Application URL: {base_url}")

                        if not webbrowser.open(base_url):
                            print("Please open the URL manually.")

                        return

            except (URLError, OSError, ValueError):
                pass

        time.sleep(0.5)

    print("[WARNING] Automatic browser launch failed.")
    print(f"Please open {base_url} manually.")


def main():

    # Step 1. Parse server configuration.
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--host",
        default="127.0.0.1"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "3000"))
    )

    parser.add_argument(
        "--strictPort",
        action="store_true",
        help=argparse.SUPPRESS
    )

    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the server without opening a browser."
    )

    arguments = parser.parse_args()

    print()
    print("=" * 50)
    print("          ROOM PLANNER - APPLICATION")
    print("=" * 50)
    print()

    # Step 2. Verify model readiness.
    print("[1/3] Checking AI model assets...")

    if not check_model_readiness():
        return 1

    # Step 3. Configure the local server.
    print("[2/3] Starting local inference server...")

    config = uvicorn.Config(
        "server:app",
        host=arguments.host,
        port=arguments.port
    )

    server = uvicorn.Server(config)

    # Step 4. Open the browser when the server is ready.
    if not arguments.no_browser:

        print("[3/3] Preparing browser launch...")

        browser_thread = threading.Thread(
            target=open_browser_when_ready,
            args=(
                server,
                arguments.host,
                arguments.port
            ),
            daemon=True
        )

        browser_thread.start()

    else:
        print("[3/3] Automatic browser launch disabled.")

    # Step 5. Run the application.
    server.run()

    return 0 if server.started else 1


if __name__ == "__main__":
    raise SystemExit(main())