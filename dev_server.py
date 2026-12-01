"""Start the local HTML application and inference API on an explicit port."""

import argparse
import os

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "3000")))
    # The managed preview launcher passes Vite's strict-port switch. Uvicorn
    # already fails instead of selecting another port when a bind is occupied.
    parser.add_argument("--strictPort", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    uvicorn.run("server:app", host=arguments.host, port=arguments.port)
