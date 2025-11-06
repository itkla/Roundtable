#!/usr/bin/env python3
"""Run the Roundtable web server with configurable port."""

import sys
import uvicorn


def main():
    port = 8000

    # Allow port override via command line argument
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            print(f"Invalid port: {sys.argv[1]}")
            print("Usage: python run_server.py [port]")
            sys.exit(1)

    print(f"Starting Roundtable web server on http://localhost:{port}")
    print("Press Ctrl+C to stop")

    uvicorn.run("roundtable.web.server:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
