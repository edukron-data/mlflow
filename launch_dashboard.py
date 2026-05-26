"""
Launch the MLflow tracking UI (dashboard).

Run:
    python launch_dashboard.py

Open in browser:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MLRUNS = Path(__file__).resolve().parent / "mlruns"
HOST = "127.0.0.1"
PORT = 5000


def main() -> None:
    if not MLRUNS.exists():
        print("No runs found. Train models first:")
        print("  python train_models.py")
        sys.exit(1)

    uri = MLRUNS.as_uri()
    print(f"MLflow dashboard")
    print(f"  Tracking URI : {uri}")
    print(f"  Open browser : http://{HOST}:{PORT}")
    print("  Press Ctrl+C to stop.\n")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            uri,
            "--host",
            HOST,
            "--port",
            str(PORT),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
