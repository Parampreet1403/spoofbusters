"""Download data and submit predictions to the Simudyne Pulse hackathon API.

    python pulse.py download          # train.zip + public_test.zip into data/
    python pulse.py submit <file>     # upload predictions parquet/csv
    python pulse.py leaderboard

API key: PULSE_API_KEY env var (also read from the Windows user environment, so `setx` works without restarting).
"""
import os
import sys
import zipfile
from pathlib import Path

import requests

API = "https://f-hackathon-api-f-hackathon.apps.pulse.gcp.simudyne.com"
DATA = Path(__file__).parent / "data"


def key() -> str:
    k = os.environ.get("PULSE_API_KEY")
    for env in (Path(__file__).parent / ".env", Path(__file__).parent.parent / ".env"):
        if not k and env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("PULSE_API_KEY="):
                    k = line.split("=", 1)[1].strip().strip("'\"")
    if not k and sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                k = winreg.QueryValueEx(h, "PULSE_API_KEY")[0]
        except OSError:
            pass
    if not k:
        sys.exit("PULSE_API_KEY not set. Run: setx PULSE_API_KEY pk_...")
    return k


def headers():
    return {"X-API-Key": key()}


def download():
    DATA.mkdir(exist_ok=True)
    for split, route in [("train", "train"), ("public_test", "public-test")]:
        z = DATA / f"{split}.zip"
        if not (DATA / split).exists():
            print(f"downloading {split} ...", flush=True)
            with requests.get(f"{API}/hackathon/{route}", headers=headers(), stream=True, timeout=1200) as r:
                r.raise_for_status()
                with open(z, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            zipfile.ZipFile(z).extractall(DATA)
            print(f"  -> {DATA / split}", flush=True)


def submit(path: str):
    with open(path, "rb") as fh:
        r = requests.post(f"{API}/hackathon/submissions", headers=headers(),
                          files={"file": (Path(path).name, fh)}, timeout=600)
    r.raise_for_status()
    print(r.json())


def leaderboard():
    r = requests.get(f"{API}/hackathon/leaderboard", headers=headers(), timeout=60)
    r.raise_for_status()
    print(r.json())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "download"
    {"download": download, "leaderboard": leaderboard}.get(cmd, lambda: submit(sys.argv[2]))()
