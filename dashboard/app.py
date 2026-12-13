"""Compliance-analyst dashboard.   python dashboard/app.py   ->  http://localhost:8001"""
import json
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
app = FastAPI(title="Spoof alerts")


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/days")
def days():
    out = []
    for p in sorted(HERE.glob("alerts_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        s = json.loads(p.read_text())["summary"]
        out.append({k: s.get(k) for k in ("file_id", "split", "symbol", "date", "n_alerts", "order_precision")})
    return out


@app.get("/api/alerts/{file_id}")
def alerts(file_id: str):
    p = HERE / f"alerts_{file_id}.json"
    if not file_id.isalnum() or not p.exists():
        raise HTTPException(404, "no alerts for that day")
    return json.loads(p.read_text())


@app.get("/api/risk")
def risk():
    data = HERE.parent / "data"
    out = {}
    for name in ("risk", "loso"):
        f = data / f"{name}.json"
        if not f.exists():
            raise HTTPException(404, f"missing data/{name}.json")
        out[name] = json.loads(f.read_text())
    return out


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
