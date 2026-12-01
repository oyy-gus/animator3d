"""FastAPI server for local Roblox Animation Maker."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.pose_pipeline import extract_pose_sequence
from backend.rbxmx_exporter import export_rbxmx
from backend.retarget import retarget_pose_sequence


ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Roblox Animation Maker (Local)")

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _update_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


def _run_job(
    job_id: str,
    video_path: Path,
    rig_type: str,
    start_time: float,
    end_time: Optional[float],
    fps: float,
    smoothness: float,
    center_spot: bool,
    upper_body_only: bool,
    anim_name: str,
    loop: bool,
) -> None:
    try:
        def on_progress(stage: str, progress: int, message: str) -> None:
            _update_job(job_id, stage=stage, progress=progress, message=message)

        seq = extract_pose_sequence(
            video_path=video_path,
            start_time=start_time,
            end_time=end_time,
            target_fps=fps,
            smoothness=smoothness,
            on_progress=on_progress,
        )

        _update_job(job_id, stage="retargeting", progress=88, message=f"Retargeting to {rig_type}...")
        anim_data = retarget_pose_sequence(
            seq=seq,
            rig_type="R6" if rig_type == "R6" else "R15",
            center_spot=center_spot,
            upper_body_only=upper_body_only,
        )
        anim_data["name"] = anim_name
        anim_data["loop"] = loop

        rbxmx_text = export_rbxmx(anim_data, name=anim_name, loop=loop)

        out_json = OUTPUTS_DIR / f"{job_id}.json"
        out_rbxmx = OUTPUTS_DIR / f"{job_id}.rbxmx"
        out_json.write_text(json.dumps(anim_data), encoding="utf-8")
        out_rbxmx.write_text(rbxmx_text, encoding="utf-8")

        _update_job(
            job_id,
            status="done",
            stage="ready",
            progress=100,
            message="Animation ready!",
            result=anim_data,
            rbxmx_path=str(out_rbxmx),
            json_path=str(out_json),
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="error",
            stage="error",
            progress=0,
            message=str(exc),
            error=str(exc),
        )
    finally:
        if video_path.exists():
            try:
                video_path.unlink()
            except OSError:
                pass


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    rig_type: str = Form("R15"),
    start_time: float = Form(0.0),
    end_time: Optional[float] = Form(None),
    fps: float = Form(30.0),
    smoothness: float = Form(0.6),
    center_spot: bool = Form(True),
    upper_body_only: bool = Form(False),
    name: str = Form("GeneratedAnimation"),
    loop: bool = Form(True),
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing video file")

    job_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename).suffix or ".mp4"
    video_path = UPLOADS_DIR / f"{job_id}{suffix}"

    content = await file.read()
    video_path.write_bytes(content)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "stage": "reading",
            "progress": 2,
            "message": "Queued...",
            "error": None,
            "result": None,
        }

    t = threading.Thread(
        target=_run_job,
        args=(
            job_id,
            video_path,
            rig_type.upper(),
            start_time,
            end_time,
            fps,
            smoothness,
            center_spot,
            upper_body_only,
            name.strip() or "GeneratedAnimation",
            loop,
        ),
        daemon=True,
    )
    t.start()

    return JSONResponse({"job_id": job_id})


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> JSONResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse({
            "job_id": job["job_id"],
            "status": job["status"],
            "stage": job["stage"],
            "progress": job["progress"],
            "message": job["message"],
            "error": job["error"],
            "result": job["result"],
        })


@app.get("/api/jobs/{job_id}/download.rbxmx")
def download_rbxmx(job_id: str) -> Response:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Animation not ready")
    path = Path(job["rbxmx_path"])
    anim_name = (job["result"] or {}).get("name", "Animation")
    safe = "".join(c for c in anim_name if c.isalnum() or c in ("_", "-")) or "Animation"
    return FileResponse(
        path,
        media_type="application/xml",
        filename=f"{safe}.rbxmx",
    )


@app.get("/api/jobs/{job_id}/download.json")
def download_json(job_id: str) -> Response:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Animation not ready")
    path = Path(job["json_path"])
    anim_name = (job["result"] or {}).get("name", "Animation")
    safe = "".join(c for c in anim_name if c.isalnum() or c in ("_", "-")) or "Animation"
    return FileResponse(
        path,
        media_type="application/json",
        filename=f"{safe}.json",
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
