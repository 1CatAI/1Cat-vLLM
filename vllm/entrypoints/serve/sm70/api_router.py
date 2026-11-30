# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse

router = APIRouter()


def _resolve_studio_redirect_url(request: Request) -> str | None:
    port = getattr(request.app.state, "onecat_studio_port", None)
    if not port:
        return None
    req_host = request.url.hostname or "127.0.0.1"
    scheme = request.url.scheme or "http"
    return f"{scheme}://{req_host}:{int(port)}/"


@router.get("/v1/sm70/acceleration")
async def acceleration(request: Request):
    config = getattr(request.app.state, "vllm_config", None)
    report = getattr(config, "sm70_acceleration_report", {})
    return JSONResponse(report)


@router.get("/v1/1cat/status")
@router.get("/v1/sm70/status")
async def onecat_status(request: Request):
    monitor = getattr(request.app.state, "onecat_status_monitor", None)
    if monitor is None:
        from vllm.entrypoints.serve.sm70.status_monitor import OneCatStatusMonitor

        config = getattr(request.app.state, "vllm_config", None)
        monitor = OneCatStatusMonitor(config)
        monitor.sample_once()
        request.app.state.onecat_status_monitor = monitor
    snap = monitor.snapshot()
    studio_url = getattr(request.app.state, "onecat_studio_url", None)
    studio_mgr = getattr(request.app.state, "onecat_studio_manager", None)
    snap["studio"] = {
        "status": getattr(studio_mgr, "status", "not_started")
        if studio_mgr is not None
        else ("managed_by_studio" if snap.get("studio_managed") else "inactive"),
        "url": studio_url,
        "port": getattr(request.app.state, "onecat_studio_port", None),
    }
    return JSONResponse(snap)


@router.get("/ui", include_in_schema=False)
@router.get("/studio", include_in_schema=False)
async def redirect_to_studio(request: Request):
    target = _resolve_studio_redirect_url(request)
    if target is not None:
        return RedirectResponse(url=target, status_code=307)
    return JSONResponse(
        {
            "detail": (
                "1Cat Studio companion UI is not active on this server. "
                "Install onecat-studio or set ONECAT_STUDIO_PATH and restart "
                "without --disable-studio."
            ),
            "status_endpoint": "/v1/1cat/status",
        },
        status_code=404,
    )


def attach_router(app):
    app.include_router(router)
