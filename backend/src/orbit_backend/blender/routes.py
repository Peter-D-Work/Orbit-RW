"""HTTP endpoint serving the packaged ORBIT Blender add-on (PET-188)."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

_TOOLS_DIR = Path(__file__).resolve().parents[4] / "tools"
if (_TOOLS_DIR / "blender_addon").is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from blender_addon.packaging import ZIP_FLAVORS, addon_filename, build_addon_zip  # noqa: E402

router = APIRouter(tags=["blender"])


@router.get("/api/v1/blender-addon")
def download_blender_addon(flavor: str = "extension") -> Response:
    """Download the packaged Blender add-on ZIP (4.2+ extension or 3.6-4.1 legacy)."""
    if flavor not in ZIP_FLAVORS:
        raise HTTPException(
            status_code=400,
            detail="flavor must be 'extension' (Blender 4.2+) or 'legacy' (Blender 3.6-4.1)",
        )
    try:
        payload = build_addon_zip(flavor)
    except Exception as exc:  # noqa: BLE001 - packaging failure is a server-side error
        raise HTTPException(
            status_code=500,
            detail="failed to package the Blender add-on",
        ) from exc
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{addon_filename(flavor)}"'},
    )
