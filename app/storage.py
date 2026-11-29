"""Supabase Storage REST client for private PDF storage (kb-pdfs bucket)."""

import httpx

from app.config import get_settings


def _clean_path(object_path: str) -> str:
    """Reject directory traversal or empty object keys."""
    cleaned = object_path.lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Invalid storage object path: {object_path!r}")
    return cleaned


def _headers(content_type: str | None = None) -> dict[str, str]:
    settings = get_settings()
    hdrs = {
        "apikey": settings.supabase_service_key,
        "Authorization": f"Bearer {settings.supabase_service_key}",
    }
    if content_type:
        hdrs["Content-Type"] = content_type
    return hdrs


def _is_configured() -> bool:
    s = get_settings()
    return (
        bool(s.supabase_url)
        and bool(s.supabase_service_key)
        and "<project_ref>" not in s.supabase_url
        and "<your_supabase_service_role_key>" not in s.supabase_service_key
    )


async def check_bucket_health() -> dict:
    """Verify the configured Supabase Storage bucket exists and is reachable."""
    settings = get_settings()
    if not _is_configured():
        return {"status": "unconfigured", "bucket": settings.storage_bucket}

    url = f"{settings.supabase_url.rstrip('/')}/storage/v1/bucket/{settings.storage_bucket}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=_headers())
        if resp.status_code == 200:
            data = resp.json()
            return {"status": "connected", "bucket": settings.storage_bucket, "public": data.get("public", False)}
        return {
            "status": "error",
            "bucket": settings.storage_bucket,
            "http_status": resp.status_code,
            "detail": resp.text,
        }
    except (httpx.HTTPError, ValueError) as exc:
        return {"status": "error", "bucket": settings.storage_bucket, "detail": str(exc)}


async def upload_pdf(object_path: str, pdf_bytes: bytes) -> None:
    """Upload raw PDF bytes into the private Supabase Storage bucket."""
    settings = get_settings()
    key = _clean_path(object_path)
    url = f"{settings.supabase_url.rstrip('/')}/storage/v1/object/{settings.storage_bucket}/{key}"
    hdrs = _headers("application/pdf")
    hdrs["x-upsert"] = "true"
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=hdrs, content=pdf_bytes)
        resp.raise_for_status()


async def download_pdf(object_path: str) -> bytes:
    """Download raw PDF bytes from the private Supabase Storage bucket."""
    settings = get_settings()
    key = _clean_path(object_path)
    url = f"{settings.supabase_url.rstrip('/')}/storage/v1/object/{settings.storage_bucket}/{key}"
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(url, headers=_headers())
        resp.raise_for_status()
        return resp.content


async def delete_pdf(object_path: str) -> None:
    """Delete a PDF object from Supabase Storage (ignores missing file)."""
    settings = get_settings()
    key = _clean_path(object_path)
    url = f"{settings.supabase_url.rstrip('/')}/storage/v1/object/{settings.storage_bucket}/{key}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.delete(url, headers=_headers())
        if resp.status_code not in (200, 204, 404):
            resp.raise_for_status()
