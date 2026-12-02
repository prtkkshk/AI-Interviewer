"""Client IP behind a proxy (Vercel sets X-Forwarded-For)."""

from starlette.requests import Request


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
