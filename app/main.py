"""FastAPI entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.database import initialize_database

configure_logging()
settings = get_settings()
initialize_database()

app = FastAPI(
    title="Account Sharing and Impersonation Detection API",
    description="Identity verification using keystroke dynamics and machine learning.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_for_local_development(request, call_next):
    """Prevent stale frontend assets while this academic demo is under active development."""

    response = await call_next(request)
    if request.url.path in {"/", "/index.html"} or request.url.path.startswith(("/app.js", "/styles.css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.include_router(router)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""

    return {"status": "ok", "app": settings.app_name}


app.mount("/", StaticFiles(directory="web", html=True), name="web")
