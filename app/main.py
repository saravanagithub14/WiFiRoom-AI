from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.services.websocket_hub import websocket_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="WiFiRoom AI API",
        version="0.1.0",
        description="Camera-free indoor sensing using WiFi CSI and RSSI.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="/api/v1")
    app.include_router(websocket_router)
    return app


app = create_app()
