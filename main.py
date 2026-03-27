"""
AI-IDS Backend — CSE-CIC-IDS2018
FastAPI application entry point
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.routers import dashboard, traffic, models, alerts, analysis
from app.core.events import startup_handler, shutdown_handler
from config.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    await startup_handler()
    yield
    await shutdown_handler()


app = FastAPI(
    title="AI-IDS API — CSE-CIC-IDS2018",
    description="AI-powered Intrusion Detection System backend using CSE-CIC-IDS2018 dataset",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(dashboard.router, prefix="/api/dashboard", tags=["Dashboard"])
app.include_router(traffic.router,   prefix="/api/traffic",   tags=["Traffic"])
app.include_router(models.router,    prefix="/api/models",    tags=["Models"])
app.include_router(alerts.router,    prefix="/api/alerts",    tags=["Alerts"])
app.include_router(analysis.router,  prefix="/api/analysis",  tags=["Analysis"])


@app.get("/health")
async def health_check():
    return {"status": "ok", "version": "1.0.0", "dataset": "CSE-CIC-IDS2018"}
