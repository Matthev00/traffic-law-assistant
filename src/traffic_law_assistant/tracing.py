"""Export agent runs to W&B Weave over OpenTelemetry."""

import base64

import wandb
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings
from wandb.errors import UsageError

from traffic_law_assistant.config import WandbSettings


def build_headers(api_key: str, settings: WandbSettings) -> dict[str, str]:
    """Build the authentication and routing headers of the Weave endpoint."""
    token = base64.b64encode(f"api:{api_key}".encode()).decode()
    return {"Authorization": f"Basic {token}", "project_id": f"{settings.entity}/{settings.project}"}


def _api_key() -> str | None:
    try:
        return wandb.Api().api_key
    except UsageError:
        return None


def configure_tracing(settings: WandbSettings) -> None:
    """Trace every agent in Weave when W&B is online and the user is logged in."""
    if settings.mode != "online" or not (api_key := _api_key()):
        return
    exporter = OTLPSpanExporter(endpoint=settings.trace_url, headers=build_headers(api_key, settings))
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    Agent.instrument_all(InstrumentationSettings(tracer_provider=provider))
