"""Local A2A 1.0 transport proof, not an arbitrary code execution service."""

from __future__ import annotations

import asyncio
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

from a2a.helpers.proto_helpers import get_data_parts, new_data_message
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_rest_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    InvalidParamsError,
    Role,
    UnsupportedOperationError,
)
from starlette.applications import Starlette

from sllm.swap.fixture import BUTTONS
from sllm.swap.pipeline import Busy, run

SKILL = "fixture.button-test"


class FixtureExecutor(AgentExecutor):
    def __init__(self, directory: Path, threads: int, runtime: str):
        self.directory, self.threads, self.runtime = directory, threads, runtime

    async def execute(self, context, event_queue):
        msg = context.message
        if not msg or msg.role != Role.ROLE_USER or len(msg.parts) != 1:
            raise InvalidParamsError("Expected one user data part")
        parts = get_data_parts(msg.parts)
        data = parts[0] if parts else None
        if data not in [{"op": SKILL, "label": label} for label in BUTTONS]:
            raise InvalidParamsError("Expected fixture.button-test with label Save or Back")
        try:
            # The sync runner owns the slot through child exit, even if the caller disconnects.
            report = await asyncio.to_thread(
                run, data["label"], self.directory, self.threads, self.runtime
            )
            result = {
                "status": report["status"],
                "handoffs": [step["handoff"] for step in report["steps"]],
            }
        except Busy:
            result = {"status": "busy", "retryable": True}
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            # Do not return local paths, stderr or unverified code to the client.
            result = {"status": "failed", "retryable": False}
        await event_queue.enqueue_event(
            new_data_message(
                result,
                media_type="application/json",
                context_id=context.context_id,
            )
        )

    async def cancel(self, context, event_queue):
        raise UnsupportedOperationError("This fixture returns only synchronous messages")


def create_app(url: str, directory: Path, threads: int, runtime: str) -> Starlette:
    card = AgentCard(
        name="sLLM swap fixture",
        version="0.1.0",
        description="Two memorized button fixtures. No project access or code execution.",
        supported_interfaces=[
            AgentInterface(
                url=url,
                protocol_binding="HTTP+JSON",
                protocol_version="1.0",
            )
        ],
        capabilities=AgentCapabilities(),
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id=SKILL,
                name="Button and selector fixture",
                description="Use label Save or Back",
                tags=["demo"],
            )
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=FixtureExecutor(directory, threads, runtime),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    routes = create_agent_card_routes(card)
    routes.extend(r for r in create_rest_routes(handler) if r.path == "/message:send")

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await handler.aclose()

    return Starlette(routes=routes, lifespan=lifespan, max_body_size=8192)
