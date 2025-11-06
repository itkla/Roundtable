"""FastAPI web server for Roundtable discussions."""

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from roundtable.config import RoundtableConfig
from roundtable.core import Roundtable

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Roundtable Web UI")

# Get the directory containing this file
BASE_DIR = Path(__file__).resolve().parent

# Set up templates and static files
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


class RoundtableSession:
    """Manages a single roundtable discussion session."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path
        self.roundtable: Optional[Roundtable] = None
        self.config: Optional[RoundtableConfig] = None

    async def initialize(self):
        """Initialize the roundtable configuration."""
        if self.config_path and self.config_path.exists():
            self.config = RoundtableConfig(self.config_path)
        else:
            # Use default config
            default_config = BASE_DIR.parent.parent / "examples" / "openrouter_free_config.yaml"
            if default_config.exists():
                self.config = RoundtableConfig(default_config)
            else:
                raise ValueError("No config file found. Please provide a valid config path.")

        participants = self.config.create_participants()
        roundtable_config = self.config.get_roundtable_config()

        self.roundtable = Roundtable(
            participants=participants,
            max_rounds=roundtable_config.get("max_rounds", 3),
            parallel_responses=roundtable_config.get("parallel_responses", True),
        )

    async def run_discussion(self, prompt: str, websocket: WebSocket):
        """Run a roundtable discussion and stream results via WebSocket."""
        if not self.roundtable:
            await self.initialize()

        # Send initial status
        await websocket.send_json(
            {
                "type": "status",
                "message": f"Starting roundtable with {len(self.roundtable.participants)} participants...",
            }
        )

        try:
            # Run the discussion with streaming
            async for event in self._stream_discussion(prompt):
                await websocket.send_json(event)

        except WebSocketDisconnect:
            # Client disconnected
            logger.info("Client disconnected during discussion")
            raise
        except Exception as e:
            logger.error(f"Error during discussion: {e}", exc_info=True)
            try:
                await websocket.send_json({"type": "error", "message": f"Error: {str(e)}"})
            except (WebSocketDisconnect, RuntimeError):
                # WebSocket already closed
                pass

    async def _stream_discussion(self, prompt: str):
        """Stream discussion events in real-time."""
        # Start discussion
        yield {
            "type": "discussion_start",
            "prompt": prompt,
            "participants": [p.name for p in self.roundtable.participants],
        }

        # Manually run the discussion round by round to stream in real-time
        self.roundtable.discussion_history = []

        for round_num in range(1, self.roundtable.max_rounds + 1):
            yield {"type": "round_start", "round": round_num}

            if self.roundtable.parallel_responses:
                # Generate all responses in parallel
                tasks = [
                    participant.respond(prompt, self.roundtable.discussion_history, round_num)
                    for participant in self.roundtable.participants
                ]
                round_messages = await asyncio.gather(*tasks)

                # Stream each message
                for msg in round_messages:
                    yield {
                        "type": "participant_response",
                        "round": round_num,
                        "participant": msg.participant_name,
                        "role": msg.role.value,
                        "content": msg.content,
                        "provider": msg.metadata.get("provider", "Unknown"),
                        "model": msg.metadata.get("model", "Unknown"),
                        "timestamp": datetime.now().isoformat(),
                        "message_id": str(uuid.uuid4()),
                    }

                self.roundtable.discussion_history.extend(round_messages)
            else:
                # Generate responses sequentially for true real-time streaming
                for participant in self.roundtable.participants:
                    msg = await participant.respond(
                        prompt, self.roundtable.discussion_history, round_num
                    )

                    # Stream immediately
                    yield {
                        "type": "participant_response",
                        "round": round_num,
                        "participant": msg.participant_name,
                        "role": msg.role.value,
                        "content": msg.content,
                        "provider": msg.metadata.get("provider", "Unknown"),
                        "model": msg.metadata.get("model", "Unknown"),
                        "timestamp": datetime.now().isoformat(),
                        "message_id": str(uuid.uuid4()),
                    }

                    self.roundtable.discussion_history.append(msg)

            yield {"type": "round_end", "round": round_num}

        # Synthesize verdict
        yield {"type": "verdict_start"}

        verdict = await self.roundtable.synthesize_verdict(topic=prompt)

        yield {
            "type": "verdict",
            "content": verdict.conclusion,
            "confidence": verdict.confidence,
            "key_points": verdict.key_points,
            "reasoning": "\n".join(verdict.supporting_evidence)
            if verdict.supporting_evidence
            else "",
            "timestamp": datetime.now().isoformat(),
        }

        yield {"type": "discussion_end"}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render the main page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time discussion streaming."""
    await websocket.accept()
    session = RoundtableSession()

    try:
        while True:
            # Wait for prompt from client
            data = await websocket.receive_json()

            if data.get("type") == "start_discussion":
                prompt = data.get("prompt", "")
                if not prompt:
                    await websocket.send_json({"type": "error", "message": "No prompt provided"})
                    continue

                # Run discussion and stream results
                await session.run_discussion(prompt, websocket)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except (WebSocketDisconnect, RuntimeError):
            # WebSocket already closed, can't send error
            logger.debug("Could not send error message - WebSocket already closed")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
