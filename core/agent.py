"""
Ollama agent wrapper used by The Code Council.

Each Agent owns one Ollama model and keeps a short conversation history for a
single council run.
"""
import json
from dataclasses import dataclass
from typing import Generator, List, Optional

import requests

from core.config import AgentConfig, OLLAMA_BASE_URL, OLLAMA_TIMEOUT


@dataclass
class Message:
    role: str
    content: str


class Agent:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.name = cfg.name
        self.model = cfg.model
        self.history: List[Message] = []

    def reset(self):
        """Clear conversation history for a new task."""
        self.history = []

    def _build_messages(self, user_msg: str) -> List[dict]:
        messages = [{"role": "system", "content": self.cfg.system_prompt}]
        for message in self.history:
            messages.append({"role": message.role, "content": message.content})
        messages.append({"role": "user", "content": user_msg})
        return messages

    def chat(
        self,
        user_msg: str,
        stream: bool = False,
        generation: Optional[dict] = None,
    ):
        """
        Send a chat request to Ollama.

        When stream=True, returns a generator that yields text chunks. Otherwise
        returns the full response string.
        """
        default_options = {
            "temperature": 0.2,
            "top_p": 0.9,
            "num_ctx": 2048,
            "num_predict": 600,
            "repeat_penalty": 1.3,
            "repeat_last_n": 128,
            "stop": ["###", "```\n\n\n", "# But if"],
        }
        options = {**default_options, **(generation or {})}

        payload = {
            "model": self.model,
            "messages": self._build_messages(user_msg),
            "stream": stream,
            "options": options,
        }

        try:
            if stream:
                return self._stream_response(payload, user_msg)
            return self._blocking_response(payload, user_msg)
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. "
                "Is Ollama running? Run: ollama serve"
            )
        except requests.exceptions.Timeout:
            raise TimeoutError(
                f"{self.name} ({self.model}) timed out after {OLLAMA_TIMEOUT}s. "
                "Try a smaller model or increase OLLAMA_TIMEOUT."
            )

    def _blocking_response(self, payload: dict, user_msg: str) -> str:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={**payload, "stream": False},
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        self.history.append(Message("user", user_msg))
        self.history.append(Message("assistant", content))
        return content

    def _stream_response(
        self,
        payload: dict,
        user_msg: str,
    ) -> Generator[str, None, None]:
        full_response = []
        with requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={**payload, "stream": True},
            stream=True,
            timeout=OLLAMA_TIMEOUT,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue

                data = json.loads(line)
                chunk = data.get("message", {}).get("content", "")
                if chunk:
                    full_response.append(chunk)
                    yield chunk
                if data.get("done"):
                    break

        full_text = "".join(full_response)
        self.history.append(Message("user", user_msg))
        self.history.append(Message("assistant", full_text))

    def is_available(self) -> bool:
        """Check if this model is pulled in Ollama."""
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            response.raise_for_status()
            models = [model["name"] for model in response.json().get("models", [])]
            return self.model in models
        except Exception:
            return False

    def __repr__(self):
        return f"Agent({self.name} | {self.model})"
