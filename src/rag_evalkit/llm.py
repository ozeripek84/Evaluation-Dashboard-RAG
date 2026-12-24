"""The model behind the judge. Environment variables or `.env` choose it, see `.env.example`."""

import json
import os
import time
from dataclasses import dataclass


class LLMError(RuntimeError):
    """The model gave nothing usable."""


@dataclass
class Reply:
    data: dict
    ms: float
    tokens_in: int
    tokens_out: int


class OpenAICompatible:
    """Ollama, or any service or local server with this API and JSON-schema output."""

    def __init__(self, provider: str, model: str) -> None:
        import openai

        self.model, self.settings = model, {}
        if provider == "ollama":
            address, key = os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434/v1", "ollama"
            # The same verdict every time, and no minutes of thinking on a small machine.
            self.settings = {"temperature": 0, "seed": 0, "reasoning_effort": "none"}
        else:
            address, key = os.getenv("OPENAI_BASE_URL") or None, None  # None: the client reads OPENAI_API_KEY
        self.client = openai.OpenAI(base_url=address, api_key=key, timeout=600)

    def complete(self, system: str, user: str, schema: dict) -> Reply:
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": True},
            },
            max_completion_tokens=1000,
            **self.settings,
        )
        ms = 1000 * (time.perf_counter() - started)
        choice, usage = response.choices[0], response.usage
        if choice.finish_reason != "stop":
            raise LLMError(f"the model stopped with {choice.finish_reason!r}")
        return Reply(parse(choice.message.content), ms, usage.prompt_tokens, usage.completion_tokens)

    def decide(self, state: dict, question: str, yes: str, no: str) -> Reply:
        """A decision model writes no text. It gives the probability that the answer is yes."""
        started = time.perf_counter()
        body = {
            "model": self.model,
            "state": state,
            "questions": {
                "right": {"type": "noul", "instructions": question, "criteria": {"true": yes, "false": no}}
            },
        }
        response = self.client.post("/systemone", body=body, cast_to=object)
        ms = 1000 * (time.perf_counter() - started)
        usage = response.get("usage", {})
        probability = response["answers"]["right"]["noul"]
        return Reply(
            {"probability": probability}, ms, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        )


class Claude:
    def __init__(self, provider: str, model: str) -> None:
        import anthropic

        self.model, self.client = model, anthropic.Anthropic()

    def complete(self, system: str, user: str, schema: dict) -> Reply:
        started = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        ms = 1000 * (time.perf_counter() - started)
        if response.stop_reason != "end_turn":
            raise LLMError(f"the model stopped with {response.stop_reason!r}")
        text = [block.text for block in response.content if block.type == "text"][-1]
        return Reply(parse(text), ms, response.usage.input_tokens, response.usage.output_tokens)


def parse(text: str | None) -> dict:
    try:
        return json.loads(text or "")
    except json.JSONDecodeError as error:
        raise LLMError(f"the model did not write JSON: {text!r:.200}") from error


def connect() -> OpenAICompatible | Claude:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    providers = {"ollama": OpenAICompatible, "openai": OpenAICompatible, "anthropic": Claude}
    provider = os.getenv("LLM_PROVIDER") or "ollama"
    if provider not in providers:
        raise LLMError(f"LLM_PROVIDER is {provider!r}, expected one of {', '.join(providers)}")
    model = os.getenv("LLM_MODEL") or {"ollama": "qwen3.5:4b", "anthropic": "claude-opus-5-6"}.get(provider)
    if not model:
        raise LLMError("set LLM_MODEL to the model id of your provider")
    return providers[provider](provider, model)
