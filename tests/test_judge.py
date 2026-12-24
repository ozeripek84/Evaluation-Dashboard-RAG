import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("deepeval")

from rag_evalkit import judge, llm

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))
CASE = ("How long?", "Up to 3 months.", "3 months")


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A fake provider that speaks all three APIs and remembers what it was sent."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.partition("?")[0]
            key = self.headers["x-api-key"] or self.headers["Authorization"].removeprefix("Bearer ")
            fake.seen.append((path, key, body))
            text = fake.output if isinstance(fake.output, str) else json.dumps(fake.output)
            reply = {
                "/v1/chat/completions": {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": fake.stop or "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
                "/v1/messages": {
                    "id": "msg",
                    "type": "message",
                    "role": "assistant",
                    "model": "m",
                    "content": [{"type": "text", "text": text}],
                    "stop_reason": fake.stop or "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
                "/v1/systemone": {
                    "model": "m",
                    "answers": {"right": {"type": "noul", "noul": fake.output}},
                    "usage": {"input_tokens": 10, "output_tokens": 1},
                },
            }[path]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    fake = HTTPServer(("127.0.0.1", 0), Handler)
    fake.seen, fake.stop, fake.output = [], None, {"right": True}
    fake.url = f"http://127.0.0.1:{fake.server_port}"
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in ("LLM_PROVIDER", "LLM_MODEL", "OLLAMA_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", fake.url + "/v1")
    yield fake
    fake.shutdown()
    fake.server_close()


@pytest.mark.parametrize(
    "file, path, key, model",
    [
        ("", "/v1/chat/completions", "ollama", "qwen3.5:4b"),
        ("LLM_MODEL=other", "/v1/chat/completions", "ollama", "other"),
        (
            "LLM_PROVIDER=openai\nLLM_MODEL=mine\nOPENAI_BASE_URL={url}/v1\nOPENAI_API_KEY=secret",
            "/v1/chat/completions",
            "secret",
            "mine",
        ),
        (
            "LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY=secret\nANTHROPIC_BASE_URL={url}",
            "/v1/messages",
            "secret",
            "claude-opus-5-6",
        ),
    ],
)
def test_every_way_to_bring_a_model(server, monkeypatch, tmp_path, file, path, key, model):
    # Set and delete, so that monkeypatch also takes away what the .env file adds.
    for line in file.splitlines() + ["ANTHROPIC_API_KEY="]:
        monkeypatch.setenv(line.partition("=")[0], "")
        monkeypatch.delenv(line.partition("=")[0])
    (tmp_path / ".env").write_text(file.replace("{url}", server.url))
    assert judge.grade(llm.connect(), "yes_no", *CASE)["right"] is True
    ((seen_path, seen_key, body),) = server.seen
    assert (seen_path, seen_key, body["model"]) == (path, key, model)


def test_a_wrong_provider_and_a_missing_model_are_explained(server, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openal")
    with pytest.raises(llm.LLMError, match="expected one of ollama, openai, anthropic"):
        llm.connect()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(llm.LLMError, match="LLM_MODEL"):
        llm.connect()


@pytest.mark.parametrize(
    "method, output, right",
    [
        ("yes_no", {"right": False}, False),
        ("facts", {"asked_fact": "3 months", "fact_in_answer": "3 months", "right": True}, True),
        ("geval", {"reason": "same", "score": 9}, True),
        ("geval", {"reason": "other", "score": 2}, False),
        ("decision", 0.97, True),
        ("decision", 0.03, False),
    ],
)
def test_methods(server, method, output, right):
    server.output = output
    verdict = judge.grade(llm.connect(), method, *CASE)
    assert (verdict["right"], verdict["tokens_in"]) == (right, 10)
    sent = json.dumps(server.seen[0][2])
    assert all(text in sent for text in CASE)
    assert judge.RULE[0] in sent


@pytest.mark.parametrize(
    "output, stop", [("Yes, it is right.", None), ({"right": True}, "length"), ({"answer": 1}, None)]
)
def test_no_usable_output_is_no_verdict(server, output, stop):
    server.output, server.stop = output, stop
    verdict = judge.grade(llm.connect(), "yes_no", *CASE)
    assert verdict["right"] is None
    assert verdict["error"]


def test_fill_judges_only_the_rows_that_need_it(server):
    server.output = {"right": True}
    text = dict(zip(("question", "reference", "answer"), CASE, strict=True))
    run = {
        "settings": {"top_k": 5},
        "rows": [
            {"id": "a", "answerable": True, "answered": True, **text},
            {"id": "b", "answerable": True, "answered": False},
            {"id": "c", "answerable": True, "answered": True, "correct": False},
            {"id": "d", "answerable": False, "answered": True},
        ],
    }
    assert judge.fill(run, llm.connect(), "yes_no") == []
    assert [r.get("correct") for r in run["rows"]] == [True, False, False, None]
    assert run["settings"] == {"top_k": 5, "judge": "qwen3.5:4b, yes_no"}
    assert len(server.seen) == 1


def test_judge_set_has_a_label_for_every_answer_and_damage_changes_the_fact():
    import trust_judge as script

    answers = script.load()
    assert len({a["id"] for a in answers}) == len(answers) == 160
    broken = script.damaged(answers)
    assert [a["kind"] for a in broken] == ["swapped"] * 40 + ["changed"] * 40
    original = {a["id"]: a["answer"] for a in answers}
    assert all(a["answer"] != original[a["id"]] and not a["label"] for a in broken)
    assert script.other_numbers("£41,700 for 7 days") == "£74,933 for 9 days"
