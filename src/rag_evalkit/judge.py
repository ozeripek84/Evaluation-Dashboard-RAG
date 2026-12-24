"""Is an answer right? Four ways to let a language model decide, all with the same rule.

yes_no      one question, one word back
facts       the model first writes down the asked fact and what the answer says about it
geval       GEval of DeepEval: a score from 0 to 10 with a reason, right from 5
decision    for decision models such as tev1, which give a probability and write nothing
"""

import json
import os

from .llm import LLMError, Reply

RULE = [
    "The answer is right if it holds the fact that the question asks for, in agreement with the reference.",
    "A missing condition or exception is acceptable. A missing amount, date or yes/no is not.",
    "Extra text matters only if it contradicts the fact.",
    "Language, style and the way in which numbers are written do not matter.",
]
SYSTEM = "You check the answers of a question answering system.\n" + "\n".join(RULE)
BOOLEAN, TEXT = {"type": "boolean"}, {"type": "string"}


def schema(**properties) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def case(question: str, reference: str, answer: str) -> str:
    return f"Question: {question}\n\nReference: {reference}\n\nAnswer: {answer}"


def yes_no(model, *texts: str) -> tuple[bool, Reply]:
    reply = model.complete(SYSTEM, f"{case(*texts)}\n\nIs the answer right?", schema(right=BOOLEAN))
    return reply.data["right"], reply


def facts(model, *texts: str) -> tuple[bool, Reply]:
    task = (
        "First write the fact that the question asks for, as the reference gives it. Then write what the "
        'answer says about exactly this fact, or "nothing". Then decide whether the answer is right.'
    )
    reply = model.complete(
        SYSTEM, f"{case(*texts)}\n\n{task}", schema(asked_fact=TEXT, fact_in_answer=TEXT, right=BOOLEAN)
    )
    return reply.data["right"], reply


def decision(model, question: str, reference: str, answer: str) -> tuple[bool, Reply]:
    if not hasattr(model, "decide"):
        raise LLMError("the method decision needs a decision model behind LLM_PROVIDER ollama or openai")
    reply = model.decide(
        {"question": question, "reference": reference, "answer": answer},
        "Is `answer` a right answer to `question`, compared with `reference`? " + " ".join(RULE),
        yes="The asked fact is in the answer and agrees with the reference.",
        no="The asked fact is missing in the answer or differs from the reference.",
    )
    return reply.data["probability"] >= 0.5, reply


def geval(model, question: str, reference: str, answer: str) -> tuple[bool, Reply]:
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    from deepeval.metrics import GEval
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    class Adapter(DeepEvalBaseLLM):
        """Lets DeepEval use the configured model."""

        def load_model(self):
            return model

        def get_model_name(self) -> str:
            return model.model

        def generate(self, prompt: str, schema=None):
            self.reply = model.complete(
                "You are a careful evaluator.", prompt, closed(schema.model_json_schema())
            )
            return schema.model_validate(self.reply.data)

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

    adapter = Adapter(model.model)
    metric = GEval(
        name="Correctness",
        evaluation_steps=["Compare the actual output with the expected output.", *RULE],
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=adapter,
        async_mode=False,
    )
    metric.measure(
        LLMTestCase(input=question, expected_output=reference, actual_output=answer), _show_indicator=False
    )
    return metric.is_successful(), adapter.reply


def closed(generated: dict) -> dict:
    """Strict JSON-schema output does not accept a schema that allows further fields."""
    return generated | {"additionalProperties": False}


METHODS = {"yes_no": yes_no, "facts": facts, "geval": geval, "decision": decision}


def grade(model, method: str, question: str, reference: str, answer: str) -> dict:
    """The verdict with what it took. No usable output is None: neither right nor wrong."""
    try:
        verdict, reply = METHODS[method](model, question, reference, answer)
    except (LLMError, KeyError, ValueError) as error:
        return {"right": None, "error": f"{type(error).__name__}: {error}"[:200]}
    return {
        "right": bool(verdict),
        "ms": round(reply.ms),
        "tokens_in": reply.tokens_in,
        "tokens_out": reply.tokens_out,
        "output": json.dumps(reply.data, ensure_ascii=False)[:500],
    }


def fill(run: dict, model, method: str) -> list[str]:
    """Put a verdict into every row that needs one. Returns the ids that the model gave no verdict for."""
    failed = []
    for row in run["rows"]:
        if not row["answerable"] or row.get("correct") is not None:
            continue
        if not row["answered"]:
            row["correct"] = False
            continue
        row["correct"] = grade(model, method, row["question"], row["reference"], row["answer"])["right"]
        if row["correct"] is None:
            failed.append(row["id"])
    run["settings"] = run["settings"] | {"judge": f"{model.model}, {method}"}
    return failed
