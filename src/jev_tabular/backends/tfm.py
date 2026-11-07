"""Decision-model HTTP adapters; local weights run in the author's serving process.

Use HTTP directly so the pinned OpenAI SDK need not know the Decisions resource.
All providers share the existing schema, probability validation and row recovery.
"""
import json
import math
import os
import threading
import time

import httpx

from ..errors import BackendError, PredictionValidationError

PROVIDERS = {
    "openai-decisions", "h2o-lightning-31b", "h2o-lightning-4b", "jeff-1.1-medium",
    "mammoth-1", "glide-1.2", "startlux-decision-v1.1",
}


def text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)


class DecisionBackend:
    probability_rounding_digits = (2, 4)

    def __init__(self, config, *, transport=None):
        self.settings = config.api
        self.provider = config.model_type
        self.protocol = "decisions" if self.provider == "openai-decisions" else config.api.protocol
        key = os.environ.get(config.credential_env)
        if not key and self.settings.deployment != "local":
            raise ValueError(f"Missing credential environment variable: {config.credential_env}")
        self.client = httpx.Client(
            timeout=self.settings.timeout, transport=transport,
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )
        self.resolved_model = None
        self.resolution_record = None
        self._lock = threading.RLock()

    @property
    def identity(self):
        return {"endpoint": self.settings.endpoint, "requested_model": self.settings.model,
                "model": self.resolved_model, "model_type": self.provider,
                "protocol": self.protocol, "deployment": self.settings.deployment,
                "revision": self.settings.revision, "options": self.settings.options,
                "processing": "tfm-zero-shot-v1"}

    def _question(self, request, name, *, batch):
        kind = request.get("question_type", "choice")
        question = request["question"]
        instructions = question["instructions"]
        if batch:
            instructions = {"task": instructions, "features": request["state"]["features"]}
        result = {"type": kind, "instructions": text(instructions)}
        criteria = question["criteria"]
        if kind == "choice":
            if not 2 <= len(criteria) <= 255:
                raise PredictionValidationError("Decision models require 2–255 class options")
            if self.protocol == "decisions":
                result["choices"] = [{"value": key, "description": text(value)}
                                     for key, value in criteria.items()]
            else:
                result["criteria"] = {key: text(value) for key, value in criteria.items()}
        elif kind == "score":
            if not 2 <= len(criteria) <= 10:
                raise PredictionValidationError("Decision models require 2–10 score levels")
            if self.protocol == "decisions":
                result["levels"] = [{"label": str(i), "description": text(value)}
                                    for i, value in enumerate(criteria)]
            else:
                result["criteria"] = [text(value) for value in criteria]
        else:
            raise PredictionValidationError("Unsupported decision question type")
        if self.protocol == "decisions":
            result["name"] = name
        return result

    def _post(self, body):
        route = "decisions" if self.protocol == "decisions" else "systemone"
        url = f"{self.settings.endpoint.rstrip('/')}/{route}"
        for attempt in range(self.settings.retries + 1):
            try:
                response = self.client.post(url, json=body)
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == self.settings.retries:
                    raise BackendError() from None
            else:
                if response.is_success:
                    try:
                        return response.json(), (response.headers.get("x-request-id")
                                                 or response.headers.get("x-typesafe-request-id"))
                    except ValueError:
                        raise PredictionValidationError("API returned invalid JSON") from None
                if response.status_code not in {408, 409, 429, 500, 502, 503, 504} or attempt == self.settings.retries:
                    raise BackendError(response.status_code)
            time.sleep(min(0.5 * 2**attempt, 8))

    def _answer(self, answer, request, model):
        if not isinstance(answer, dict):
            return None
        kind = request.get("question_type", "choice")
        if answer.get("type") != kind:
            return None  # Includes explicit refusals, handled as row failures by the harness.
        result = {"model": model, "confidence": answer.get("confidence")}
        if kind == "choice":
            probabilities = answer.get("probabilities")
            if self.protocol == "decisions":
                if not isinstance(probabilities, list) or any(
                    not isinstance(p, dict) or not isinstance(p.get("value"), str)
                    or "probability" not in p for p in probabilities
                ):
                    return None
                if len({p["value"] for p in probabilities}) != len(probabilities):
                    return None
                probabilities = {p["value"]: p["probability"] for p in probabilities}
            result.update(choice=answer.get("choice"), probabilities=probabilities)
        else:
            # Use a validated distribution's expectation across providers, including
            # GLiDE, whose `score` is the modal level rather than the expected level.
            probabilities = answer.get("probabilities")
            if self.protocol == "decisions" and isinstance(probabilities, list):
                if any(not isinstance(p, dict) or type(p.get("value")) is not int
                       or "probability" not in p for p in probabilities):
                    return None
                if len({p["value"] for p in probabilities}) != len(probabilities):
                    return None
                probabilities = {str(p["value"]): p["probability"] for p in probabilities}
            keys = [str(i) for i in range(len(request["question"]["criteria"]))]
            if not isinstance(probabilities, dict) or set(probabilities) != set(keys):
                return None
            values = [probabilities[k] for k in keys]
            if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                   for p in values):
                return None
            total = sum(values)
            tolerances = [min(0.05, 0.5 * 10**(-d) * len(values))
                          for d in self.probability_rounding_digits
                          if all(abs(p - round(p, d)) <= 1e-12 for p in values)]
            if total <= 0 or abs(total - 1) > max([1e-5, *tolerances]) + 1e-12:
                return None
            result["score"] = sum(i * p for i, p in enumerate(values)) / total
        return result

    def _predict(self, requests, *, batch):
        if not requests or len(requests) > 50:
            raise ValueError("A batch must contain 1–50 rows")
        target = requests[0]["state"]["target_name"]
        if any(r["state"]["target_name"] != target for r in requests):
            raise ValueError("A batch must share the same target")
        names = [f"row_{i}" for i in range(len(requests))]
        questions = [self._question(r, name, batch=batch) for name, r in zip(names, requests)]
        state = {"target_name": target} if batch else requests[0]["state"]
        body = {"model": self.settings.model, **self.settings.options}
        if self.provider == "startlux-decision-v1.1":
            body["allow_none"] = False  # Classification requires a listed class.
        if self.protocol == "decisions":
            body.update(input=text(state), questions=questions)
        else:
            body.update(state=state, questions=dict(zip(names, questions)))
        response, request_id = self._post(body)
        if not isinstance(response, dict) or not isinstance(response.get("model"), str) or not response["model"]:
            raise PredictionValidationError("API response is missing model identity")
        model = response["model"]
        if self.resolved_model is not None and model != self.resolved_model:
            raise PredictionValidationError("Decision model changed during the run")
        answers = response.get("answers")
        if self.protocol == "decisions":
            if not isinstance(answers, list):
                raise PredictionValidationError("Expected a Decisions answer list")
            if any(not isinstance(a, dict) or a.get("name") not in names for a in answers):
                raise PredictionValidationError("Unexpected Decisions answer name")
            if len({a["name"] for a in answers}) != len(answers):
                raise PredictionValidationError("Duplicate Decisions answer name")
            answers = {a["name"]: a for a in answers}
        if not isinstance(answers, dict) or set(answers) - set(names):
            raise PredictionValidationError("Unexpected System One answer mapping")
        normalized = [self._answer(answers.get(name), r, model) for name, r in zip(names, requests)]
        return {"model": model, "answers": normalized,
                "usage": response.get("usage") or {}, "request_id": request_id}

    def predict_batch(self, requests):
        return self._predict(requests, batch=True)

    def predict(self, request):
        response = self._predict([request], batch=False)
        answer = response["answers"][0]
        if answer is None:
            raise PredictionValidationError("Decision answer missing, malformed or refused")
        return {**answer, "usage": response["usage"], "request_id": response["request_id"]}

    def resolve(self):
        import pandas as pd

        from .jev.classifier import JevClassifier
        with self._lock:
            started = time.monotonic()
            classifier = JevClassifier(self, target_name="sentiment")
            frame = pd.DataFrame({"text": ["I am happy."]})
            classifier.fit(frame, ["positive"], classes=["negative", "positive"])
            response = self.predict(classifier.request(frame.iloc[0]))
            classifier._validate(response)
            self.resolved_model = response["model"]
            self.resolution_record = {**response, "seconds": time.monotonic() - started}
            return self.resolution_record

    def check(self):
        return self.resolve()

    def close(self):
        self.client.close()
