"""Official SDK transport. Retries belong exclusively to the SDK."""
import threading
import uuid

from ...errors import PredictionValidationError
from .token_limits import MAX_BATCH_ROWS, row_question


class SDKBackend:
    def __init__(self, settings):
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        self.settings = settings
        self.client = TypeSafeClient(
            base_url=settings.endpoint, model=settings.model, timeout=settings.timeout,
            retry=RetryPolicy(max_retries=settings.retries), compression=False,
        )
        # Alias resolutions are not exposed by models.list(). Never reuse alias caches across
        # processes: the first response establishes an immutable version, if one is supplied.
        self.session = str(uuid.uuid4())
        self.resolved_model = None
        self._resolution_lock = threading.RLock()
        self.resolution_record = None

    @property
    def identity(self):
        return {"endpoint": self.settings.endpoint, "requested_model": self.settings.model,
                "model": self.resolved_model, "unresolved_session": self.session if self.resolved_model is None else None}

    def predict(self, request):
        if self.resolved_model is None:
            with self._resolution_lock:
                return self._predict(request)
        return self._predict(request)

    def _predict(self, request):
        from typesafe_sdk import Choice
        if request.get("question_type") == "score":
            from typesafe_sdk import Score
        response = self.client.system_one(
            state=request["state"],
            questions={"target": (Score if request.get("question_type") == "score" else Choice)(**request["question"])},
            model=self.resolved_model or self.settings.model,
        )
        model = self._accept_model(response.model)
        if request.get("question_type") == "score":
            return {"model": model, "score": response.scores["target"].score,
                    "usage": response.usage.model_dump(), "request_id": response.request_id}
        answer = response.choices["target"]
        return {"model": model, "probabilities": answer.probabilities, "choice": answer.choice,
                "confidence": answer.confidence,
                "usage": response.usage.model_dump(), "request_id": response.request_id}

    def _accept_model(self, model):
        if not model or model.endswith(("latest", "-preview")) or model in {"jev", "system-one"}:
            # A server returning the requested alias has not proven an immutable version.
            # Session-scoped caching is safe even then; metadata explicitly records this.
            resolved = None
        else:
            resolved = model
        if self.resolved_model is not None and model != self.resolved_model:
            raise PredictionValidationError("Jev model changed during the run")
        if resolved:
            self.resolved_model = resolved
        return model

    def predict_batch(self, requests):
        """One independent Choice per row, with features scoped to that question."""
        from typesafe_sdk import Choice
        if any(request.get("question_type") == "score" for request in requests):
            from typesafe_sdk import Score

        if not requests:
            raise ValueError("A batch must contain at least one row")
        if len(requests) > MAX_BATCH_ROWS:
            raise ValueError("A batch cannot exceed 50 rows")
        target = requests[0]["state"]["target_name"]
        if any(request["state"]["target_name"] != target for request in requests):
            raise ValueError("A batch must share the same target")
        questions = {
            f"row_{i}": (Score if request.get("question_type") == "score" else Choice)(**{k: v for k, v in row_question(request).items() if k != "type"})
            for i, request in enumerate(requests)
        }
        response = self.client.system_one(
            state={"target_name": target}, questions=questions,
            model=self.resolved_model or self.settings.model,
        )
        model = self._accept_model(response.model)
        answers = []
        for i in range(len(requests)):
            if requests[i].get("question_type") == "score":
                answer = response.scores.get(f"row_{i}")
                answers.append({"model": model, "score": answer.score} if answer is not None else None)
                continue
            answer = response.choices.get(f"row_{i}")
            answers.append({"model": model, "choice": answer.choice,
                            "confidence": answer.confidence, "probabilities": answer.probabilities}
                           if answer is not None else None)
        return {"model": model, "answers": answers, "usage": response.usage.model_dump(),
                "request_id": response.request_id}

    def resolve(self):
        """One explicit probe per invocation, before any persistent cache is consulted.

        The API must disclose a concrete model name. An unresolved alias cannot safely
        identify completed experiments across invocations, so fail before dataset work.
        """
        import time

        import pandas as pd

        from .classifier import JevClassifier
        with self._resolution_lock:
            started = time.monotonic()
            classifier = JevClassifier(self, target_name="sentiment")
            frame = pd.DataFrame({"text": ["I am happy."]})
            classifier.fit(frame, ["positive"], classes=["negative", "positive"])
            response = self.predict(classifier.request(frame.iloc[0]))
            classifier._validate(response)
            if self.resolved_model is None:
                raise PredictionValidationError("API did not disclose a concrete model version; configure an immutable model name")
            self.resolution_record = {"model": response["model"], "usage": response["usage"],
                                      "confidence": response.get("confidence"), "choice": response["choice"],
                                      "probabilities": response["probabilities"], "request_id": response["request_id"],
                                      "seconds": time.monotonic() - started}
            return self.resolution_record

    def close(self):
        self.client.close()
