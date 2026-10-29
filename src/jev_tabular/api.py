"""Official SDK transport. Retries belong exclusively to the SDK."""
import uuid
import threading


class SDKBackend:
    def __init__(self, settings):
        from typesafe_sdk import TypeSafeClient, RetryPolicy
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
        response = self.client.system_one(
            state=request["state"],
            questions={"target": Choice(**request["question"])},
            model=self.resolved_model or self.settings.model,
        )
        model = response.model
        if not model or model.endswith(("latest", "-preview")) or model in {"jev", "system-one"}:
            # A server returning the requested alias has not proven an immutable version.
            # Session-scoped caching is safe even then; metadata explicitly records this.
            resolved = None
        else:
            resolved = model
        if self.resolved_model is not None and model != self.resolved_model:
            raise ValueError("Jev model changed during the run")
        if resolved:
            self.resolved_model = resolved
        answer = response.choices["target"]
        return {"model": model, "probabilities": answer.probabilities, "choice": answer.choice,
                "usage": response.usage.model_dump(), "request_id": response.request_id}

    def resolve(self):
        """One explicit probe per invocation, before any persistent cache is consulted.

        The API must disclose a concrete model name. An unresolved alias cannot safely
        identify completed experiments across invocations, so fail before dataset work.
        """
        from .classifier import JevClassifier
        import pandas as pd
        import time
        with self._resolution_lock:
            started = time.monotonic()
            classifier = JevClassifier(self, target_name="sentiment")
            frame = pd.DataFrame({"text": ["I am happy."]})
            classifier.fit(frame, ["positive"], classes=["negative", "positive"])
            response = self.predict(classifier.request(frame.iloc[0]))
            classifier._validate(response)
            if self.resolved_model is None:
                raise ValueError("API did not disclose a concrete model version; configure an immutable model name")
            self.resolution_record = {"model": response["model"], "usage": response["usage"],
                                      "request_id": response["request_id"],
                                      "seconds": time.monotonic() - started}
            return self.resolution_record

    def close(self):
        self.client.close()
