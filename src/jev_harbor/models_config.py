"""Pi custom model registry. Credentials are referenced by name, never serialized."""


def models_config(model_id, endpoint, key_env, options):
    model = {
        "id": model_id,
        "reasoning": options.reasoning_effort not in (None, "off"),
        "maxTokens": options.max_output_tokens or options.max_tokens,
        "compat": {
            "supportsDeveloperRole": options.supports_developer_role,
            "supportsStore": options.supports_store,
        },
    }
    if options.reasoning_effort in ("xhigh", "max"):
        model["thinkingLevelMap"] = {options.reasoning_effort: options.reasoning_effort}
    if options.context_window:
        model["contextWindow"] = options.context_window
    return {
        "providers": {
            "custom": {
                "baseUrl": endpoint,
                "apiKey": f"${key_env}",
                "api": options.model_api or "openai-completions",
                "models": [model],
            }
        }
    }
