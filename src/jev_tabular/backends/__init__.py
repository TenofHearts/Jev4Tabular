"""Small backend factory; persistence and resume belong to the harness."""
def create_backend(config):
    if config.model_type == 'llm':
        from .llm import LLMBackend
        return LLMBackend(config.api, config.credential_env)
    from .jev.api import SDKBackend
    return SDKBackend(config.api)


def create_model(config):
    if config.model_type == 'llm':
        from .llm import LLMSystemModel
        return LLMSystemModel
    from .jev.adapter import JevSystemModel
    return JevSystemModel


def processing_signature(config):
    return {'preprocessing': 'raw-table-v1',
            'processing': 'hard-choice-v1' if config.model_type == 'llm' else 'jev-zero-shot-v1'}


def decision_policy(config):
    if config.model_type == 'llm':
        return {'prediction': 'class_choice', 'request_layout': 'chat-row-v1'}
    return {'prediction': 'probability_argmax',
            'request_layout': 'question_features_v1' if config.batch_size > 1 else 'state_features_v1',
            'confidence': 'api_choice_confidence',
            'rounding': 'normalize_two_decimal_roundoff_capped_at_0.05'}
