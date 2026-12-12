"""Small backend factory; persistence and resume belong to the harness."""
def create_backend(config):
    if config.model_type == 'llm':
        from .llm import LLMBackend
        return LLMBackend(config.api, config.credential_env,
                          regression_only=set(config.selection.problem_types) == {'regression'},
                          max_input_tokens=config.max_input_tokens)
    if config.model_type != 'jev':
        from .tfm import DecisionBackend
        return DecisionBackend(config)
    from .jev.api import SDKBackend
    return SDKBackend(config.api)


def create_model(config):
    if config.model_type == 'llm':
        from .llm import LLMSystemModel
        return LLMSystemModel
    from .jev.adapter import JevSystemModel
    return JevSystemModel


def processing_signature(config):
    if config.model_type == 'llm':
        from .llm import processing_options
        signature = {'preprocessing': 'raw-table-v1', **processing_options(config.api)}
        if config.few_shot_examples:
            signature.update(config.few_shot_options)
        return signature
    if config.model_type != 'jev':
        return {'preprocessing': 'raw-table-v1', 'processing': 'tfm-zero-shot-v1',
                'provider': config.model_type,
                'protocol': 'decisions' if config.model_type == 'openai-decisions' else config.api.protocol,
                'deployment': config.api.deployment, 'revision': config.api.revision,
                'options': config.api.options}
    return {'preprocessing': 'raw-table-v1', 'processing': 'jev-zero-shot-v1'}


def regression_policy(config):
    if config.model_type == 'llm':
        from .llm import LLM_REGRESSION_POLICY
        return LLM_REGRESSION_POLICY
    from ..regression import REGRESSION_POLICY
    return REGRESSION_POLICY


def decision_policy(config):
    if config.model_type == 'llm':
        return {'prediction': 'class_choice', 'request_layout': 'llm-json-row-v2'}
    if config.model_type != 'jev':
        return {'prediction': 'probability_argmax',
                'request_layout': 'question_features_v1' if config.batch_size > 1 else 'state_features_v1',
                'confidence': 'provider_defined', 'regression': 'expected_level'}
    return {'prediction': 'probability_argmax',
            'request_layout': 'question_features_v1' if config.batch_size > 1 else 'state_features_v1',
            'confidence': 'api_choice_confidence',
            'rounding': 'normalize_two_decimal_roundoff_capped_at_0.05'}
