"""Small backend factory; persistence and resume belong to the harness."""
def create_backend(config):
    if config.model_type == 'hl-agent':
        from .hl_agent.client import HLAgentBackend
        return HLAgentBackend(config.api, config.credential_env, max_input_tokens=config.max_input_tokens)
    if config.model_type == 'rule-agent':
        from .rule_agent.client import RuleBackend
        return RuleBackend(config.api, config.credential_env, max_input_tokens=config.max_input_tokens)
    if config.model_type == 'tree-agent':
        from .tree_agent.client import AgentBackend
        return AgentBackend(config.api, config.credential_env, max_input_tokens=config.max_input_tokens)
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
    if config.model_type == 'hl-agent':
        from .hl_agent.adapter import HLAgentSystemModel
        return HLAgentSystemModel
    if config.model_type == 'rule-agent':
        raise ValueError("Use generate-rules for rule-agent")
    if config.model_type == 'tree-agent':
        from .tree_agent.adapter import TreeAgentSystemModel
        return TreeAgentSystemModel
    if config.model_type == 'llm':
        from .llm import LLMSystemModel
        return LLMSystemModel
    from .jev.adapter import JevSystemModel
    return JevSystemModel


def processing_signature(config):
    signature = _base_signature(config)
    if config.rules_dir:
        from ..rules import fingerprint, read_metadata
        signature.update(processing=config.experiment_protocol, rule_placement=config.rule_placement,
                         rules_fingerprint=fingerprint(read_metadata(config.rules_dir)))
    return signature


def _base_signature(config):
    if config.model_type in ('tree-agent', 'rule-agent', 'hl-agent'):
        from dataclasses import asdict

        from ..config import TREE_ONLY_SETTINGS
        from .tree_agent.docker_sandbox import image_id
        agent = asdict(config.agent)
        if config.model_type != 'hl-agent':
            agent = {k: v for k, v in agent.items() if not k.startswith('hl_')}
        else:
            agent.pop('hl_candidate_concurrency', None)
        if config.model_type != 'rule-agent':
            agent.pop('max_rule_chars')  # Preserve existing tree-agent resume signatures.
        else:
            agent = {k: v for k, v in agent.items() if k not in TREE_ONLY_SETTINGS}
        return {'processing': config.experiment_protocol, 'image': image_id(config.agent.docker_image),
                    'agent': agent, 'protocol': config.api.protocol, 'options': config.api.options,
                    'pin': config.api.pin_model_snapshot, 'max_input_tokens': config.max_input_tokens}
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
    if config.model_type in ('tree-agent', 'hl-agent'):
        return {'output': 'finite_float', 'version': config.experiment_protocol}
    if config.model_type == 'llm':
        from .llm import LLM_REGRESSION_POLICY
        return LLM_REGRESSION_POLICY
    from ..regression import REGRESSION_POLICY
    return REGRESSION_POLICY


def decision_policy(config):
    if config.model_type in ('tree-agent', 'hl-agent'):
        return {'prediction': 'probability_argmax', 'request_layout': config.experiment_protocol}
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
