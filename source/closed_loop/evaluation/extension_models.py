"""Role defaults for new extensions; historical runs keep their saved configs."""
DEFAULT_MODELS = {'director': 'claude-opus-5-5', 'actor': 'claude-opus-5-5',
                  'ego': 'claude-opus-5-5'}
ACTOR_CONFIG_PREFIX = 'ACTOR_DRIVING'


def configure_actor(config, *, model=None, config_prefix=ACTOR_CONFIG_PREFIX):
    settings = config['actor_agent']['settings']
    settings.update(model=model or DEFAULT_MODELS['actor'], config_prefix=config_prefix)


def saved_models(config, plan):
    """Read model identities from the actual run rather than today's defaults."""
    actor = config.get('actor_agent', {}).get('settings', {}).get('model')
    policy = config.get('agent', {}).get('settings', {}).get('policy_settings', {})
    return {'director': plan.get('model_requested', 'claude-opus-5-5'),
            'actor': actor or 'claude-opus-5-5',
            'ego': policy.get('model') or 'claude-opus-5-5'}
