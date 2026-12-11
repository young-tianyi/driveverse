"""NPC model routing, independent of the ego driving policy configuration."""
DEFAULT_NPC_MODEL = 'claude-opus-5-5'


def npc_config_prefix(model, explicit=None):
    # Astra uses the already configured Astra/Director provider. Do not send
    # the old Opus provider's credentials to that endpoint.
    return explicit or ('DIRECTOR' if model == 'gpt-6-astra' else 'ACTOR_DRIVING')
