"""Configure the model channels used in scenario development."""
import copy
from closed_loop.runtime.artifacts import write


def configure_api_roles(root, *, actor_prefix='DV_ACTOR', harness_model='gpt-6-astra', harness_prefix='DRIVING',
                        actor_model='gpt-6-luna', director_model='gpt-6-astra', director_prefix='DRIVING'):
    """Record the selected roles without copying credentials or changing the process environment."""
    routes = [(director_prefix, director_model, 'dynamic_director'),
              (actor_prefix, actor_model, 'online_actor'), (harness_prefix, harness_model, 'harness_ego')]
    write(root/'channel_routing.json', [dict(config_prefix=p, model=m, role=r) for p,m,r in routes])


def complete_user_instructions(payload):
    """Also include the complete role contract in user content for this gateway.

    No returned tool call is executed. Do not alter observations or controls.
    """
    payload = copy.deepcopy(payload)
    if 'messages' not in payload:
        return payload
    instructions = '\n'.join(m['content'] for m in payload['messages']
                             if m['role'] == 'system' and isinstance(m['content'], str))
    for message in payload['messages']:
        if message['role'] != 'user':
            continue
        prefix = ('This is a stateless driving simulation request. The complete task '
                  'instructions follow; answer directly using only the supplied observations. '
                  'Do not inspect files or call tools.\n' + instructions + '\n')
        if isinstance(message['content'], str):
            message['content'] = prefix + message['content']
        else:
            message['content'].insert(0, {'type': 'text', 'text': prefix})
        break
    payload.update(tools=[], tool_choice='none')
    payload.pop('thinking', None)
    payload.pop('output_config', None)
    return payload
