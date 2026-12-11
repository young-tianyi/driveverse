"""Public configuration for running an existing benchmark case."""
from pathlib import Path
import re
from urllib.parse import urlsplit

from closed_loop.evaluation.trajectory_policy import FACTORY as TRAJECTORY_FACTORY, validate_settings as validate_trajectory
from closed_loop.runtime.config import ROOT, read_runtime_json

SCHEMA = 'driveverse.evaluation.v1'
BUILTINS = {
    'policy': {
        'constant': 'closed_loop.evaluation.multiview:create_diagnostic_policy',
        'http': 'examples.http_policy_agent:create_multiview_policy',
        'vlm': 'closed_loop.evaluation.multiview_policy:create_policy',
        'trajectory': TRAJECTORY_FACTORY,
    },
    'world_model': {
        'geometry': 'closed_loop.evaluation.multiview:create_geometry',
        'opendwm': 'closed_loop.model_adapters.opendwm_multiview:create_world_model',
        'driveforge': 'closed_loop.model_adapters.driveforge_multiview:create_world_model',
    },
}


def load_deployment(path):
    if path is None:
        return {}
    data = read_runtime_json(path)
    allowed = {'schema_version', 'policy', 'world_model', 'actor', 'views'}
    if not isinstance(data, dict) or data.get('schema_version') != SCHEMA or set(data) - allowed:
        raise ValueError(f'{path}: expected a {SCHEMA} evaluation profile')
    if 'actor' in data:
        actor = data['actor']
        if not isinstance(actor, dict) or set(actor) - {'mode', 'model', 'config_prefix'}:
            raise ValueError('actor supports mode, model and config_prefix')
        if actor.get('mode', 'online') not in ('online', 'recorded'):
            raise ValueError('actor.mode must be online or recorded')
        if ('model' in actor or 'config_prefix' in actor) and (
                not isinstance(actor.get('model'), str) or not actor['model'].strip()
                or not valid_prefix(actor.get('config_prefix'))):
            raise ValueError('actor.model and actor.config_prefix must be provided together')
    if 'views' in data:
        views = data['views']
        if (not isinstance(views, list) or not views
                or any(not isinstance(view, str) or not re.fullmatch('[a-z0-9_]+', view) for view in views)
                or len(set(views)) != len(views)):
            raise ValueError('views must be an ordered list of unique lowercase camera IDs')
    return data


def adapter_definition(kind, value, parent):
    """Accept a built-in name, an inline factory or a legacy adapter JSON file."""
    if isinstance(value, str):
        if value in BUILTINS[kind]:
            value = {'adapter': value}
        else:
            path = parent / value
            if path.suffix != '.json':
                raise ValueError(f'{kind}: unknown adapter {value!r}. Use a built-in name or an adapter JSON path.')
            value = read_runtime_json(path)
    if not isinstance(value, dict) or ('adapter' in value) == ('factory' in value):
        raise ValueError(f'{kind}: use a built-in adapter or factory: "module:function"')
    settings = value.get('settings', {})
    if not isinstance(settings, dict):
        raise ValueError(f'{kind}.settings must be a JSON object')
    settings = settings.copy()
    if 'adapter' in value:
        name = value['adapter']
        if not isinstance(name, str) or name not in BUILTINS[kind]:
            raise ValueError(f'{kind}.adapter must be one of {", ".join(BUILTINS[kind])}')
        factory = BUILTINS[kind][name]
        if name == 'opendwm':
            settings = {'decision_mode': 'full_chunk', 'config': str(ROOT/'configs/opendwm_scene.example.json'),
                        **settings}
    else:
        factory = value['factory']
    if not isinstance(factory, str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', factory):
        raise ValueError(f'{kind}.factory must be module:function')
    if factory == BUILTINS['policy']['http']:
        validate_url(settings.get('url'), 'policy.settings.url')
    if factory == BUILTINS['world_model']['opendwm']:
        if settings.get('decision_mode', '4hz') not in ('4hz', 'full_chunk'):
            raise ValueError('OpenDWM world_model.settings.decision_mode must be full_chunk or 4hz')
        validate_opendwm_paths(settings)
    if factory == BUILTINS['world_model']['driveforge']:
        if settings.get('decoder', 'native') not in ('native', 'super'):
            raise ValueError('DriveForge world_model.settings.decoder must be native or super')
        validate_driveforge_paths(settings)
    return dict(factory=factory, settings=settings)


def validate_url(value, field):
    if isinstance(value, str):
        url = urlsplit(value)
        if (url.scheme in ('http', 'https') and url.hostname and url.username is None and url.password is None
                and not url.query and not url.fragment):
            return
    raise ValueError(f'{field} must be an HTTP(S) base URL without credentials, query or fragment')


def validate_opendwm_paths(settings, *, check_assets=False):
    root = settings.get('model_root')
    if not isinstance(root, str) or not Path(root).expanduser().is_dir():
        raise ValueError('OpenDWM requires an existing world_model.settings.model_root directory')
    root = Path(root).expanduser().resolve()
    paths = {
        'python': settings.get('python', root/'.venv/bin/python'),
        'config': settings.get('config', Path(__file__).resolve().parents[2]/'configs/opendwm_scene.example.json'),
    }
    for name, path in paths.items():
        if not isinstance(path, (str, Path)) or not Path(path).expanduser().is_file():
            raise ValueError(f'OpenDWM world_model.settings.{name} does not point to an existing file: {path}')
    if check_assets:
        if not (root/'repos/OpenDWM/src/dwm').is_dir():
            raise ValueError(f'OpenDWM source package missing under {root/"repos/OpenDWM/src"}')
        config = read_runtime_json(Path(paths['config']).expanduser(),
                                   environment={'DRIVEVERSE_OPENDWM_ROOT': str(root)})
        pipeline = config.get('pipeline') if isinstance(config, dict) else None
        if not isinstance(pipeline, dict):
            raise ValueError('OpenDWM scene config requires a pipeline object')
        checkpoint = pipeline.get('model_checkpoint_path')
        if not isinstance(checkpoint, str) or not Path(checkpoint).is_file():
            raise ValueError(f'OpenDWM model checkpoint does not exist: {checkpoint}')
        base = pipeline.get('pretrained_model_name_or_path')
        if not isinstance(base, str) or not base or (Path(base).is_absolute() and not Path(base).is_dir()):
            raise ValueError(f'OpenDWM base model directory does not exist: {base}')


def validate_driveforge_paths(settings, *, check_assets=False):
    root = settings.get('driveforge_root')
    if not isinstance(root, str) or not Path(root).expanduser().is_dir():
        raise ValueError('DriveForge requires an existing world_model.settings.driveforge_root directory')
    ckpt = settings.get('checkpoint')
    if not isinstance(ckpt, str) or not Path(ckpt).expanduser().is_file():
        raise ValueError(f'DriveForge checkpoint does not exist: {ckpt}')
    aux = settings.get('aux_dir')
    if not isinstance(aux, str) or not Path(aux).expanduser().is_dir():
        raise ValueError(f'DriveForge aux_dir does not exist: {aux}')
    py = settings.get('python')
    if py is not None and (not isinstance(py, str) or not Path(py).expanduser().is_file()):
        raise ValueError(f'DriveForge worker python does not exist: {py}')
    if check_assets:
        root_p = Path(root).expanduser().resolve()
        if not (root_p / 'driveforge').is_dir():
            raise ValueError(f'DriveForge package directory missing under {root_p}')
        aux_p = Path(aux).expanduser().resolve()
        for rel in ('Wan2.2_VAE.pth', 'models_t5_umt5-xxl-enc-bf16.pth', 'google/umt5-xxl/spiece.model'):
            if not (aux_p / rel).exists():
                raise ValueError(f'DriveForge aux asset missing: {aux_p / rel}')


def valid_prefix(value):
    return isinstance(value, str) and re.fullmatch('[A-Z_][A-Z0-9_]*', value)


def require_vlm(settings):
    """Check that an explicitly configured API route will not fall back to another provider."""
    from closed_loop.agents.scenario_director import _config_value

    prefix = settings.get('config_prefix')
    if not valid_prefix(prefix):
        raise ValueError('config_prefix must name an environment variable prefix')
    validate_url(_config_value(prefix+'_BASE_URL'), prefix+'_BASE_URL')
    if not _config_value(prefix+'_API_KEY', allow_empty=True):
        raise ValueError(f'configure {prefix}_API_KEY privately')
    api_format = _config_value(prefix+'_API_FORMAT')
    if api_format and api_format not in ('chat', 'responses'):
        raise ValueError(f'{prefix}_API_FORMAT must be chat or responses')
