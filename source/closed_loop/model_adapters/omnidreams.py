"""Campus loader using existing local weights; preserves the delivered session protocol."""
from __future__ import annotations

import copy
from pathlib import Path

from closed_loop.model_adapters.flashdreams_omnidream import FlashDreamsSession
from closed_loop.model_adapters.omnidream_initial_frame import preparation_blocks


def local_pipeline_config(settings):
    from omnidreams.config import OMNIDREAMS_PIPELINE_CONFIG

    paths = {key: Path(settings[key]).resolve() for key in (
        'checkpoint_path', 'vae_path', 'decoder_path', 'text_encoder_path')}
    for key, path in paths.items():
        if not (path.is_dir() if key == 'text_encoder_path' else path.is_file()):
            raise FileNotFoundError(f'{key}: {path}')
    config = copy.deepcopy(OMNIDREAMS_PIPELINE_CONFIG)
    config.text_encoder.model_name = str(paths['text_encoder_path'])
    config.text_encoder.revision = None
    config.image_encoder.checkpoint_path = str(paths['vae_path'])
    config.encoder.checkpoint_path = str(paths['vae_path'])
    config.decoder.checkpoint_path = str(paths['decoder_path'])
    config.diffusion_model.transformer.checkpoint_path = str(paths['checkpoint_path'])
    return config


class CampusSession(FlashDreamsSession):
    def __init__(self, settings):
        import torch

        self.torch = torch
        self.settings = settings
        self.device = settings.get('device', 'cuda:0')
        self.initial_frame_settings = settings.get('initial_frame', {})
        preparation_blocks(self.initial_frame_settings)
        if self.initial_frame_settings.get('method', 'reference') != 'reference' and not settings.get('reference_image_path'):
            raise ValueError('initial-frame preparation requires reference_image_path')
        self.pipeline = local_pipeline_config(settings).setup().to(device=torch.device(self.device))
        self.cache = None
        print('Campus OmniDreams loaded from explicit local weights', flush=True)


def load_model(settings):
    return CampusSession(settings)
