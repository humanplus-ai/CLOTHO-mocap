"""Stateful ONNX CPU implementation of the GP 267 -> 9 recurrent network."""
import json
from pathlib import Path
import numpy as np
import torch
from onnx_inference import cpu_session, sha256


class OnnxGPNetwork:
    def __init__(self, directory, checkpoint=None, threads=1):
        directory = Path(directory)
        self.directory = directory
        unified = (directory / 'gp_manifest.json').is_file()
        manifest = json.loads((directory / ('gp_manifest.json' if unified else 'manifest.json')).read_text(encoding='utf-8'))
        state_file = 'gp_initial_states.npz' if unified else 'initial_states.npz'
        if manifest.get('format_version') != 1:
            raise ValueError('Unsupported GP ONNX format')
        self.metadata = manifest['model_metadata']
        self.fps = int(self.metadata.get('fps', 60))
        if (self.fps not in (30, 60) or self.metadata.get('feature_contract') != 'fgp_lip_gp267_v1'
                or self.metadata.get('input_size') != 267 or self.metadata.get('output_size') != 9):
            raise ValueError('Unsupported GP ONNX feature contract')
        if checkpoint is not None and sha256(checkpoint) != manifest['checkpoint_sha256']:
            raise ValueError('GP ONNX checkpoint mismatch; re-export selected GP weights')
        for name in ('gp.onnx', state_file):
            if sha256(directory / name) != manifest['files'][name]:
                raise ValueError('GP ONNX checksum mismatch: ' + name)
        self.session = cpu_session(directory / 'gp.onnx', threads)
        with np.load(directory / state_file, allow_pickle=False) as state:
            self.initial = [state[k].copy() for k in ('h', 'c')]
        for value in self.initial:
            if value.shape != (3, 1, 512) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError('Invalid GP ONNX initial state')
        self.reset()
        print(f'[GP] ONNX Runtime CPU, threads={threads}, bundle={directory}', flush=True)

    def reset(self):
        self.state = [value.copy() for value in self.initial]

    def step(self, features):
        x = features.detach().cpu().numpy() if torch.is_tensor(features) else np.asarray(features)
        if x.shape != (267,) or not np.isfinite(x).all():
            raise ValueError('VR expects finite 267-D features')
        prediction, h, c = self.session.run(None, dict(features=np.asarray(x, dtype=np.float32).reshape(1, 1, 267),
                                                     h=self.state[0], c=self.state[1]))
        if prediction.shape != (1, 1, 9) or h.shape != (3, 1, 512) or c.shape != (3, 1, 512):
            raise ValueError('Invalid GP ONNX output shape')
        if not all(np.isfinite(a).all() for a in (prediction, h, c)):
            raise RuntimeError('Non-finite GP ONNX output; state not updated')
        self.state = [h, c]
        return torch.from_numpy(prediction[0, 0].copy())
