"""Delivered local-only A model, with the same geometry and native crop rules."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from .context_b import _module, make_synthesizer as make_shared_synthesizer

REFERENCE = Path(__file__).resolve().parents[3] / 'models/color_A_35k_seed42'
DEFAULT_CHECKPOINT = REFERENCE / 'color_A_seed42_best.pt'
EXPECTED_SHA256 = '07066ba9670060aa7cd9df54150fff88ab92e617bc176ef9c2662a05be13cb49'

class LocalPredictor:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, *, expected_sha256=EXPECTED_SHA256):
        path = Path(checkpoint)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError('Unexpected delivered A checkpoint')
        models = _module('_delivered_a_models', REFERENCE / 'context_models.py')
        self.preprocess = _module('_delivered_a_preprocess', REFERENCE / 'inference_preprocess.py')
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['variant'] != 'A' or ck['seed'] != 42 or ck.get('classes', models.CLASSES) != models.CLASSES:
            raise ValueError('A model metadata mismatch')
        self.model = models.ContextColorNet('A').eval()
        self.model.load_state_dict(ck['state_dict'], strict=True)
        self.last_probabilities = None
        self.last_patches = None
        self.info = dict(variant='A', checkpoint=str(path), sha256=digest,
                         classes=models.CLASSES, provider='torch_cpu',
                         global_context=False, preprocessing='delivered local_tensor')

    def predict(self, patches):
        x = np.ascontiguousarray(patches, dtype=np.float32)
        if x.ndim != 4 or x.shape[1:] != (4, 64, 64):
            raise ValueError('Expected local RGB+mask tensor N x 4 x 64 x 64')
        with torch.inference_mode():
            probabilities = self.model(torch.from_numpy(x)).softmax(1).numpy()
        if probabilities.shape != (len(x), 7) or not np.isfinite(probabilities).all():
            raise ValueError('Invalid A probabilities')
        self.last_patches = x.copy()
        self.last_probabilities = probabilities.copy()
        self._pending_observation = None
        return probabilities

def make_synthesizer(K, checkpoint=DEFAULT_CHECKPOINT, *, expected_sha256=EXPECTED_SHA256):
    return make_shared_synthesizer(K, predictor=LocalPredictor(checkpoint, expected_sha256=expected_sha256))
