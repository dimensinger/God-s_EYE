"""Run the original matched-35k A checkpoint on one RGB crop and its binary mask."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
import torch
from context_models import ContextColorNet, CLASSES
from inference_preprocess import local_tensor
EXPECTED_SHA256 = '07066ba9670060aa7cd9df54150fff88ab92e617bc176ef9c2662a05be13cb49'
def load_model(checkpoint=None):
    path = Path(checkpoint) if checkpoint else Path(__file__).with_name('color_A_seed42_best.pt')
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Checkpoint hash differs from the delivered matched-35k A seed42')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['variant'] != 'A' or ck['seed'] != 42:
        raise ValueError('Wrong architecture or seed')
    model = ContextColorNet('A').eval()
    model.load_state_dict(ck['state_dict'], strict=True)
    return model

def predict(model, rgb, mask):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('RGB must be HxWx3 uint8, not BGR')
    if mask.dtype != np.uint8 or mask.shape != rgb.shape[:2] or not np.isin(mask, [0,255]).all():
        raise ValueError('mask must be HxW uint8 with binary values 0 or 255, matching RGB dimensions')
    if not mask.any():
        raise ValueError('Empty mask is not a valid color sample')
    x = torch.from_numpy(local_tensor(rgb, mask)[None])
    with torch.inference_mode():
        logits = model(x)
        probabilities = logits.softmax(dim=1)[0].numpy()
    index = int(probabilities.argmax())
    return {'class_index':index, 'color':CLASSES[index], 'probabilities':dict(zip(CLASSES,map(float,probabilities)))}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rgb',required=True,help='RGB image file for one facelet crop; OpenCV BGR decode is converted to RGB')
    parser.add_argument('--mask',required=True,help='matching grayscale binary mask, 0 background / 255 valid facelet')
    parser.add_argument('--checkpoint',default=None)
    args = parser.parse_args()
    torch.set_num_threads(2)
    bgr = cv2.imread(args.rgb,cv2.IMREAD_COLOR)
    mask = cv2.imread(args.mask,cv2.IMREAD_GRAYSCALE)
    if bgr is None or mask is None:
        parser.error('Could not decode the RGB crop or mask')
    print(json.dumps(predict(load_model(args.checkpoint),cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),mask),ensure_ascii=False,indent=2))
