"""将已验证的小型CNN导出为D可直接读取的ONNX，写入类别和预处理契约。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def export(checkpoint, output):
    import torch
    import onnx
    from train_color_model_comparison import MODELS
    from core.module_d_state.cnn_runtime import CLASSES, PREPROCESS_VERSION
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck['model_name'] != 'baseline' or ck['classes'] != CLASSES:
        raise ValueError('需要已验证的baseline RGB+mask七类CNN检查点')
    model = MODELS['baseline'](ck['feature_count'])
    model.load_state_dict(ck['state_dict']); model.eval()
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model.net, torch.zeros(2, 4, 64, 64), str(output),
                      input_names=['patches'], output_names=['logits'],
                      dynamic_axes={'patches': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, dynamo=False)
    graph = onnx.load(str(output))
    onnx.helper.set_model_props(graph, dict(classes=json.dumps(CLASSES), preprocess=PREPROCESS_VERSION,
                               checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()))
    onnx.checker.check_model(graph)
    onnx.save(graph, str(output))
    return model


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); export(a.checkpoint, a.output)
