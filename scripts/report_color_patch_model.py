"""核对跨视频测试结果，生成可回看错误样本的实验报告。"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from train_color_patch_model import NAMES


def report(dataset, output):
    manifest = json.loads((dataset / 'dataset.json').read_text())
    rows = {r['id']: r for r in manifest['samples']}
    assert len(rows) == 3500
    assert Counter(r['label'] for r in rows.values()) == Counter({n: 500 for n in NAMES})
    fingerprints = set()
    for r in rows.values():
        image = dataset / r['image']
        fingerprint = hashlib.sha256(image.read_bytes()).hexdigest()
        assert fingerprint == r['sha256'] and fingerprint not in fingerprints
        fingerprints.add(fingerprint)
        rgb = cv2.imread(str(image))
        mask = cv2.imread(str(dataset / r['mask']), 0)
        assert rgb is not None and mask is not None and rgb.shape[:2] == mask.shape
        assert np.count_nonzero(mask) > 0
        assert r['annotation_source'] == 'assistant_multimodal_visual_review'
    reports = json.loads((output / 'summary.json').read_text())
    details = []
    text = ['# 两视频贴纸颜色模型实验', '',
            '数据集：七类各500张，共3500张；标签来自助手逐图多模态检查，并非人工金标准。',
            '输入：保持比例的64×64 RGB及facelet∩segmentation掩码；模型7527个参数。',
            '两次实验分别留出整个另一视频测试；checkpoint仅由来源视频验证集选择。', '',
            '|训练视频 → 测试视频|测试数|七类准确率|宏平均召回率|六色预测覆盖率|已输出六色准确率|不确定召回率|红→橙 / 橙→红|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for fold in reports:
        directory = output / f"{fold['source_video']}_to_{fold['target_video']}"
        split = json.loads((directory / 'split.json').read_text())
        for name, video in [('train', fold['source_video']), ('validation', fold['source_video']), ('test', fold['target_video'])]:
            assert all(rows[k]['video'] == video for k in split[name])
        assert not (set(split['train']) & set(split['validation']))
        assert not (set(split['train'] + split['validation']) & set(split['test']))
        predictions = json.loads((directory / 'test_predictions.json').read_text())
        assert [p['id'] for p in predictions] == split['test']
        matrix = np.zeros((7, 7), int)
        for p in predictions:
            assert p['truth'] == NAMES.index(rows[p['id']]['label'])
            matrix[p['truth'], p['prediction']] += 1
        m = fold['metrics']
        assert matrix.tolist() == m['confusion']
        assert abs(matrix.trace() / matrix.sum() - m['accuracy']) < 1e-12
        history = json.loads((directory / 'history.json').read_text())
        assert history[fold['selected_epoch']-1]['validation_macro_recall'] == max(h['validation_macro_recall'] for h in history)
        text.append(f"|{fold['source_video']} → {fold['target_video']}|{m['total']}|{m['accuracy']:.1%}|{m['macro_recall']:.1%}|{m['known_color_coverage']:.1%}|{m['known_color_accuracy']:.1%}|{m['per_class_recall'][6]:.1%}|{m['red_as_orange']} / {m['orange_as_red']}|")
        details += ['', f"## {fold['source_video']} → {fold['target_video']}", '',
                    f"训练{fold['train_count']}张、来源视频验证{fold['validation_count']}张；选择第{fold['selected_epoch']}轮，训练耗时{fold['training_seconds']:.1f}秒。",
                    f"正确六色占全部真实六色：{np.trace(matrix[:6,:6])/matrix[:6].sum():.1%}。", '',
                    '|类别|测试数|召回率|', '|---|---:|---:|']
        for i, name in enumerate(NAMES):
            details.append(f"|{name}|{matrix[i].sum()}|{m['per_class_recall'][i]:.1%}|")
        details += ['', f"![混淆矩阵]({directory.name}/confusion.jpg)",
                    f"![高置信度错误样本]({directory.name}/errors.jpg)"]
        errors = sorted([p for p in predictions if p['truth'] != p['prediction']], key=lambda p: max(p['probabilities']), reverse=True)
        sheet = np.full((10*128, 10*128, 3), 35, np.uint8)
        for i, p in enumerate(errors[:100]):
            im = cv2.imread(str(dataset / p['image']))
            scale = min(118/im.shape[1], 90/im.shape[0])
            im = cv2.resize(im, (max(1, int(im.shape[1]*scale)), max(1, int(im.shape[0]*scale))))
            x, y = i%10*128+3, i//10*128+3
            sheet[y:y+im.shape[0], x:x+im.shape[1]] = im
            caption = f"{i}: {NAMES[p['truth']]}>{NAMES[p['prediction']]}"
            cv2.putText(sheet, caption, (x,y+108), cv2.FONT_HERSHEY_SIMPLEX, .29, (255,255,255), 1)
        cv2.imwrite(str(directory / 'errors.jpg'), sheet)
        (directory / 'errors.json').write_text(json.dumps(errors, indent=2))
        # 数字混淆矩阵，行是真实标签，列是模型预测；无需绘图库依赖。
        canvas = np.full((480,650,3), 255, np.uint8)
        for i, name in enumerate(NAMES):
            cv2.putText(canvas,name,(5,80+i*50),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
            cv2.putText(canvas,name,(105+i*75,25),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),1)
            for j in range(7):
                v=int(matrix[i,j]); shade=int(245-170*v/max(1,matrix[i].sum()))
                cv2.rectangle(canvas,(100+j*75,45+i*50),(174+j*75,94+i*50),(255,shade,shade),-1)
                cv2.putText(canvas,str(v),(110+j*75,80+i*50),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        cv2.imwrite(str(directory/'confusion.jpg'),canvas)
        curve=np.full((380,650,3),255,np.uint8)
        for accuracy, color, caption in [('validation_accuracy',(180,90,20),'validation accuracy'),('validation_macro_recall',(30,160,20),'validation macro recall')]:
            points=np.array([(50+int(550*i/max(1,len(history)-1)),330-int(280*h[accuracy])) for i,h in enumerate(history)],np.int32)
            cv2.polylines(curve,[points],False,color,2)
            cv2.putText(curve,caption,(60,25 if accuracy=='validation_accuracy' else 45),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
        cv2.line(curve,(50,50),(50,330),(0,0,0),1);cv2.line(curve,(50,330),(600,330),(0,0,0),1)
        cv2.putText(curve,'epoch',(530,365),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        cv2.imwrite(str(directory/'training_curve.jpg'),curve)
    text += ['', '六色覆盖率：真实为六色的样本中，预测为六色的比例；已输出六色准确率以该子集为分母。',
             'uncertain作为独立第七类，纳入总体准确率和宏平均召回率。UNKNOWN在主管线的编码仍为7。',
             *details,
             '', '## 解释范围', '',
             '测试仅反映这两个视频及当前助手标签。邻近帧可能高度相似，不能视为3500个独立场景；按整视频留出避免直接混帧。',
             '不确定类含遮挡、混色、模糊和投影错误，判定存在主观边界。需要用户检查标签，并新增相机、魔方和光照素材验证泛化。',
             'finaltest采用数据集专用近距姿态库，内参仍为估计。当前实验未接入生产Module D，也未切换默认模式。',
             '', '每个方向目录含best.pt、report.json、split.json、history.json、test_predictions.json、confusion.jpg及errors.jpg/errors.json。']
    (output/'report.md').write_text('\n'.join(text)+'\n')
    (output/'verification.json').write_text(json.dumps(dict(dataset_count=len(rows),unique_sha256=len(fingerprints),class_count=500,mask_shapes_match=True,predictions_recomputed=True,source_video_split_verified=True,validation_checkpoint_verified=True),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.dataset, args.output)
