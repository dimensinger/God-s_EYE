"""汇总完整留一视频实验，明确伪标签与全数据模型的评估边界。"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def summarize(a):
    data=json.loads((a.dataset/'verification.json').read_text())
    reports=[json.loads(p.read_text()) for p in sorted(a.runs.glob('holdout_*/report.json'))]
    final=json.loads((a.runs/'all_videos/report.json').read_text())
    pct=lambda value:f'{value*100:.2f}%'
    lines=['# Phase II 首轮训练与评估（2026-10-19）','',
        '已完成三个视频的教师数据构建、三折留一视频训练/评估及全数据重训。当前结果是可运行的研究基线，尚不能替代原管线。', '',
        '## 数据与教师','',
        '| 视频 | 抽样尝试 | 合格照片 | 可信格子 | 平均每张已知格 |','|---|---:|---:|---:|---:|']
    for name,v in data['videos'].items():lines.append(f"| {name} | {v['attempts']} | {v['accepted']} | {v['known_facelets']} | {v['mean_known']:.1f} |")
    lines += ['',f"合计 {data['samples']} 张，所有源视频与图片摘要核验通过，225张输入无重复。UNKNOWN=7，不补造背面标签。",
        '', '教师使用当前Top16检测/姿态、新版edition3分割及10月17日训练的颜色CNN；近距模板为独立进程中的显式实验扩展。相机均为估算值；单手视频14mm为未验证假设。保留原主管线和全部既有缓存。',
        '', '## 严格留一视频结果','',
        '**以下百分比是与管线伪标签的一致率，不是独立人工真值准确率。** 教师颜色训练已经见过这些视频，只有学生按视频隔离。每折epoch和弃权阈值仅由训练视频的时间尾段验证集选择；边界两侧各隔离1秒。', '',
        '| 留出视频 | 训练/验证/测试照片 | 已知格一致率 | 非中心一致率 | 位置先验非中心基线 | 接受格颜色一致率 | 已知格覆盖率 | 未知格误接受率 | 整张观测全对 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in reports:
        m=r['test_metrics'];b=r['position_prior_baseline']
        lines.append(f"| {r['heldout']} | {r['train']}/{r['validation']}/{r['test']} | {pct(m['color_agreement_on_teacher_known'])} | {pct(m['noncenter_color_agreement'])} | {pct(b['noncenter_color_agreement'])} | {pct(m['selective_color_agreement'])} | {pct(m['teacher_known_coverage'])} | {pct(m['unknown_false_acceptance'])} | {pct(m['whole_observed_net_correct'])} |")
    lines += ['', '中心身份较容易预测，因此非中心格是更重要的指标。颜色一致率以所有教师已知格为分母；选择性一致率只计算模型也接受的格子，必须配合覆盖率阅读。先验基线不读取照片，按训练集每位置最常见颜色作答。', '',
        '结果说明：当前少量同场景伪标签可以让网络拟合训练画面，但跨视频尚未形成可靠的空间/颜色对应能力。图像缩到192后魔方偏小、背景差异大，且三个视频样本数量不均衡；这是有待消融验证的可能原因，不能仅凭本轮实验确定各自贡献。', '',
        '## 交付模型与复现','',
        f"学生参数量 {reports[0]['parameters']:,}；整图RGB输入192×192，输出54×6颜色和54个教师接受度。推理不运行YOLO、PnP、分割或独立颜色模型。",
        f"三折各训练40轮。全数据模型用三次内部验证选定轮数的中位数训练 {final['epochs']} 轮，包含全部 {final['samples']} 张照片。它没有额外独立测试集，不能直接使用上表成绩作为该模型的测试成绩。", '',
        '- 训练和推理说明：[README](README.md)。',
        '- 实验目录：`output/phase2_runs_20261019/`，每折有`best.pt`、`report.json`、`history.json`、`split.json`、逐格概率和预测对照图。',
        '- 全数据检查点：`output/phase2_runs_20261019/all_videos/best.pt`。',
        '- 数据目录：`output/phase2_dataset_20261019/`，含manifest、全部拒绝记录、来源摘要和图片。',
        '- 4项契约测试覆盖24种标准旋转、D行方向、未知格损失梯度及时间/视频隔离；数据审计验证225张图片与三个视频来源摘要。', '',
        '## 后续实验优先级','',
        '先建立独立人工核验的完整可见展开图测试集，再增加不同相机、背景、持握方式和打乱状态的视频。将带辅助定位头的单网络、高分辨率输入、预训练编码器分别作消融；现阶段继续增加同一视频相邻帧或延长训练不能证明泛化提升。也应补做单手相机标定与近距教师几何真值核验。', '',
        '本轮不修改生产入口，不宣称恢复不可见背面、不宣称端到端成功替代原系统。']
    a.report.write_text('\n'.join(lines)+'\n')
    for report in reports:
        directory=a.runs/f"holdout_{report['heldout']}"
        picture=cv2.imread(str(directory/'predictions.jpg'))
        banner=np.full((40,picture.shape[1],3),240,np.uint8)
        for label,x in [('Input RGB',10),('Teacher pseudo-label',226),('Student prediction',514)]:
            cv2.putText(banner,label,(x,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
        cv2.imwrite(str(directory/'comparison.jpg'),np.vstack([banner,picture]))
    print(a.report)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['dataset','runs','report']:p.add_argument('--'+key,type=Path,required=True)
    summarize(p.parse_args())
