import json
import numpy as np
import torch
from tools.pose_speedup_v031.phase04_data import sources
from tools.pose_speedup_v032.observation_constraints import inspect_observation_constraints
from .common import OLD,RUN,read,write

def main():
    indices=read(RUN/'B0/tiny_selection.json')['indices'];wanted=set(indices);truth={};offset=0
    for root in sources():
        with (root/'hidden_gt.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                if offset in wanted:truth[offset]=json.loads(line)
                offset+=1
    data=np.load(OLD/'phase04/C0/train.npz');details=[]
    for i in indices:details.append(inspect_observation_constraints(i,truth[i],data['Y'][i],data['mask'][i],False))
    write(RUN/'B0/tiny_observation_constraints.json',dict(frames=details,scope='64 selected training geometries only',
         rank_counts={str(rank):sum(x['independent_angle_rank']==rank for x in details) for rank in range(3)}))
    # Test the smooth periodic-vector loss across wrap boundaries with a fixed label.
    checks=[]
    for degrees in (-45.0001,-45.,-44.9999,0.,44.9999,45.,45.0001):
        angle=torch.tensor(np.radians(degrees),dtype=torch.float64,requires_grad=True)
        target=torch.tensor(np.radians(41.),dtype=torch.float64)
        def loss(a):return ((torch.stack((torch.sin(4*a),torch.cos(4*a)))-torch.stack((torch.sin(4*target),torch.cos(4*target))))**2).mean()
        value=loss(angle);gradient=torch.autograd.grad(value,angle)[0]
        eps=1e-6;numeric=(loss(angle.detach()+eps)-loss(angle.detach()-eps))/(2*eps)
        checks.append(dict(degrees=degrees,analytic=float(gradient),numeric=float(numeric),error=float(abs(gradient-numeric))))
    assert max(c['error'] for c in checks)<1e-7
    write(RUN/'B0/periodic_gradient_checks.json',dict(checks=checks,slot_boundary_scope='smooth periodic-vector loss only; geometric slot transitions require separate checks'))
    fit=read(RUN/'B0/tiny_fit_summary.json');matrix=read(RUN/'B0/offline_oracle/oracle_matrix.json')
    lines=['# B0 小批学习结果','','仅使用预先固定的64个训练几何，每臂2000次更新；权重只供诊断。']
    for name,result in fit.items():
        a,b=result['initial'],result['final']
        lines.append(f"\n{name}：损失 {a['loss']:.6f} → {b['loss']:.6f}；按原类别限制的对应准确率 {a['point_accuracy']:.2%} → {b['point_accuracy']:.2%}；非零层角的两角最大误差中位数 {a['nonzero_joint_median_deg']:.3f}° → {b['nonzero_joint_median_deg']:.3f}°，两角同时不超过5°比例 {b['nonzero_joint_le5']:.2%}。")
    weak=sum(x['independent_angle_rank']<2 for x in details)
    lines.extend([f'\n64个固定训练几何中，有{weak}个局部无法独立约束两角的样本。具体奇异值与补偿投影记录见 tiny_observation_constraints.json。',
                  '\n这些结果使用训练损失选择整组解释，只证明这批样本能被学好，不能作为自然数据准确率。原曲线中的对应准确率未套用类别限制，已单独保留；最终端点已按原规则重新计算，无重复训练。'])
    (RUN/'B0/tiny_fit_report.md').write_text('\n'.join(lines),encoding='utf-8')
    numbers={k:v['top16'] for k,v in matrix['results'].items()}
    decision=f'''# B0 下一分支决定

正式固定64帧对照：{numbers}。PT仅替换角度，TP替换对应及其提案权重，TT共同替换；均属于离线有利诊断。PP完整输出与旧版一致。成对新增/丢失见 offline_oracle/oracle_matrix.json，不将增益相加归因。

旧projection对角度头的直接梯度为0，角度原损失梯度有效；小批带噪声和去噪输入均明显拟合改善。角度替换增益支持首选 LA_GEO 与相同冻结日程的 LA_CTRL_ANGLE；它们仍须通过新几何损失导数、等价坐标解释和深度检查后才能训练。

TT仍有11个失败，其中7个在仅修正已有可信点位置后恢复；这是失败子集检查，不能拼成全64帧无噪声成绩。继续单独验证三点选择，保留后续有限几何修正的条件性入口。缺tune同输入R_work，累计覆盖仍标未比较。

B0待Astra完整复核，复核前不启动正式训练。封存192帧未访问，母计划旧状态没有被覆盖。
'''
    (RUN/'B0/branch_decision.md').write_text(decision,encoding='utf-8')
    print(numbers,'weak tiny frames',weak,flush=True)

if __name__=='__main__':main()
