"""Four fixed-candidate diagnostics in the [55%,60%) minimum GT coverage bin."""
import csv
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from tools.pose_joint_error.plot_all_continuous_failures import RUN, JUDGE, read_jsonl, make_figure

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--lower',type=float,default=55)
    parser.add_argument('--upper',type=float,default=60)
    args=parser.parse_args()
    if not 0<=args.lower<args.upper<=100: parser.error('Require 0 <= lower < upper <= 100')
    source=RUN/'figures/failure_coverage_histogram'
    with (source/'per_frame.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['minimum_gt_coverage'] and args.lower/100<=float(r['minimum_gt_coverage'])<args.upper/100]
    assert rows
    def indexed(path):return {r['frame_key']:r for r in read_jsonl(path)}
    judges=indexed(JUDGE/'rows.jsonl')
    gt=indexed(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')
    observations=indexed(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')
    predictions=indexed(RUN/'p6/solve_B0/predictions.jsonl')
    detail={r['frame_key']:r for r in json.loads((source/'per_facelet.json').read_text())}
    out=RUN/f'figures/coverage_{args.lower:g}_{args.upper:g}_diagnostics';out.mkdir(exist_ok=True)
    plt.rcParams.update({'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
    with PdfPages(out/('four_frames.pdf' if len(rows)==4 else f'all_{len(rows)}_frames.pdf')) as pdf:
        for row in rows:
            key=row['frame_key'];num=key.split(':')[1]
            worst=min(detail[key]['pairs'],key=lambda p:p['gt_coverage'])
            fig,record=make_figure(judges[key],gt[key],observations[key],predictions[key],highlight_pair=worst)
            assert record['best_candidate_id']==row['candidate_id']
            assert worst['gt_id']==record['worst_gt_facelet']
            fig.suptitle(f"Frame {num} | candidate rank {row['rank']}\nMinimum GT coverage = {100*float(row['minimum_gt_coverage']):.2f}% | minimum IoU = {float(row['minimum_iou']):.4f}",fontsize=15,fontweight='bold')
            fig.axes[3].set_title(f"Worst-covered facelet pair enlarged\nGT coverage {worst['gt_coverage']*100:.2f}% | IoU {worst['iou']:.4f}",fontsize=11)
            fig.axes[0].set_title(f"GT only\nlowest-coverage GT facelet {worst['gt_id']}",fontsize=11)
            fig.axes[1].set_title(f"Prediction only (rank {row['rank']})\nmatched predicted facelet {worst['pred_id']}",fontsize=11)
            fig.axes[3].set_xlabel(f"GT area {worst['gt_area']:.3f}; intersection {worst['intersection']:.3f}\nGT view angle {worst['gt_angle']:.2f} degrees",fontsize=9)
            fig.savefig(out/f'frame_{num}.png',dpi=180)
            pdf.savefig(fig);plt.close(fig)
            row.update(worst_pair=worst)
            print(num,flush=True)
    (out/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

if __name__=='__main__':main()
