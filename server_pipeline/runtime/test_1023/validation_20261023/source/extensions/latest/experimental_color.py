"""显式实验：颜色统计/蓝色保护及多方向观测，不改变默认生产入口。"""
import inspect
import pickle
import textwrap
from pathlib import Path
import cv2
import numpy as np
from core.module_d_state.cnn_synthesizer import CNNSynthesizer
from experiments.red_orange_ambiguity.run import orientations,mod,base
from experiments.color_recovery.search_cached import hsv_id
from core.temporal.beam_core.solver import scramble_to_s0

class StatisticalSynthesizer(CNNSynthesizer):
    def __init__(self,K,model_path,strategy):
        super().__init__(K,model_path)
        self.strategy=strategy
        self.model_info=dict(self.model_info,experimental_strategy=strategy)

# 与实际RGB裁剪完全相同，统计只读取有效贴片掩膜腐蚀后的像素。
_source=textwrap.dedent(inspect.getsource(CNNSynthesizer.process))
_source=_source.replace('indices, patches = [], []','indices, patches, color_stats = [], [], []')
_old='patches.append(prepare_patch(bgr, mask)); indices.append(i); valid[i] = True'
assert _source.count(_old)==1
_source=_source.replace(_old,_old+'''
        support = cv2.erode(mask, np.ones((3,3),np.uint8)) > 0
        if support.sum() < 5: support = mask > 0
        color_stats.append(np.median(cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)[support],axis=0))''')
_old='probabilities[indices] = self.predictor.predict(np.stack(patches))'
assert _source.count(_old)==1
_source=_source.replace(_old,_old+'''
        for i,(h,s,v) in zip(indices,color_stats):
            cid=hsv_id(h,s,v)
            if self.strategy == 'hsv-ro' or (cid == 3 and s >= 80):
                probabilities[i] = 0
                probabilities[i,cid if cid < 6 else 6] = 1''')
_namespace=dict(CNNSynthesizer.process.__globals__,hsv_id=hsv_id)
exec(compile(_source,__file__,'exec'),_namespace)
StatisticalSynthesizer.process=_namespace['process']

def install_quality():
    """保留原几何质量门控；未知/红橙中心保留合法方向，不要求唯一中心映射。"""
    from core.pipeline import preprocess
    source=textwrap.dedent(inspect.getsource(preprocess.finish_observation))
    old='if known_centers < 2:';assert source.count(old)==1
    source=source.replace(old,'if False:  # experimental: directions retained for ambiguous/missing centers')
    old='if find_correct_rotation_from_colors(obs.colors_array) is None:';assert source.count(old)==1
    source=source.replace(old,'if not orientations(obs.colors_array):')
    namespace=dict(preprocess.finish_observation.__globals__,orientations=orientations)
    exec(compile(source,__file__,'exec'),namespace)
    preprocess.finish_observation=namespace['finish_observation']

def run_ambiguous_search(directory,table_dir,scramble,s0_frame_id,frame_list,*,config,tables,progress_callback):
    targets={}
    for f in frame_list:
        path=Path(directory)/f'f{f}_data.pkl'
        with path.open('rb') as handle:d=pickle.load(handle)
        candidates=orientations(d['colors_array'])
        if not candidates:raise ValueError('Saved experimental frame has no compatible orientation')
        targets[f]=candidates
    mod.TARGETS=targets
    return mod.search_observations(scramble_to_s0(scramble),s0_frame_id,
        [base.Observation(f,t[0],str(Path(directory)/f'f{f}_data.pkl')) for f,t in targets.items()],
        tables=tables,config=config,progress_callback=progress_callback)
