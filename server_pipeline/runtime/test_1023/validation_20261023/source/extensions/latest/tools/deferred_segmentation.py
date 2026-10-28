"""Return an isolated C→B→D callable; original C/D algorithms are unchanged."""
import ast,copy,inspect,textwrap,time
import numpy as np

def install_deferred(segmenter):
    from core.pipeline import preprocess
    original=preprocess.process_observation
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn=tree.body[0]
    assert isinstance(fn.body[-1],ast.Return) and isinstance(fn.body[-1].value,ast.Call)
    assert isinstance(fn.body[-1].value.func,ast.Name) and fn.body[-1].value.func.id=='finish_observation'
    modified=copy.deepcopy(tree)
    modified.body[0].body.insert(-1,ast.parse('_run_deferred_segmentation(context)').body[0])
    restored=copy.deepcopy(modified);del restored.body[0].body[-2]
    assert ast.dump(restored,include_attributes=False)==ast.dump(tree,include_attributes=False)
    def run_segmentation(context):
        obs=context.obs
        context.enter('B',None)
        tick=time.perf_counter()
        segmenter.process(obs)
        context.timings['segmenter']=time.perf_counter()-tick
        if obs.cube_mask is None:
            x,y,w,h=obs.cube_bbox
            image=obs.image_bgr
            obs.cube_mask=np.zeros(image.shape[:2],np.uint8)
            obs.cube_mask[max(0,y):max(0,y+h),max(0,x):max(0,x+w)]=255
            context.record('B','fallback','segmentation_missing; using bbox mask')
    namespace=dict(original.__globals__)
    namespace['_run_deferred_segmentation']=run_segmentation
    ast.fix_missing_locations(modified)
    exec(compile(modified,__file__,'exec'),namespace)
    return namespace['process_observation']
