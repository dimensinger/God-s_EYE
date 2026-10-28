import subprocess,sys
from pathlib import Path
import openvino as ov
from openvino.passes import Manager,ConstantFolding
from deployment import ROOT,load_config
cfg=load_config()
BATCH=int(sys.argv[1])
DEST=Path(__file__).parent/'batch_models'/str(BATCH);DEST.mkdir(parents=True,exist_ok=True)
for path in [Path(cfg['locator']),Path(cfg['keypoints']),ROOT/'test_1023/detector.xml']:
 model=ov.Core().read_model(str(path))
 side=192 if path.name=='locator_fp32.xml' else 320
 model.reshape({model.input(0):[BATCH,3,side,side]})
 manager=Manager();manager.register_pass(ConstantFolding());manager.run_passes(model)
 import numpy as np
 for node in model.get_ordered_ops():
  if node.get_type_name()=='VariadicSplit':
   axis=int(node.input_value(1).get_node().get_data().item());lengths=node.input_value(2).get_node().get_data().astype(np.int64)
   if np.any(lengths==-1):
    lengths[lengths==-1]=node.input_value(0).get_shape()[axis]-int(lengths[lengths!=-1].sum())
    node.input(2).replace_source_output(ov.opset13.constant(lengths).output(0))
 source=DEST/(path.stem+'_static.xml');target=DEST/(path.stem+'.onnx');ov.serialize(model,str(source))
 subprocess.run([str(Path(sys.executable).parent/'openvino2onnx'),str(source),str(target),'-n'],check=True)
 import onnx
 exported=onnx.load(str(target))
 outputs={v.name:v for v in exported.graph.output};ordered=[]
 for output in ov.Core().read_model(str(path)).outputs:
  aliases=output.get_names()|{output.get_node().get_friendly_name()}
  matches=[value for name,value in outputs.items() if name.removesuffix('/sink_port_0') in aliases]
  if not matches:raise ValueError(('Output name mismatch',output.get_names(),list(outputs)))
  ordered.append(matches[0])
 del exported.graph.output[:];exported.graph.output.extend(ordered)
 onnx.checker.check_model(exported);onnx.save(exported,str(target))
