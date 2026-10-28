"""Batch API with independent single-frame graph branches for exact FP32 results."""
import copy,sys
from pathlib import Path
import onnx
from onnx import helper,numpy_helper
import numpy as np
from deployment import ROOT
p=Path(__file__).parent;size=int(sys.argv[1]);original=onnx.load(str(ROOT/'test_1023/detector.onnx'))
model=copy.deepcopy(original);nodes=[];input_name=model.graph.input[0].name
initializers={v.name for v in model.graph.initializer};split_name='strict_batch_split_sizes'
model.graph.initializer.append(numpy_helper.from_array(np.ones(size,dtype=np.int64),split_name))
nodes.append(helper.make_node('Split',[input_name,split_name],[f'strict_input_{i}' for i in range(size)],axis=0))
for i in range(size):
    def rename(s):return s if not s or s in initializers else f'strict_input_{i}' if s==input_name else f'frame_{i}/{s}'
    for source in original.graph.node:
        node=copy.deepcopy(source);node.name=f'frame_{i}/{node.name}'
        values=[rename(s) for s in node.input];del node.input[:];node.input.extend(values)
        values=[rename(s) for s in node.output];del node.output[:];node.output.extend(values);nodes.append(node)
for output in model.graph.output:
    nodes.append(helper.make_node('Concat',[f'frame_{i}/{output.name}' for i in range(size)],[output.name],axis=0))
    output.type.tensor_type.shape.dim[0].dim_value=size
model.graph.input[0].type.tensor_type.shape.dim[0].dim_value=size
del model.graph.node[:];model.graph.node.extend(nodes);del model.graph.value_info[:]
onnx.checker.check_model(model);destination=p/'batch_models'/str(size)/'detector_strict.onnx';destination.parent.mkdir(parents=True,exist_ok=True);onnx.save(model,str(destination));print(destination)
