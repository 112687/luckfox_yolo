import onnx
from collections import Counter

model = onnx.load("models/resnet18.onnx")

operators = Counter(node.op_type for node in model.graph.node)

print("ONNX Opset:", model.opset_import[0].version)
print("算子种类:", len(operators))
print("算子总数:", sum(operators.values()))

print("\n算子统计：")

for op, count in sorted(operators.items()):
    print(f"{op:<25} {count}")