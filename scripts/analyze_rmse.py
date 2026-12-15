import onnx
import math
from onnx import shape_inference

# 加载 ONNX 模型
model = onnx.load("models/yolov5_face.onnx")

# 推断中间节点的张量形状
model = shape_inference.infer_shapes(model)

# 保存张量名称与形状的对应关系
tensor_shapes = {}

for tensor in model.graph.value_info:
    dims = tensor.type.tensor_type.shape.dim
    shape = [dim.dim_value for dim in dims]
    tensor_shapes[tensor.name] = shape

# 需要重点分析的节点
targets = [
    "/model.1/conv/Conv_output_0",
    "/model.1/act/Mul_output_0",
    "/model.24/Concat_3_output_0",
    "/model.24/Split_output_0",
    "/model.24/dfl/Transpose_1_output_0",
    "/model.24/Mul_2_output_0",
]

# 读取误差分析报告
report = "accuracy_analysis/face/error_analysis.txt"

with open(report, "r") as f:
    for line in f:
        fields = line.split()

        if not line.startswith("[") or len(fields) != 8:
            continue

        name = fields[1].removesuffix("-rs")

        if name not in targets:
            continue

        shape = tensor_shapes.get(name)

        if not shape or any(d <= 0 for d in shape):
            print(f"{name}: 无法获取完整形状")
            continue

        n = math.prod(shape)

        entire_euc = float(fields[4])
        single_euc = float(fields[7])

        entire_rmse = entire_euc / math.sqrt(n)
        single_rmse = single_euc / math.sqrt(n)

        print(f"节点: {name}")
        print(f"Shape: {shape}")
        print(f"元素数量: {n}")
        print(f"Entire RMSE: {entire_rmse:.6f}")
        print(f"Single RMSE: {single_rmse:.6f}")
        print("-" * 60)
