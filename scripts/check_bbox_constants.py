import onnx
import numpy as np
from onnx import numpy_helper

model = onnx.load("models/yolov5_face.onnx")

# 1. 获取 initializer 中的常量
constants = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}

# 2. 获取 Constant 算子中的常量
for node in model.graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                constants[node.output[0]] = numpy_helper.to_array(attr.t)

# 3. 指定需要查看的常量
names = [
    "/model.24/Constant_9_output_0",
    "/model.24/Constant_10_output_0",
    "/model.24/Constant_11_output_0",
    "/model.24/Constant_12_output_0",
]

# 4. 打印常量信息
print("常量总数:", len(constants))

for name in names:
    print("名称:", name)

    if name not in constants:
        print("未找到该常量")
        continue

    data = constants[name]

    print("形状:", data.shape)
    print("类型:", data.dtype)
    print("前10个值:", data[..., :10] if data.ndim else data)

    if name == names[-1]:
        values, counts = np.unique(data, return_counts=True)
        print("Stride:", values)
        print("数量:", counts)

    print("-" * 60)
