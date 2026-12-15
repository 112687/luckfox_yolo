import onnx
from onnx.utils import extract_model

input_path = "models/yolov5_face.onnx"
output_path = "models/yolov5_face_dfl.onnx"

model = onnx.load(input_path)

input_names = [tensor.name for tensor in model.graph.input]

output_names = [
    "/model.24/dfl/Reshape_1_output_0",
    "/model.24/Sigmoid_output_0",
]

extract_model(
    input_path=input_path,
    output_path=output_path,
    input_names=input_names,
    output_names=output_names,
)

# 检查新模型
new_model = onnx.load(output_path)
onnx.checker.check_model(new_model)

print("ONNX 模型提取成功")

for output in new_model.graph.output:
    shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]

    print(output.name, shape)
