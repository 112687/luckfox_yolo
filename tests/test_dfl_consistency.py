import onnx
import onnxruntime as ort
import numpy as np
import cv2

from pathlib import Path
from scripts.postprocess import dfl_decode, letterbox


def test_dfl_consistency():

    # 1. 加载原始 ONNX 模型
    model = onnx.load("models/yolov5_face.onnx")
    model = onnx.shape_inference.infer_shapes(model)

    # 2. 指定需要获取的中间张量
    reg_name = "/model.24/Split_output_0"
    dfl_name = "/model.24/dfl/Reshape_1_output_0"

    tensor_info = {v.name: v for v in model.graph.value_info}

    # 3. 将中间张量添加为模型输出
    for name in [reg_name, dfl_name]:
        model.graph.output.append(tensor_info[name])

    # 4. 创建 ONNX Runtime 推理会话
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )

    # 5. 读取一张真实验证集图像
    image_dir = Path("/mnt/d/WFH/datasets/WIDER_YOLO/images/val")

    image_path = next(image_dir.rglob("*.jpg"))
    image = cv2.imread(str(image_path))

    # 6. 图像预处理
    image, _, _ = letterbox(image, size=320)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = image.astype(np.float32) / 255.0
    image = image.transpose(2, 0, 1)[None, ...]

    # 7. 获取原始回归输出和 DFL 输出
    reg_output, onnx_dfl = session.run(
        [reg_name, dfl_name], {session.get_inputs()[0].name: image}
    )

    # 8. CPU DFL 解码
    cpu_dfl = dfl_decode(reg_output)

    # 9. 计算误差
    diff = cpu_dfl - onnx_dfl

    print("测试图像:", image_path.name)
    print("回归输出形状:", reg_output.shape)
    print("ONNX DFL 形状:", onnx_dfl.shape)
    print("CPU DFL 形状:", cpu_dfl.shape)

    print("Max Error:", np.max(np.abs(diff)))
    print("MAE:", np.mean(np.abs(diff)))
    print("RMSE:", np.sqrt(np.mean(diff**2)))

    # 10. 验证数值一致性
    np.testing.assert_allclose(cpu_dfl, onnx_dfl, rtol=1e-5, atol=1e-5)

    print("DFL 一致性测试通过")


if __name__ == "__main__":
    test_dfl_consistency()
