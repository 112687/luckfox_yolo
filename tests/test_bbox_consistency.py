import onnx
import onnxruntime as ort
import numpy as np
import cv2

from pathlib import Path
from onnx import numpy_helper
from scripts.postprocess import (
    dfl_decode,
    make_anchors,
    bbox_decode,
    letterbox,
)


def test_bbox_consistency():

    # 1. 加载原始模型
    model = onnx.load("models/yolov5_face.onnx")
    model = onnx.shape_inference.infer_shapes(model)

    # 2. 获取模型常量
    constants = {
        item.name: numpy_helper.to_array(item) for item in model.graph.initializer
    }

    for node in model.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attr.t)

    # 3. 验证 Anchor 和 Stride
    anchors, strides = make_anchors()

    np.testing.assert_array_equal(anchors, constants["/model.24/Constant_9_output_0"])

    np.testing.assert_array_equal(anchors, constants["/model.24/Constant_10_output_0"])

    print("Anchor 一致性测试通过")

    np.testing.assert_array_equal(strides, constants["/model.24/Constant_12_output_0"])

    print("Stride 一致性测试通过")

    # 4. 指定需要获取的中间张量
    reg_name = "/model.24/Split_output_0"
    bbox_name = "/model.24/Mul_2_output_0"

    tensor_info = {v.name: v for v in model.graph.value_info}

    for name in [reg_name, bbox_name]:
        model.graph.output.append(tensor_info[name])

    # 5. 创建推理会话
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )

    # 6. 读取并预处理图像
    image_dir = Path("/mnt/d/WFH/datasets/WIDER_YOLO/images/val")

    image_path = next(image_dir.rglob("*.jpg"))
    image = cv2.imread(str(image_path))

    image, _, _ = letterbox(image, size=320)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    image = image.transpose(2, 0, 1)[None, ...]

    # 7. 获取原始回归输出和最终坐标
    reg_output, onnx_boxes = session.run(
        [reg_name, bbox_name], {session.get_inputs()[0].name: image}
    )

    # 8. CPU 完整解码
    distances = dfl_decode(reg_output)

    cpu_boxes = bbox_decode(distances, anchors, strides)

    # 9. 计算误差
    diff = cpu_boxes - onnx_boxes

    print("测试图像:", image_path.name)
    print("ONNX Boxes:", onnx_boxes.shape)
    print("CPU Boxes:", cpu_boxes.shape)

    print("Max Error:", np.max(np.abs(diff)))
    print("MAE:", np.mean(np.abs(diff)))
    print("RMSE:", np.sqrt(np.mean(diff**2)))

    # 10. 验证一致性
    np.testing.assert_allclose(cpu_boxes, onnx_boxes, rtol=1e-5, atol=1e-4)

    print("BBox 一致性测试通过")


if __name__ == "__main__":
    test_bbox_consistency()
