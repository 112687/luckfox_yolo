import re
from rknn.api import RKNN

rknn = RKNN(
    verbose=True,
    verbose_file="rknn_accuracy.log"
)

try:
    # 配置量化参数，与之前量化时保持一致
    ret = rknn.config(
        target_platform="rv1106",
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="normal"
    )
    assert ret == 0, "配置失败"

    # 加载原始FP32 ONNX模型
    ret = rknn.load_onnx(
        model="models/yolov5_face.onnx",
        outputs=[
            "/model.24/Mul_2_output_0",
        "/model.24/Sigmoid_output_0"
        ]
    )
    assert ret == 0, "模型加载失败"

    # 重新构建INT8量化模型
    ret = rknn.build(
        do_quantization=True,
        dataset="datasets/face_dataset.txt"
    )
    assert ret == 0, "模型构建失败"

    # 逐层量化误差分析
    ret = rknn.accuracy_analysis(
        inputs=["datasets/face_calibration/face_0000.jpg"],
        output_dir="accuracy_analysis/face_splite",
        target=None
    )
    assert ret == 0, "量化误差分析失败"

    print("量化误差分析完成！")

finally:
    # 释放RKNN资源
    rknn.release()

    # 清除日志中的ESC控制字符
    with open("rknn_accuracy.log", "r", encoding="utf-8") as f:
        content = f.read()

    content = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", content)

    with open("rknn_accuracy.log", "w", encoding="utf-8") as f:
        f.write(content)