import re
from pathlib import Path
from rknn.api import RKNN

rknn = RKNN(verbose=True, verbose_file="rknn_face_raw_reg_build.log")


def check_ret(ret, stage):
    if ret != 0:
        raise RuntimeError(f"{stage}失败，错误码: {ret}")


try:
    # 1. 配置量化参数
    ret = rknn.config(
        target_platform="rv1106",
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="normal",
    )
    check_ret(ret, "模型配置")

    # 2. 加载 ONNX 并指定输出节点
    ret = rknn.load_onnx(
        model="models/yolov5_face.onnx",
        outputs=[
            "/model.24/Split_output_0",
            "/model.24/Sigmoid_output_0",
        ],
    )
    check_ret(ret, "ONNX 加载")

    # 3. INT8 量化
    ret = rknn.build(
        do_quantization=True,
        dataset="datasets/face_dataset.txt",
    )
    check_ret(ret, "INT8 量化")

    # 4. 导出 RKNN 模型
    ret = rknn.export_rknn("models/yolov5_face_raw_reg.rknn")
    check_ret(ret, "RKNN 导出")

    print("量化成功!")

finally:
    rknn.release()

    # 清理日志中的 ANSI 颜色控制字符
    log_path = Path("rknn_face_raw_reg_build.log")

    if log_path.exists():
        content = log_path.read_text(encoding="utf-8")

        content = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", content)

        log_path.write_text(content, encoding="utf-8")
