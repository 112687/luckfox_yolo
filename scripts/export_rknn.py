from pathlib import Path
from rknn.api import RKNN


ONNX_PATH = "models/yolov5_face.onnx"
RKNN_PATH = "models/yolov5_face_raw_reg_mmse.rknn"
DATASET_PATH = "datasets/face_dataset.txt"


def check_ret(ret, message):
    if ret != 0:
        raise RuntimeError(f"{message} failed: {ret}")


def main():
    rknn = RKNN(verbose=True)

    try:
        # 1. 量化配置
        ret = rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform="rv1106",
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="mmse",
        )
        check_ret(ret, "Config")

        # 2. 加载 ONNX 并裁剪计算图
        ret = rknn.load_onnx(
            model=ONNX_PATH,
            outputs=["/model.24/Split_output_0", "/model.24/Sigmoid_output_0"],
        )
        check_ret(ret, "Load ONNX")

        # 3. INT8 MMSE 量化
        ret = rknn.build(do_quantization=True, dataset=DATASET_PATH)
        check_ret(ret, "Build")

        # 4. 导出 RKNN 模型
        ret = rknn.export_rknn(RKNN_PATH)
        check_ret(ret, "Export RKNN")

        # 5. 查看模型大小
        model_size = Path(RKNN_PATH).stat().st_size

        print("\n========== 导出成功 ==========")
        print(f"模型路径: {RKNN_PATH}")
        print(f"模型大小: {model_size / 1024 / 1024:.2f} MB")

    finally:
        rknn.release()


if __name__ == "__main__":
    main()
