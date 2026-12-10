from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from postprocess import draw_detections, letterbox, postprocess
from rknn.api import RKNN

IMAGE_PATH = "datasets/test/face.jpg"
ONNX_PATH = "models/yolov5_face.onnx"
DATASET_PATH = "datasets/face_dataset.txt"

IMG_SIZE = 320
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

OUTPUT_DIR = Path("results/detection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def inference_onnx(image):
    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

    # HWC -> NCHW
    input_data = image.astype(np.float32) / 255.0
    input_data = input_data.transpose(2, 0, 1)
    input_data = np.expand_dims(input_data, axis=0)

    input_name = session.get_inputs()[0].name

    output = session.run(None, {input_name: input_data})[0]

    # 分离坐标和置信度
    boxes = output[0, :4, :]
    scores = output[0, 4, :]

    return boxes, scores


def inference_rknn(image, split=False):
    rknn = RKNN(verbose=False)

    try:
        rknn.config(
            target_platform="rv1106",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="normal",
        )

        # 是否分离模型输出
        if split:
            ret = rknn.load_onnx(
                model=ONNX_PATH,
                outputs=["/model.24/Mul_2_output_0", "/model.24/Sigmoid_output_0"],
            )
        else:
            ret = rknn.load_onnx(model=ONNX_PATH)

        if ret != 0:
            raise RuntimeError("ONNX加载失败")

        # INT8量化
        ret = rknn.build(do_quantization=True, dataset=DATASET_PATH)

        if ret != 0:
            raise RuntimeError("RKNN构建失败")

        # 初始化模拟器
        ret = rknn.init_runtime()

        if ret != 0:
            raise RuntimeError("RKNN初始化失败")

        # NHWC
        input_data = np.expand_dims(image, axis=0)

        outputs = rknn.inference(inputs=[input_data], data_format=["nhwc"])

        if split:
            boxes = outputs[0][0, :, :]
            scores = outputs[1][0, 0, :]
        else:
            boxes = outputs[0][0, :4, :]
            scores = outputs[0][0, 4, :]

        return boxes, scores

    finally:
        rknn.release()


def save_result(name, image, boxes, scores, ratio, pad):
    # NMS前候选框数量
    candidate_count = np.sum(scores > CONF_THRESHOLD)

    # 统一后处理
    det_boxes, det_scores = postprocess(
        boxes, scores, ratio, pad, image.shape, CONF_THRESHOLD, IOU_THRESHOLD
    )

    print(f"\n========== {name} ==========")
    print("最大置信度：", scores.max())
    print("NMS前候选框数量：", candidate_count)
    print("NMS后检测框数量：", len(det_boxes))

    for box, score in zip(det_boxes, det_scores):
        print(f"坐标：{box}, 置信度：{score:.4f}")

    # 绘制检测结果
    result = draw_detections(image, det_boxes, det_scores)

    cv2.imwrite(str(OUTPUT_DIR / f"{name}.jpg"), result)

    return result


def main():
    original_image = cv2.imread(IMAGE_PATH)

    # 统一Letterbox预处理
    image, ratio, pad = letterbox(original_image, IMG_SIZE)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # 保存预处理后的RGB数据
    image = np.fromfile("input_cpp.bin", dtype=np.uint8).reshape(320, 320, 3)
    # ONNX FP32
    onnx_boxes, onnx_scores = inference_onnx(image)

    onnx_result = save_result(
        "onnx", original_image, onnx_boxes, onnx_scores, ratio, pad
    )

    # # 原始RKNN INT8
    # rknn_boxes, rknn_scores = inference_rknn(image, split=False)
    # # 保存模型输出

    # rknn_result = save_result(
    #     "rknn", original_image, rknn_boxes, rknn_scores, ratio, pad
    # )

    # 优化RKNN INT8
    split_boxes, split_scores = inference_rknn(image, split=True)
    # 保存模型输出
    split_boxes.astype(np.float32).tofile("boxes_python.bin")
    split_scores.astype(np.float32).tofile("scores_python.bin")
    split_result = save_result(
        "rknn_split", original_image, split_boxes, split_scores, ratio, pad
    )

    # 拼接三张检测结果
    comparison = np.hstack(
        [
            onnx_result,
            # rknn_result,
            split_result,
        ]
    )

    cv2.imwrite(str(OUTPUT_DIR / "comparison.jpg"), comparison)


if __name__ == "__main__":
    main()
