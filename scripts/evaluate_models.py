from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from scripts.postprocess import (
    letterbox,
    postprocess,
    dfl_decode,
    make_anchors,
    bbox_decode,
)
from rknn.api import RKNN


IMAGE_DIR = Path("/mnt/d/WFH/datasets/WIDER_YOLO/images/val")

LABEL_DIR = Path("/mnt/d/WFH/datasets/WIDER_YOLO/labels/val")

IMG_SIZE = 320
CONF_THRESHOLD = 0.001
IOU_THRESHOLD = 0.7
MAX_DET = 300
ANCHORS, STRIDES = make_anchors(IMG_SIZE)
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def init_onnx():
    session = ort.InferenceSession(
        "models/yolov5_face.onnx", providers=["CPUExecutionProvider"]
    )
    return session


def init_rknn(mode="original"):
    rknn = RKNN(verbose=False)

    try:
        ret = rknn.config(
            target_platform="rv1106",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype="asymmetric_quantized-8",
            quantized_algorithm="mmse",
        )

        if ret != 0:
            raise RuntimeError("RKNN 配置失败")

        # 根据模式选择输出节点
        if mode == "original":
            ret = rknn.load_onnx(model="models/yolov5_face.onnx")

        elif mode == "split":
            ret = rknn.load_onnx(
                model="models/yolov5_face.onnx",
                outputs=[
                    "/model.24/Mul_2_output_0",
                    "/model.24/Sigmoid_output_0",
                ],
            )

        elif mode == "raw_reg":
            ret = rknn.load_onnx(
                model="models/yolov5_face.onnx",
                outputs=[
                    "/model.24/Split_output_0",
                    "/model.24/Sigmoid_output_0",
                ],
            )

        else:
            raise ValueError(f"不支持的模式: {mode}")

        if ret != 0:
            raise RuntimeError("ONNX 加载失败")

        # INT8 量化
        ret = rknn.build(
            do_quantization=True,
            dataset="datasets/face_dataset.txt",
        )

        if ret != 0:
            raise RuntimeError("RKNN 构建失败")

        # 初始化模拟器
        ret = rknn.init_runtime()

        if ret != 0:
            raise RuntimeError("RKNN 初始化失败")

        return rknn

    except Exception:
        rknn.release()
        raise


def inference_rknn(rknn, image, mode="original"):

    input_data = np.expand_dims(image, axis=0)

    outputs = rknn.inference(inputs=[input_data], data_format=["nhwc"])

    if outputs is None:
        raise RuntimeError("RKNN 推理失败")

    if mode == "original":
        boxes = outputs[0][0, :4, :]
        scores = outputs[0][0, 4, :]

    elif mode == "split":
        boxes = outputs[0][0, :, :]
        scores = outputs[1][0, 0, :]

    elif mode == "raw_reg":
        reg_output = np.asarray(outputs[0])
        scores = np.asarray(outputs[1]).reshape(-1)

        if reg_output.shape != (1, 64, 2100):
            raise RuntimeError(f"回归输出形状异常: {reg_output.shape}")

        if scores.shape != (2100,):
            raise RuntimeError(f"分类输出形状异常: {scores.shape}")

        if not np.issubdtype(reg_output.dtype, np.floating):
            raise RuntimeError(f"回归输出尚未反量化: {reg_output.dtype}")

        # CPU DFL 解码
        distances = dfl_decode(reg_output)

        # CPU BBox 解码
        boxes = bbox_decode(distances, ANCHORS, STRIDES)[0]

    else:
        raise ValueError(f"不支持的模式: {mode}")

    return boxes, scores


def inference_onnx(session, image):
    # RGB HWC -> FP32 NCHW
    input_data = image.astype(np.float32) / 255.0
    input_data = input_data.transpose(2, 0, 1)[None, ...]
    input_name = session.get_inputs()[0].name
    output = np.asarray(session.run(None, {input_name: input_data})[0])
    boxes = output[0, :4, :]
    scores = output[0, 4, :]
    return boxes, scores


def evaluate_model(inference_func, image_paths):
    all_correct = []
    all_scores = []
    total_gt = 0

    for i, image_path in enumerate(image_paths):
        # 读取图片
        original_image = cv2.imread(str(image_path))

        # 读取真实框
        label_path = get_label_path(image_path)
        gt_boxes = load_labels(label_path, original_image.shape)

        total_gt += len(gt_boxes)

        # 图像预处理
        image, ratio, pad = letterbox(original_image, IMG_SIZE)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 模型推理
        boxes, scores = inference_func(image)

        # 后处理
        pred_boxes, pred_scores = postprocess(
            boxes,
            scores,
            ratio,
            pad,
            original_image.shape,
            CONF_THRESHOLD,
            IOU_THRESHOLD,
        )

        # 限制最大检测框数量
        order = np.argsort(-pred_scores, kind="stable")[:MAX_DET]

        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]

        # 预测框与真实框匹配
        correct = match_predictions(pred_boxes, gt_boxes)

        # 保存匹配结果和置信度
        all_correct.append(correct)
        all_scores.append(pred_scores)

        # 输出评估进度
        if (i + 1) % 100 == 0:
            print(f"评估进度：{i + 1}/{len(image_paths)}")

    # 合并所有图片的预测结果
    all_correct = np.concatenate(all_correct, axis=0)
    all_scores = np.concatenate(all_scores, axis=0)

    # 计算评价指标
    return compute_metrics(all_correct, all_scores, total_gt)


def get_image_paths():
    return sorted(
        path
        for path in IMAGE_DIR.rglob("*")
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )


def get_label_path(image_path):
    relative_path = image_path.relative_to(IMAGE_DIR)

    label_path = LABEL_DIR / relative_path.with_suffix(".txt")

    return label_path


def load_labels(label_path, image_shape):
    h, w = image_shape[:2]

    boxes = []

    if not label_path.exists():
        return np.empty((0, 4), dtype=np.float32)

    with open(label_path, "r") as f:
        for line in f:
            cls, x, y, bw, bh = map(float, line.split())

            # 归一化坐标转换为像素坐标
            x *= w
            y *= h
            bw *= w
            bh *= h

            # xywh转换为xyxy
            x1 = x - bw / 2
            y1 = y - bh / 2
            x2 = x + bw / 2
            y2 = y + bh / 2

            boxes.append([x1, y1, x2, y2])

    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def box_iou(boxes1, boxes2):
    # 计算两个集合中每个框的面积
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])

    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    # 交集左上角坐标
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])

    # 交集右下角坐标
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])

    # 交集宽高
    wh = np.maximum(rb - lt, 0)

    # 交集面积
    intersection = wh[:, :, 0] * wh[:, :, 1]

    # 并集面积
    union = area1[:, None] + area2[None, :] - intersection

    return intersection / np.maximum(union, 1e-7)


def match_predictions(pred_boxes, gt_boxes):
    # 每个预测框在10个IoU阈值下是否匹配成功
    correct = np.zeros((len(pred_boxes), len(IOU_THRESHOLDS)), dtype=bool)

    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return correct

    # 计算IoU矩阵
    iou = box_iou(gt_boxes, pred_boxes)

    for i, threshold in enumerate(IOU_THRESHOLDS):
        # 获取满足IoU阈值的匹配
        gt_idx, pred_idx = np.where(iou >= threshold)

        # 按IoU从大到小排序
        order = np.argsort(-iou[gt_idx, pred_idx])

        matched_gt = set()
        matched_pred = set()

        for j in order:
            g = gt_idx[j]
            p = pred_idx[j]

            # 防止重复匹配
            if g in matched_gt or p in matched_pred:
                continue

            matched_gt.add(g)
            matched_pred.add(p)

            correct[p, i] = True

    return correct


def compute_ap(recall, precision):
    # 没有正确匹配的预测框
    if len(recall) == 0 or recall[-1] == 0:
        return 0.0
    # 在曲线两端添加边界值
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    # 构建Precision包络线
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]

    # 101点插值
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)

    # 计算曲线下面积
    ap = np.trapz(y, x)

    return ap


def compute_metrics(correct, scores, num_gt):
    # 没有预测框或真实框
    if len(scores) == 0 or num_gt == 0:
        return 0.0, 0.0, 0.0, 0.0

    # 按置信度从高到低排序
    order = np.argsort(-scores, kind="stable")

    correct = correct[order]
    scores = scores[order]

    # 累计TP和FP
    tp = np.cumsum(correct, axis=0)
    fp = np.cumsum(~correct, axis=0)

    # 计算Recall和Precision曲线
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1e-7)

    # 计算10个IoU阈值下的AP
    ap = np.zeros(len(IOU_THRESHOLDS))

    for i in range(len(IOU_THRESHOLDS)):
        ap[i] = compute_ap(recall[:, i], precision[:, i])

    # IoU=0.5时的F1分数
    f1 = (
        2
        * precision[:, 0]
        * recall[:, 0]
        / np.maximum(precision[:, 0] + recall[:, 0], 1e-7)
    )

    # 选择F1最大的置信度工作点
    best_idx = np.argmax(f1)

    p = precision[best_idx, 0]
    r = recall[best_idx, 0]

    map50 = ap[0]
    map50_95 = ap.mean()

    return p, r, map50, map50_95


if __name__ == "__main__":
    if __name__ == "__main__":
        image_paths = get_image_paths()

        print(f"评估图片数量: {len(image_paths)}")

        # 1. ONNX FP32 基准测试
        print("\n========== ONNX FP32 ==========")

        session = init_onnx()

        p, r, map50, map50_95 = evaluate_model(
            lambda image: inference_onnx(session, image),
            image_paths,
        )

        print(f"Precision: {p:.6f}")
        print(f"Recall: {r:.6f}")
        print(f"mAP50: {map50:.6f}")
        print(f"mAP50-95: {map50_95:.6f}")

        # 2. RKNN INT8 优化模型测试
        print("\n========== RAW REG RKNN INT8 ==========")

        mode = "raw_reg"
        rknn = init_rknn(mode=mode)

        try:
            p, r, map50, map50_95 = evaluate_model(
                lambda image: inference_rknn(rknn, image, mode=mode),
                image_paths,
            )

            print(f"Precision: {p:.6f}")
            print(f"Recall: {r:.6f}")
            print(f"mAP50: {map50:.6f}")
            print(f"mAP50-95: {map50_95:.6f}")

        finally:
            rknn.release()
