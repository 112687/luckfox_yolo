import numpy as np
import cv2


def filter_boxes(boxes, scores, conf_threshold=0.25):
    """
    根据置信度阈值过滤边界框。

    Args:
        boxes: numpy.ndarray, 形状为 (4, N) 的边界框坐标数组, 4 表示 [x1, y1, x2, y2], N 为候选框数量
        scores: numpy.ndarray, 形状为 (N,) 的置信度数组
        conf_threshold: float, 置信度阈值, 低于该值的边界框将被过滤, 默认为 0.25

    Returns:
        boxes: numpy.ndarray, 形状为 (M, 4) 的过滤后边界框, M <= N
        scores: numpy.ndarray, 形状为 (M,) 的过滤后置信度
    """
    # 生成布尔掩码: 标记所有置信度大于阈值的位置
    mask = scores > conf_threshold

    # 按掩码筛选边界框并转置, 从 (4, M) 变为 (M, 4) 便于后续处理
    boxes = boxes[:, mask].T
    # 按掩码筛选对应的置信度分数
    scores = scores[mask]

    return boxes, scores


def xywh2xyxy(boxes):
    """
    将边界框格式从 xywh (中心点 + 宽高) 转换为 xyxy (左上角 + 右下角)。

    Args:
        boxes: numpy.ndarray, 形状为 (N, 4) 的边界框数组, 每行格式为 [center_x, center_y, width, height]

    Returns:
        numpy.ndarray, 形状为 (N, 4) 的边界框数组, 每行格式为 [x1, y1, x2, y2]
            (x1,y1 为左上角坐标, x2,y2 为右下角坐标)
    """
    # 先复制一份输入数组, 避免原地修改原数据
    result = boxes.copy()

    # 左上角 x 坐标 = 中心 x - 宽度的一半
    result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    # 左上角 y 坐标 = 中心 y - 高度的一半
    result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    # 右下角 x 坐标 = 中心 x + 宽度的一半
    result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    # 右下角 y 坐标 = 中心 y + 高度的一半
    result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    return result


def nms(boxes, scores, iou_threshold=0.45):
    """
    非极大值抑制 (Non-Maximum Suppression), 去除重叠严重的重复边界框。

    算法流程:
        1. 将所有候选框按置信度从大到小排序
        2. 每次取出当前置信度最高的框, 标记为保留
        3. 计算该框与剩余所有框的 IoU, 移除 IoU 超过阈值的重叠框
        4. 重复以上步骤直到候选框为空

    Args:
        boxes: numpy.ndarray, 形状为 (N, 4) 的边界框数组, 每行格式为 [x1, y1, x2, y2]
        scores: numpy.ndarray, 形状为 (N,) 的置信度数组
        iou_threshold: float, IoU 阈值, 两个框 IoU 超过该阈值时会被去除重复, 默认为 0.45

    Returns:
        numpy.ndarray, 形状为 (M,) 的索引数组 (dtype=int32), 指向保留下来的边界框在输入数组中的位置
    """
    # 提取边界框的四个坐标分量, 方便后续计算
    x1 = boxes[:, 0]  # 左上角 x
    y1 = boxes[:, 1]  # 左上角 y
    x2 = boxes[:, 2]  # 右下角 x
    y2 = boxes[:, 3]  # 右下角 y

    # 预计算每个边界框的面积, 用于后续 IoU 公式中的并集计算
    areas = (x2 - x1) * (y2 - y1)

    # 按置信度降序排序, -scores 实现从大到小, argsort 返回排序后的原始索引
    order = np.argsort(-scores)

    # 用于收集最终保留下来的边界框索引
    keep = []

    # 当仍有候选框待处理时循环
    while order.size > 0:
        # 取出当前置信度最高的那个框的索引, 直接保留
        i = order[0]
        keep.append(i)

        # 计算框 i 与剩余所有候选框 (order[1:]) 的交集区域
        # 交集的左上角: 取两者左上角 x/y 的较大者
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        # 交集的右下角: 取两者右下角 x/y 的较小者
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        # 交集的宽高, 使用 maximum(0, ...) 确保无交集时不会出现负值
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)

        # 交集面积
        intersection = w * h

        # 并集面积 = 框 i 面积 + 候选框面积 - 交集面积 (容斥原理)
        union = areas[i] + areas[order[1:]] - intersection

        # IoU = 交集 / 并集, 分母加 1e-7 防止除零
        iou = intersection / np.maximum(union, 1e-7)

        # 从剩余候选框中移除与框 i IoU 超过阈值的那些, 保留下来进入下一轮循环
        order = order[1:][iou <= iou_threshold]

    # 转换为 int32 类型返回, 便于后续作为索引使用
    return np.array(keep, dtype=np.int32)


def scale_boxes(boxes, ratio, pad, original_shape):
    boxes = boxes.copy()

    pad_x, pad_y = pad
    height, width = original_shape[:2]

    # 去除Letterbox填充
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y

    # 还原缩放比例
    boxes /= ratio

    # 防止坐标超出原始图像范围
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)

    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    return boxes


def postprocess(
    boxes, scores, ratio, pad, original_shape, conf_threshold=0.25, iou_threshold=0.45
):
    # 置信度筛选
    boxes, scores = filter_boxes(boxes, scores, conf_threshold)

    # 坐标格式转换
    boxes = xywh2xyxy(boxes)

    # NMS
    keep = nms(boxes, scores, iou_threshold)

    boxes = boxes[keep]
    scores = scores[keep]

    # 还原原始图像坐标
    boxes = scale_boxes(boxes, ratio, pad, original_shape)

    return boxes, scores


def dfl_decode(reg_output, reg_max=16):
    reg_output = np.asarray(reg_output, dtype=np.float32)

    batch, channels, num_points = reg_output.shape

    assert channels == 4 * reg_max

    # 1. 拆分四个方向
    x = reg_output.reshape(batch, 4, reg_max, num_points)

    # 2. 数值稳定的 Softmax
    x = x - np.max(x, axis=2, keepdims=True)
    x = np.exp(x)
    x = x / np.sum(x, axis=2, keepdims=True)

    # 3. 构造距离权重 0~15
    weights = np.arange(reg_max, dtype=np.float32)
    weights = weights.reshape(1, 1, reg_max, 1)

    # 4. 计算距离期望
    distances = np.sum(x * weights, axis=2)

    return distances


def letterbox(image, size=320):
    h, w = image.shape[:2]

    ratio = min(size / h, size / w)

    new_w = round(w * ratio)
    new_h = round(h * ratio)

    image = cv2.resize(image, (new_w, new_h))

    dw = size - new_w
    dh = size - new_h

    left = dw // 2
    right = dw - left
    top = dh // 2
    bottom = dh - top

    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    return image, ratio, (left, top)


def draw_detections(image, boxes, scores):

    image = image.copy()

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box.astype(int)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(
            image,
            f"face {score:.3f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    return image


def make_anchors(input_size=320, strides=(8, 16, 32)):
    anchor_points = []
    stride_tensor = []

    for stride in strides:
        h = input_size // stride
        w = input_size // stride

        # 生成网格中心坐标
        sx = np.arange(w, dtype=np.float32) + 0.5
        sy = np.arange(h, dtype=np.float32) + 0.5

        # 生成二维坐标网格
        xx, yy = np.meshgrid(sx, sy, indexing="xy")

        # 拼接 x、y 坐标
        anchors = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=0)

        anchor_points.append(anchors)

        # 每个预测点对应的 stride
        stride_tensor.append(np.full((1, h * w), stride, dtype=np.float32))

    anchor_points = np.concatenate(anchor_points, axis=1)[None, ...]

    stride_tensor = np.concatenate(stride_tensor, axis=1)
    return anchor_points, stride_tensor


def bbox_decode(distances, anchor_points, stride_tensor):
    distances = np.asarray(distances, dtype=np.float32)

    # 1. Slice：拆分 LT 和 RB
    lt = distances[:, :2, :]
    rb = distances[:, 2:, :]

    # 2. Sub：计算左上角
    x1y1 = anchor_points - lt

    # 3. Add：计算右下角
    x2y2 = anchor_points + rb

    # 4. Add + Div：计算中心点
    xy = (x1y1 + x2y2) / 2.0

    # 5. Sub：计算宽高
    wh = x2y2 - x1y1

    # 6. Concat：拼接 XYWH
    boxes = np.concatenate([xy, wh], axis=1)

    # 7. Mul：转换为像素坐标
    boxes = boxes * stride_tensor

    return boxes
