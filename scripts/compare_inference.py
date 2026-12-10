import cv2
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN


def letterbox(image, size=320):
    """保持宽高比缩放，并填充至指定尺寸"""

    h, w = image.shape[:2]

    # 计算缩放比例
    ratio = min(size / w, size / h)

    # 计算缩放后的尺寸
    new_w = round(w * ratio)
    new_h = round(h * ratio)

    image = cv2.resize(image, (new_w, new_h))

    # 计算填充尺寸
    dw = size - new_w
    dh = size - new_h

    left = dw // 2
    right = dw - left
    top = dh // 2
    bottom = dh - top

    # 使用114进行边缘填充
    image = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    return image


# 读取原始图片
image = cv2.imread("datasets/test/face.jpg")
assert image is not None, "图片读取失败"
# Letterbox预处理
image = letterbox(image)

# BGR转RGB
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# 创建ONNX Runtime推理会话
session = ort.InferenceSession(
    "models/yolov5_face.onnx",
    providers=["CPUExecutionProvider"]
)

# UINT8转FP32，并归一化
onnx_input = rgb.astype(np.float32) / 255.0

# HWC转CHW
onnx_input = onnx_input.transpose(2, 0, 1)

# 增加Batch维度
onnx_input = np.expand_dims(onnx_input, axis=0)

# 获取模型输入名称
input_name = session.get_inputs()[0].name

# 执行ONNX推理
onnx_output = session.run(
    None,
    {input_name: onnx_input}
)[0]
# 确认输出为NumPy数组，同时进行类型收窄
assert isinstance(onnx_output, np.ndarray)

print("ONNX输出形状：", onnx_output.shape)
print("ONNX输出类型：", onnx_output.dtype)

# 创建RKNN对象
rknn = RKNN(verbose=False)
try: 

    # 配置量化参数，与之前保持一致
    ret = rknn.config(
        target_platform="rv1106",
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="normal"
    )
    assert ret == 0, "RKNN配置失败"

    # 加载原始ONNX模型
    ret = rknn.load_onnx(
        model="models/yolov5_face.onnx",
        outputs=[
        "/model.24/Mul_2_output_0",
        "/model.24/Sigmoid_output_0"
    ]

    )
    assert ret == 0, "ONNX模型加载失败"

    # 重新构建INT8量化模型
    ret = rknn.build(
        do_quantization=True,
        dataset="datasets/face_dataset.txt"
    )
    assert ret == 0, "RKNN模型构建失败"

    # 初始化PC模拟器
    ret = rknn.init_runtime()
    assert ret == 0, "RKNN初始化失败"

    # 增加Batch维度，保持NHWC布局
    rknn_input = np.expand_dims(rgb, axis=0)

    # 执行RKNN推理
    rknn_outputs = rknn.inference(
        inputs=[rknn_input],
        data_format=["nhwc"]
    )

    assert rknn_outputs is not None, "RKNN推理失败"

    # 分别获取两个输出
    rknn_boxes = rknn_outputs[0]
    rknn_scores = rknn_outputs[1]

    print("RKNN输出数量：", len(rknn_outputs))
    print("RKNN坐标形状：", rknn_boxes.shape)
    print("RKNN置信度形状：", rknn_scores.shape)

finally:
# 释放资源
    rknn.release()  


# 分离边界框坐标
onnx_boxes = onnx_output[0, :4, :]
rknn_boxes = rknn_outputs[0][0, :, :]

# 分离人脸置信度
onnx_scores = onnx_output[0, 4, :]
rknn_scores = rknn_outputs[1][0, 0, :]

# 计算绝对误差
box_error = np.abs(onnx_boxes - rknn_boxes)
score_error = np.abs(onnx_scores - rknn_scores)

print("\n========== 坐标误差 ==========")
print("平均绝对误差：", box_error.mean())
print("最大绝对误差：", box_error.max())

print("\n========== 置信度误差 ==========")
print("平均绝对误差：", score_error.mean())
print("最大绝对误差：", score_error.max())

print("\n========== 置信度对比 ==========")
print("ONNX最大置信度：", onnx_scores.max())
print("RKNN最大置信度：", rknn_scores.max())

print("ONNX置信度唯一值数量：", len(np.unique(onnx_scores)))
print("RKNN置信度唯一值数量：", len(np.unique(rknn_scores)))

print("\n========== 候选框数量 ==========")
print("ONNX：", np.sum(onnx_scores > 0.25))
print("RKNN：", np.sum(rknn_scores > 0.25))



# 筛选任意一个模型置信度大于0.25的候选框
mask = (onnx_scores > 0.25) | (rknn_scores > 0.25)

# 计算有效候选框的坐标误差
valid_box_error = np.abs(
    onnx_boxes[:, mask] - rknn_boxes[:, mask]
)

valid_score_error = np.abs(
    onnx_scores[mask] - rknn_scores[mask]
)

print("\n========== 有效候选框误差 ==========")
print("候选框数量：", np.sum(mask))
print("坐标平均误差：", valid_box_error.mean())
print("坐标最大误差：", valid_box_error.max())
print("置信度平均误差：", valid_score_error.mean())
print("置信度最大误差：", valid_score_error.max())

# 分别统计x、y、w、h的误差
for i, name in enumerate(["x", "y", "w", "h"]):
    print(f"{name}平均误差：", valid_box_error[i].mean())
    print(f"{name}最大误差：", valid_box_error[i].max())