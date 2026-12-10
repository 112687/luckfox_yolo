import cv2
import numpy as np
from pathlib import Path

width = 1280
height = 720

file_path = Path("results/video/test_0.yuv")

# NV12 单帧有效数据大小
frame_size = width * height * 3 // 2

# 读取原始数据
data = np.fromfile(file_path, dtype=np.uint8)

print("文件大小:", data.size)
print("理论单帧大小:", frame_size)
print("按紧密布局计算的完整帧数:", data.size // frame_size)
print("剩余字节:", data.size % frame_size)

if data.size < frame_size:
    raise ValueError("数据不足一帧")

# 取第一帧进行测试
nv12 = data[:frame_size].reshape(height * 3 // 2, width)

# NV12 转 BGR
bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

# 保存图像
output_path = "results/video/frame.jpg"

cv2.imwrite(output_path, bgr)

print("图像保存成功:", output_path)
