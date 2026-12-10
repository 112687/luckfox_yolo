import numpy as np

# 读取两端预处理后的RGB数据
cpp = np.fromfile("input_cpp.bin", dtype=np.uint8).reshape(320, 320, 3)
python = np.fromfile("input_python.bin", dtype=np.uint8).reshape(320, 320, 3)

# 转换为int16，防止减法溢出
diff = np.abs(cpp.astype(np.int16) - python.astype(np.int16))

print("平均绝对误差：", diff.mean())
print("最大绝对误差：", diff.max())
print("相同元素比例：", np.mean(diff == 0) * 100, "%")
print("不同元素数量：", np.count_nonzero(diff))

# 分别统计RGB三个通道的误差
print("R通道平均误差：", diff[:, :, 0].mean())
print("G通道平均误差：", diff[:, :, 1].mean())
print("B通道平均误差：", diff[:, :, 2].mean())
