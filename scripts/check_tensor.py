import numpy as np
from pathlib import Path

root = Path("accuracy_analysis/face")

names = [
    "_model_24_Split_output_1-rs.npy",     # Sigmoid前
    "_model_24_Split_output_1_rs_sw.npy",  # Sigmoid后
    "_model_24_Mul_2_output_0-rs.npy",     # 边界框坐标
    "output0-rs.npy",                     # Concat后
    "output0_int8.npy",                   # Reshape后
    "output0.npy"                        # 最终输出
]

for name in names:
    print("\n==========", name, "==========")

    for mode in ["golden", "simulator"]:

        data = np.load(root / mode / "npy" / name)

        print("\n模式：", mode)
        print("原始形状：", data.shape)
        print("数据类型：", data.dtype)

        # 提取三维输出中的置信度
        if data.shape == (1, 5, 2100):
            data = data[0, 4, :]

        # 提取四维输出中的置信度
        elif data.shape == (5, 1, 1, 2100):
            data = data[4, 0, 0, :]

        # 统计数值
        print("最小值：", data.min())
        print("最大值：", data.max())
        print("平均值：", data.mean())
        print("非零元素数量：", np.count_nonzero(data))
        print("唯一值数量：", len(np.unique(data)))
        print("Top10：", np.sort(data.flatten())[-10:])