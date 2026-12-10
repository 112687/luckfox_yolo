import numpy as np


def quantize(x, scale, zp):
    """FP32 转 INT8"""

    # 缩放并添加零点
    q = np.round(x / scale) + zp

    # 限制 INT8 数值范围
    q = np.clip(q, -128, 127)

    # 转换为 INT8 类型
    return q.astype(np.int8)


def dequantize(q, scale, zp):
    """INT8 转 FP32"""

    # 先转换为浮点数，避免整数运算溢出
    return (q.astype(np.float32) - zp) * scale


if __name__ == "__main__":

    # 原始浮点数据
    x = np.array(
        [-1.23, -0.56, 0.0, 0.78, 1.237],
        dtype=np.float32
    )

    # 缩放因子
    scale = 0.02

    # 零点
    zp = -10

    # 执行量化
    q = quantize(x, scale, zp)

    # 执行反量化
    x_hat = dequantize(q, scale, zp)

    # 计算绝对误差
    error = np.abs(x - x_hat)

    print("原始 FP32：", x)
    print("量化 INT8：", q)
    print("反量化 FP32：", x_hat)
    print("绝对误差：", error)
    print("平均绝对误差：", error.mean())
    print("最大绝对误差：", error.max())