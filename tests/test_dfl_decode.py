import numpy as np
from scripts.postprocess import dfl_decode


def test_zero_input():
    """测试所有 logits 为 0 的情况"""

    reg_output = np.zeros((1, 64, 2100), dtype=np.float32)

    distances = dfl_decode(reg_output)

    print("输出形状:", distances.shape)
    print("第一个预测点:", distances[0, :, 0])

    assert distances.shape == (1, 4, 2100)

    np.testing.assert_allclose(distances, 7.5, atol=1e-6)

    print("零输入测试通过")


def test_specific_distance():
    """测试四个方向具有不同预测距离的情况"""

    reg_output = np.full((1, 64, 2100), -20.0, dtype=np.float32)

    x = reg_output.reshape(1, 4, 16, 2100)

    x[:, 0, 2, :] = 20.0  # left
    x[:, 1, 4, :] = 20.0  # top
    x[:, 2, 6, :] = 20.0  # right
    x[:, 3, 8, :] = 20.0  # bottom

    distances = dfl_decode(reg_output)

    print("输出形状:", distances.shape)
    print("第一个预测点:", distances[0, :, 0])

    expected = np.array([2, 4, 6, 8], dtype=np.float32).reshape(1, 4, 1)

    np.testing.assert_allclose(
        distances, np.broadcast_to(expected, distances.shape), atol=1e-6
    )

    print("指定距离测试通过")


if __name__ == "__main__":
    test_zero_input()
    test_specific_distance()
