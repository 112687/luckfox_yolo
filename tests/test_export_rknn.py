
from rknn.api import RKNN

# 创建 RKNN 对象
rknn = RKNN(verbose=True, verbose_file="rknn_build.log")


try:

    ret = rknn.config(

        target_platform="rv1106",
        # 输入图像各个通道的均值和标准差
        # 预处理的时候需要减去均值
        mean_values=[[0,0,0]], 

        # 输入图像各通道的归一化除数
        # 每个通道的像素值减去均值后，再除以该数值
        # 这里将像素值从 [0, 255] 映射到 [0, 1]
        std_values=[[255,255,255]],
        # 量化数据类型 非对称8位量化 

        quantized_dtype="asymmetric_quantized-8",
        # 量化算法
        # normal：常规量化算法
        # 根据校准数据统计信息确定量化参数
        quantized_algorithm="normal"
    )
    assert ret == 0 ,"模型配置失败！"
    # 3. 加载 ONNX 模型
    ret = rknn.load_onnx(

        # 待转换的 ONNX 模型文件路径
        # 当前模型为 FP32 精度的 ResNet18
        model="models/resnet18.onnx"
    )
    assert ret == 0 ,"模型加载失败！"

    ret = rknn.build(
        # 开启量化
        # 是否开启量化
            # True：开启 PTQ 训练后量化
            # False：不进行量化
            # 当前 RV1106 平台要求开启量化
        do_quantization=False,
        # 校准数据集的路径清单
            # 每一行对应一张校准图片的文件路径
            # 用于统计模型激活值分布、计算量化参数
        dataset="datasets/dataset.txt"


    )

    assert ret == 0 ,"模型构建失败！"
    ret = rknn.export_rknn(
        # 导出的 RKNN 模型文件保存路径
            # 该模型后续用于 RV1106 板端部署
            "models/resnet18_int8.rknn"
    )
    assert ret == 0, "模型导出失败"

    print("INT8 量化成功！")


finally:
    # 6. 释放 RKNN 对象占用的资源
    # 无论模型转换成功还是失败，都会执行
    rknn.release()