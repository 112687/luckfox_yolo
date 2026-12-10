
from rknn.api import RKNN

rknn= RKNN(verbose=True, verbose_file="rknn_accuracy.log")

try :
    #2.配置模型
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
    # 3. 加载原始 FP32 ONNX 模型
    ret = rknn.load_onnx(
        model="models/resnet18.onnx"  # 原始模型路径
    )
    assert ret == 0, "模型加载失败！"

    # 4. 执行 INT8 量化
    ret = rknn.build(
        do_quantization=True,  # 开启 PTQ 量化
        dataset="datasets/dataset.txt"  # 校准数据集
    )
    assert ret == 0, "模型构建失败！"

    
    images="datasets/calibration/image_0.png"
    # 执行量化误差分析
    ret = rknn.accuracy_analysis(
        #用于误差分析的图片
        
        inputs=[images],
        #误差分析结果保存路径
        output_dir="accuracy_analysis",
        # 不指定实际硬件,尝试用工具内部分析
        target=None
    )
    assert ret == 0 ,"模型分析失败！"

    print("模型分析成功！")


finally:
    rknn.release()