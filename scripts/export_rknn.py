import re

from rknn.api import RKNN
rknn  = RKNN(verbose=True,verbose_file="rknn_face_build.log")

# 配置参数
try:
    ret = rknn.config(

        target_platform="rv1106",
        mean_values=[[0,0,0]] ,
        std_values=[[255,255,255 ]],
        quantized_dtype= "asymmetric_quantized-8" ,
        quantized_algorithm="normal",

    )

    # 加载模型
    ret = rknn.load_onnx(
    model="models/yolov5_face.onnx",
    outputs=[
        "/model.24/Mul_2_output_0",
        "/model.24/Sigmoid_output_0"
    ]
    )

    # 量化

    ret = rknn.build(
        # 开启量化
        do_quantization=True,
        dataset="datasets/face_dataset.txt" 
    )

    # 导出rknn模型
    ret = rknn.export_rknn("models/yolov5_face_splite.rknn")

    print("量化成功!")

finally:
    rknn.release()

# 读取日志文件
    with open("rknn_face_build.log", "r", encoding="utf-8") as f:
        content = f.read()

    # 去除ANSI颜色控制字符（ESC）
    content = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", content)

    # 将清理后的日志重新写入文件
    with open("rknn_face_build.log", "w", encoding="utf-8") as f:
        f.write(content)
