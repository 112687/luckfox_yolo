
import torch
import torchvision
import onnx

# 1. 加载 ResNet18 模型
model = torchvision.models.resnet18(weights=None)
model.eval()

# 2. 创建模拟输入张量
dummy_input = torch.randn(1, 3, 224, 224)

# 3. 导出 ONNX 模型
try:
    torch.onnx.export(
        model,
        dummy_input,
        "models/resnet18.onnx",
        opset_version=11,
        input_names=["input"],
        output_names=["output"]
    )

    print("ONNX 导出成功！")

    # 4. 检查 ONNX 模型合法性
    onnx_model = onnx.load("models/resnet18.onnx")
    onnx.checker.check_model(onnx_model)

    print("ONNX 模型检查通过！")

except Exception as e:
    print(f"测试失败：{e}")
    raise
