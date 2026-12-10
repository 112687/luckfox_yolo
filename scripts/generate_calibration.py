from pathlib import Path
import random
import shutil

# Windows 训练集图片路径
SOURCE = Path("/mnt/d/WFH/datasets/WIDER_YOLO/images/train")

# 量化校准图片保存路径
TARGET = Path("datasets/face_calibration")

# 校准图片数量
NUM_IMAGES = 200

# 固定随机种子，保证实验可复现
random.seed(42)

# 创建目标目录
TARGET.mkdir(parents=True, exist_ok=True)

# 获取所有训练集图片
images = sorted(SOURCE.rglob("*.jpg"))

# 随机抽取200张真实图片
samples = random.sample(images, NUM_IMAGES)

# 生成量化数据集列表
with open("datasets/face_dataset.txt", "w") as f:

    for i, image in enumerate(samples):

        # 设置图片保存路径
        target_path = TARGET / f"face_{i:04d}.jpg"

        # 复制图片
        shutil.copy2(image, target_path)

        # 写入图片绝对路径
        f.write(str(target_path.resolve()) + "\n")

print("量化校准数据集生成成功！")
print(f"图片数量：{NUM_IMAGES}")