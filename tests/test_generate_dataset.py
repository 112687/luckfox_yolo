from pathlib import Path
from PIL import Image
import numpy as np


dataset_dir = Path("datasets/calibration")
dataset_dir.mkdir(parents=True, exist_ok=True)

# //生成校准数据集
#固定随机种子
rng = np.random.default_rng(42)


# 生成100张随机图片
with open("datasets/dataset.txt", "w") as f:
    for i in range(100):
        img = rng.integers(
            0, 256,
            size=(224, 224, 3),
            dtype=np.uint8
        )

        path = dataset_dir / f"image_{i}.png"

        Image.fromarray(img).save(path)

        f.write(str(path.resolve()) + "\n")

print("校准数据集生成成功！")
