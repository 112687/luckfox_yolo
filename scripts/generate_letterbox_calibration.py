import cv2
from pathlib import Path
from postprocess import letterbox

# 原始校准图片
SOURCE_DIR = Path("datasets/face_calibration")

# Letterbox 校准图片
OUTPUT_DIR = Path("datasets/face_calibration_letterbox")

# 新的校准数据列表
DATASET_PATH = Path("datasets/face_dataset_letterbox.txt")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = sorted(SOURCE_DIR.glob("*.jpg"))

with open(DATASET_PATH, "w") as f:
    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"图片读取失败: {image_path}")

        # 使用与实际推理相同的 Letterbox
        image, _, _ = letterbox(image, 320)

        # 使用 PNG 无损保存，避免再次 JPEG 压缩
        output_path = OUTPUT_DIR / image_path.with_suffix(".png").name

        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"图片保存失败: {output_path}")

        # 写入绝对路径
        f.write(str(output_path.resolve()) + "\n")

print(f"校准图片数量: {len(image_paths)}")
print(f"校准数据列表: {DATASET_PATH}")
