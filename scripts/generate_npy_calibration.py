from pathlib import Path

import cv2
import numpy as np

from scripts.postprocess import letterbox

SOURCE_LIST = Path("datasets/face_dataset.txt")
OUTPUT_DIR = Path("datasets/face_calibration_npy")
DATASET_PATH = Path("datasets/face_dataset_npy.txt")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_paths = [
    Path(p.strip()) for p in SOURCE_LIST.read_text().splitlines() if p.strip()
]

with open(DATASET_PATH, "w") as f:
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        assert image is not None

        # Letterbox
        image, _, _ = letterbox(image, 320)

        # BGR -> RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # HWC -> NHWC
        # HWC -> CHW
        image = image.transpose(2, 0, 1)

        # CHW -> NCHW
        image = np.ascontiguousarray(image[None, ...])

        assert image.shape == (1, 3, 320, 320)
        assert image.dtype == np.uint8

        output_path = OUTPUT_DIR / (image_path.stem + ".npy")

        np.save(output_path, image)

        f.write(str(output_path.resolve()) + "\n")

print(f"校准图片数量: {len(image_paths)}")
print(f"校准数据列表: {DATASET_PATH}")
