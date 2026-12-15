from pathlib import Path

import cv2
import numpy as np

from scripts.postprocess import letterbox


original_list = Path("datasets/face_dataset.txt")
letterbox_list = Path("datasets/face_dataset_letterbox.txt")

original_paths = [
    Path(p.strip()) for p in original_list.read_text().splitlines() if p.strip()
]

letterbox_paths = [
    Path(p.strip()) for p in letterbox_list.read_text().splitlines() if p.strip()
]

assert len(original_paths) == len(letterbox_paths)

saved_images = {p.stem: p for p in letterbox_paths}

assert len(saved_images) == len(letterbox_paths)

passed = 0
failed = 0
max_error = 0

for original_path in original_paths:
    saved_path = saved_images[original_path.stem]

    original = cv2.imread(str(original_path))
    saved = cv2.imread(str(saved_path))

    assert original is not None
    assert saved is not None

    # 模拟实际推理预处理
    expected, _, _ = letterbox(original, 320)
    expected = cv2.cvtColor(expected, cv2.COLOR_BGR2RGB)

    # 模拟读取保存后的校准图片
    actual = cv2.cvtColor(saved, cv2.COLOR_BGR2RGB)

    assert actual.shape == (320, 320, 3)
    assert actual.dtype == np.uint8

    # 使用有符号整数，避免 uint8 减法溢出
    diff = np.abs(expected.astype(np.int16) - actual.astype(np.int16))

    error = int(diff.max())
    max_error = max(max_error, error)

    if np.array_equal(expected, actual):
        passed += 1
    else:
        failed += 1
        print(f"不一致: {original_path.name}")
        print(f"最大像素误差: {error}")

print("\n========== 校准一致性检查 ==========")
print(f"图片总数: {len(original_paths)}")
print(f"通过数量: {passed}")
print(f"失败数量: {failed}")
print(f"最大像素误差: {max_error}")
