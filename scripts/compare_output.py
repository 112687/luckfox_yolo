import numpy as np

cpp_boxes = np.fromfile("boxes_cpp.bin", dtype=np.float32).reshape(4, 2100)
python_boxes = np.fromfile("boxes_python.bin", dtype=np.float32).reshape(4, 2100)

cpp_scores = np.fromfile("scores_cpp.bin", dtype=np.float32)
python_scores = np.fromfile("scores_python.bin", dtype=np.float32)

box_error = np.abs(cpp_boxes - python_boxes)
score_error = np.abs(cpp_scores - python_scores)

print("坐标平均误差：", box_error.mean())
print("坐标最大误差：", box_error.max())

print("置信度平均误差：", score_error.mean())
print("置信度最大误差：", score_error.max())

print("C++最大置信度：", cpp_scores.max())
print("Python最大置信度：", python_scores.max())

print("C++候选框数量：", np.sum(cpp_scores > 0.25))
print("Python候选框数量：", np.sum(python_scores > 0.25))

# 比较有效候选框
mask = (cpp_scores > 0.25) | (python_scores > 0.25)

print("\n========== 有效候选框 ==========")

for i in np.where(mask)[0]:
    print(f"索引：{i:4d} C++：{cpp_scores[i]:.6f} Python：{python_scores[i]:.6f}")
# 提取有效候选框的坐标误差
valid_box_error = box_error[:, mask]

print("\n========== 有效候选框坐标误差 ==========")

print("有效候选框数量：", np.sum(mask))
print("坐标平均误差：", valid_box_error.mean())
print("坐标最大误差：", valid_box_error.max())

# 分别统计xywh四个坐标的误差
for i, name in enumerate(["x", "y", "w", "h"]):
    print(
        f"{name} 平均误差：{valid_box_error[i].mean():.6f} "
        f"最大误差：{valid_box_error[i].max():.6f}"
    )

# 查看每个有效候选框的坐标
for i in np.where(mask)[0]:
    print(f"\n索引：{i}")
    print("C++：   ", cpp_boxes[:, i])
    print("Python：", python_boxes[:, i])
    print("误差：  ", box_error[:, i])
