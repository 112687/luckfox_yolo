from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# 资源采样文件
CSV_PATH = Path("results/profiling/resource_video_zero_copy.csv")

# 结果保存目录
OUTPUT_DIR = Path("results/profiling")

# 每秒 CPU 时间计数
CLK_TCK = 100
df = pd.read_csv(CSV_PATH)

# 转换为相对时间，从0秒开始
df["Elapsed_Time"] = df["Time"] - df["Time"].iloc[0]

# 计算相邻两次采样的时间差
df["Delta_Time"] = df["Time"].diff()

# 计算相邻两次采样的CPU计数差
df["Delta_Ticks"] = df["CPU_Ticks"].diff()


# 计算各采样区间的CPU使用率
df["CPU_Usage"] = df["Delta_Ticks"] / (CLK_TCK * df["Delta_Time"]) * 100

# 内存单位转换为MiB
df["RSS_MB"] = df["RSS_kB"] / 1024
df["HWM_MB"] = df["HWM_kB"] / 1024

# 计算整个采样区间的平均CPU使用率
avg_cpu = (
    (df["CPU_Ticks"].iloc[-1] - df["CPU_Ticks"].iloc[0])
    / (CLK_TCK * df["Elapsed_Time"].iloc[-1])
    * 100
)


print("========== Resource Profiling ==========")

print(f"采样次数: {len(df)}")
print(f"采样时长: {df['Elapsed_Time'].iloc[-1]} s")

print(f"平均CPU使用率: {avg_cpu:.2f}%")
print(f"最高采样CPU使用率: {df['CPU_Usage'].max():.2f}%")

print(f"平均RSS: {df['RSS_MB'].mean():.2f} MiB")
print(f"峰值RSS: {df['HWM_MB'].max():.2f} MiB")

print(f"平均NPU使用率: {df['NPU_Load'].mean():.2f}%")
print(f"最高采样NPU使用率: {df['NPU_Load'].max():.2f}%")


plt.figure(figsize=(10, 4))

plt.plot(df["Elapsed_Time"], df["CPU_Usage"], label="CPU Usage")

# 平均值参考线
plt.axhline(y=avg_cpu, linestyle="--", label=f"Average: {avg_cpu:.2f}%")

plt.xlabel("Time (s)")
plt.ylabel("CPU Usage (%)")
plt.title("CPU Usage")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


plt.savefig(OUTPUT_DIR / "cpu_usage_video_zero_copy.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 4))

plt.plot(df["Elapsed_Time"], df["RSS_MB"], label="RSS")

plt.plot(df["Elapsed_Time"], df["HWM_MB"], linestyle="--", label="Peak RSS (HWM)")

plt.xlabel("Time (s)")
plt.ylabel("Memory (MiB)")
plt.title("Memory Usage")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


plt.savefig(OUTPUT_DIR / "memory_usage_video_zero_copy.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 4))

plt.plot(df["Elapsed_Time"], df["NPU_Load"], label="NPU Usage")

plt.axhline(
    y=df["NPU_Load"].mean(),
    linestyle="--",
    label=f"Average: {df['NPU_Load'].mean():.2f}%",
)

plt.xlabel("Time (s)")
plt.ylabel("NPU Usage (%)")
plt.title("NPU Usage")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()


plt.savefig(OUTPUT_DIR / "npu_usage_video_zero_copy.png", dpi=300)
plt.close()

print("Resource visualization completed!")
