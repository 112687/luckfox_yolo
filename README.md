## 项目目录结构

```text
luckfox_yolo/
├── apps/           # 应用程序入口
│   └── main.cc
├── src/            # 功能模块实现
├── include/        # 功能模块头文件
├── scripts/        # 模型导出、转换、量化脚本
├── models/         # PT、ONNX、RKNN 模型
├── datasets/       # 量化数据集
├── cmake/          # 交叉编译工具链
├── config/         # 项目配置文件
├── third_party/    # 第三方库
├── tests/          # 功能测试代码
├── .gitignore
├── CMakeLists.txt
└── README.md
```
## 性能基线（Baseline）

### 测试环境

| 测试项目 | 配置 |
| --- | --- |
| 硬件平台 | Luckfox Pico Max（RV1106） |
| 模型 | YOLOv5nu |
| 推理框架 | RKNN Runtime |
| 输入尺寸 | 320 × 320 |
| 量化精度 | INT8 |
| Batch Size | 1 |
| 编程语言 | C++17 |
| 预热次数 | 50 次/轮 |
| 测试次数 | 200 次/轮 |
| 重复轮数 | 3 |

### 各阶段平均耗时

| 阶段 | 平均耗时 | 耗时占比 |
| --- | ---: | ---: |
| 图像预处理 | 26.320 ms | 41.34% |
| 输入拷贝 | 0.560 ms | 0.88% |
| NPU 推理 | 36.457 ms | 57.26% |
| 输出反量化 | 0.224 ms | 0.35% |
| 后处理 | 0.090 ms | 0.14% |

### 三轮基准测试

| 轮次 | Mean (ms) | Min (ms) | Max (ms) | P95 (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round 1 | 62.402 | 60.285 | 82.136 | 64.985 | 16.025 |
| Round 2 | 66.334 | 60.419 | 114.877 | 81.797 | 15.075 |
| Round 3 | 62.285 | 60.146 | 86.234 | 64.872 | 16.055 |

### 综合性能

| 性能指标 | 测试结果 |
| --- | ---: |
| 平均检测延迟 | 63.674 ms |
| 轮间标准差 | 2.305 ms |
| 平均 FPS | 15.705 |
| CPU 使用率 | 待测试 |
| 内存占用 | 待测试 |
| NPU 使用率 | 待测试 |

### 性能瓶颈

- NPU 推理占总耗时的 57.26%。
- 图像预处理占总耗时的 41.34%。
- 优先优化图像预处理及模型推理性能。

> 测试采用固定图片，耗时不包含模型初始化、
> 图像解码、检测框绘制及结果保存。


## ## Resource Profiling（资源性能分析）

### 1. 自动化资源监控

通过 Shell 脚本实现板端资源自动采集，
使用 Python 完成数据统计与可视化分析。

- CPU：通过 `/proc/PID/stat` 获取累计 CPU 时间。
- RSS：通过 `/proc/PID/status` 获取当前驻留内存。
- HWM：通过 `/proc/PID/status` 获取历史峰值驻留内存。
- NPU：通过 `/proc/rknpu/load` 获取设备使用率。
- 采样间隔：约 1 s。
- CLK_TCK：100（通过 sysconf 实测获取）。

相关脚本：

- `scripts/resource_monitor.sh`
- `scripts/analyze_resource.py`

### 2. 资源占用测试结果

测试平台：Luckfox Pico Max（RV1106）

| 指标 | 测试结果 |
|---|---:|
| 采样次数 | 46 |
| 采样时间跨度 | 48 s |
| 平均 CPU 使用率 | 36.40% |
| 最高采样 CPU 使用率 | 46.00% |
| 平均 RSS | 5.94 MiB |
| 峰值 RSS（HWM） | 8.04 MiB |
| 平均 NPU 使用率 | 54.57% |
| 最高采样 NPU 使用率 | 57.00% |

### 3. 资源占用可视化

#### CPU 使用率

![CPU Usage](results/profiling/cpu_usage.png)

#### 内存占用

![Memory Usage](results/profiling/memory_usage.png)

#### NPU 使用率

![NPU Usage](results/profiling/npu_usage.png)

### 4. 性能瓶颈分析

结合此前的 Benchmark 测试结果：

| 模块 | 平均耗时 | 耗时占比 |
|---|---:|---:|
| 图像预处理 | 26.320 ms | 41.34% |
| 输入数据拷贝 | 0.560 ms | 0.88% |
| 模型推理调用 | 36.457 ms | 57.26% |
| 输出反量化 | 0.224 ms | 0.35% |
| 后处理 | 0.090 ms | 0.14% |
| 完整检测流程 | 63.674 ms | 100% |

图像预处理和模型推理调用合计占总耗时约 98.6%，
是当前主要的性能优化对象。

当前采用串行推理架构，CPU 预处理期间 NPU
可能处于空闲状态，存在进一步提升吞吐量的空间。

测试限制：

- 资源采样包含初始化、预热和正式推理阶段。
- 整数秒时间戳影响区间 CPU 使用率的计算精度。
- RSS 不包含全部 NPU 驱动及 DMA 内存开销。
- NPU 使用率为设备整体负载。
- Benchmark 不包含图像读取、绘制及保存耗时。

### 5. 后续优化计划

- [ ] 图像预处理硬件加速
- [ ] 图像缓冲区复用
- [ ] 内存拷贝与零拷贝优化
- [ ] 多线程流水线设计
- [ ] INT8 量化精度进一步优化
- [ ] 模型轻量化可行性评估
- [ ] 优化前后性能对比







## RGA 硬件加速与预处理性能优化

### 1. 优化背景

基线版本采用 OpenCV 在 CPU 上完成 Resize、Padding 和 BGR2RGB 操作。通过性能分析发现，图像预处理平均耗时为 26.320 ms，占端到端推理总耗时的 41.34%，是系统主要性能瓶颈之一。

为降低 CPU 计算开销、缩短预处理延迟并提高 NPU 利用率，引入 RV1106 平台的 RGA（Raster Graphic Acceleration）硬件加速模块。

### 2. 优化方案

- **RGA 硬件加速**：使用 RGA 替代 OpenCV 执行图像缩放、颜色空间转换和边界填充。
- **算子融合**：通过 `imresize()` 同时完成 Resize 和 BGR2RGB，将三次 RGA API 调用减少至两次。
- **DMA 缓冲区复用**：基于 CMA 分配 DMA-BUF 内存，避免每次推理重复申请内存和导入 RGA 句柄。
- **RAII 资源管理**：封装 `RGAPreprocessor` 类，实现 DMA 内存及 RGA 句柄的自动释放。
- **Cache 一致性管理**：通过 DMA-BUF 同步接口管理 CPU 与硬件之间的内存访问。
- **模块化集成**：保持 `LetterboxResult` 接口不变，将 RGA 预处理接入 `FaceDetector`，保留 OpenCV 实现作为基线对照。

### 3. 预处理执行流程

```text
原始 BGR 图像
      │
      ▼
CMA DMA-BUF 输入缓冲区
      │
      ▼
RGA Resize + BGR2RGB
      │
      ▼
RGA Padding
      │
      ▼
RGB DMA-BUF 输出缓冲区
      │
      ▼
cv::Mat Clone
      │
      ▼
RKNN Input Memory
      │
      ▼
NPU Inference
      │
      ▼
Dequantize + Postprocess
```

### 4. RGA 算子性能测试

测试平台：Luckfox Pico Max（RV1106）

测试条件：预热 50 次，正式测试 200 次，重复 3 轮。

| 算子 | OpenCV（ms） | RGA（ms） | RGA Full（ms） | Full 加速比 |
| --- | ---: | ---: | ---: | ---: |
| Resize | 22.179 | 1.673 | 6.751 | 3.29× |
| CvtColor | 0.861 | 0.410 | 1.350 | 0.64× |
| Padding | 0.463 | 0.614 | 1.492 | 0.31× |

其中：

- RGA：仅统计 RGA 算子调用耗时。
- RGA Full：包含输入内存拷贝、DMA 同步及 RGA 算子调用耗时，不包含实际输出数据读取和后续 NPU 输入拷贝。

实验结果表明，Resize 是最适合使用 RGA 加速的操作。对于计算量较小的 CvtColor 和 Padding，数据拷贝与硬件调用开销可能抵消硬件加速收益。

### 5. Letterbox 优化方案对比

| 预处理方案 | 算子耗时（ms） | Full 耗时（ms） | Full 加速比 |
| --- | ---: | ---: | ---: |
| OpenCV Letterbox | 23.604 | 23.604 | 1.00× |
| RGA 串行 Letterbox | 2.753 | 8.502 | 2.78× |
| RGA 融合 Letterbox | 2.247 | 7.693 | 3.07× |
| RGA + CPU 混合 Letterbox | 2.363 | 7.087 | 3.33× |

相比 RGA 串行方案，融合方案具有以下优势：

| 指标 | 串行方案 | 融合方案 | 优化幅度 |
| --- | ---: | ---: | ---: |
| RGA API 调用次数 | 3 | 2 | ↓ 33.33% |
| DMA 缓冲区数量 | 4 | 3 | ↓ 25.00% |
| CMA 缓冲区大小 | 3129 KiB | 2829 KiB | ↓ 9.59% |
| 算子耗时 | 2.753 ms | 2.247 ms | ↓ 18.38% |
| Full 耗时 | 8.502 ms | 7.693 ms | ↓ 9.52% |

虽然混合方案在当前独立实验中具有更低的完整预处理延迟，但考虑到后续 RGA 与 RKNN 之间的 DMA-BUF 共享及零拷贝优化，最终选择纯 RGA 融合方案进行工程集成。

### 6. 端到端性能测试

#### 6.1 测试环境

| 项目 | 配置 |
| --- | --- |
| 硬件平台 | Luckfox Pico Max |
| SoC | RV1106 |
| 模型 | YOLOv5nu Face Detection |
| 推理框架 | RKNN Runtime |
| 模型精度 | INT8 |
| 输入图像尺寸 | 1024 × 768 |
| 模型输入尺寸 | 320 × 320 |
| Batch Size | 1 |
| 预热次数 | 50 |
| 测试次数 | 200 |
| 重复轮数 | 3 |

#### 6.2 RGA Benchmark

| Round | Mean（ms） | Min（ms） | Max（ms） | P95（ms） | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round 1 | 47.484 | 45.017 | 54.324 | 52.230 | 21.060 |
| Round 2 | 46.536 | 44.533 | 49.549 | 48.481 | 21.489 |
| Round 3 | 46.489 | 44.386 | 49.273 | 48.446 | 21.510 |

最终测试结果：

```text
========== Final Benchmark ==========
Rounds: 3
Mean: 46.836 ms
Std: 0.561 ms
FPS: 21.351
```

#### 6.3 优化前后性能对比

| Stage | OpenCV Baseline（ms） | RGA Optimized（ms） | Change |
| --- | ---: | ---: | ---: |
| Preprocess | 26.320 | 8.718 | ↓ 66.88% |
| Input Copy | 0.560 | 0.543 | ↓ 3.04% |
| Inference | 36.457 | 37.190 | ↑ 2.01% |
| Dequantize | 0.224 | 0.268 | ↑ 19.64% |
| Postprocess | 0.090 | 0.100 | ↑ 11.11% |
| **Total Latency** | **63.674** | **46.836** | **↓ 26.44%** |
| Std | 2.305 | 0.561 | ↓ 75.66% |
| **FPS** | **15.705** | **21.351** | **↑ 35.95%** |

通过 RGA 硬件加速，预处理阶段实现约 3.02 倍加速，端到端推理流程实现约 1.36 倍加速。

上述延迟统计不包含模型初始化、图像读取、检测框绘制及结果图片保存。

### 7. Resource Profiling

使用 `resource_monitor.sh` 采集开发板运行期间的 CPU、RSS 内存及 NPU 利用率，通过 `analyze_resource.py` 完成数据分析和可视化。

#### 7.1 资源占用对比

| Metric | OpenCV Baseline | RGA Optimized | Change |
| --- | ---: | ---: | ---: |
| Average CPU Usage | 36.40% | 17.03% | ↓ 53.21% |
| Peak Sampled CPU Usage | 46.00% | 27.00% | ↓ 41.30% |
| Average RSS | 5.94 MiB | 5.75 MiB | ↓ 3.20% |
| Peak RSS | 8.04 MiB | 8.13 MiB | ↑ 1.12% |
| Average NPU Usage | 54.57% | 72.26% | ↑ 32.42% |
| Peak Sampled NPU Usage | 57.00% | 78.00% | ↑ 36.84% |
| Sampling Duration | 48 s | 35 s | ↓ 27.08% |

#### 7.2 CPU Usage

![RGA CPU Usage](results/profiling/cpu_usage_rga.png)

RGA 将部分图像预处理任务从 CPU 转移至专用硬件，平均 CPU 占用率由 36.40% 降低至 17.03%，下降 19.37 个百分点。

#### 7.3 Memory Usage

![RGA Memory Usage](results/profiling/memory_usage_rga.png)

优化后进程峰值 RSS 为 8.13 MiB，较基线版本增加 0.09 MiB。

当前 RGA 预处理模块使用三个 CMA 缓冲区：

| Buffer | Shape | Size |
| --- | --- | ---: |
| Source BGR Buffer | 1024 × 768 × 3 | 2304 KiB |
| Resized RGB Buffer | 320 × 240 × 3 | 225 KiB |
| Output RGB Buffer | 320 × 320 × 3 | 300 KiB |
| **Total** | | **2829 KiB** |

CMA 缓冲区有效数据大小约为 2.76 MiB。由于 RSS 无法完整反映 DMA-BUF、驱动及硬件侧内存开销，因此需要单独统计 CMA 内存，不能仅根据 RSS 判断整体内存成本。

#### 7.4 NPU Usage

![RGA NPU Usage](results/profiling/npu_usage_rga.png)

平均 NPU 利用率由 54.57% 提升至 72.26%，增加 17.69 个百分点。

预处理延迟降低后，NPU 等待输入数据的时间减少，单位时间内能够处理更多推理任务，从而提高 NPU 利用率。

该结果体现的是系统整体硬件利用效率的提升，而非模型本身推理速度的提升。

#### 7.5 单帧 CPU 开销

根据平均 CPU 占用率和 FPS 估算单帧 CPU 开销：

$$
T_{CPU} \approx \frac{U_{CPU}/100}{FPS}\times1000
$$

其中，CPU 使用率以百分数数值表示，单帧 CPU 耗时单位为 ms。

| Metric | OpenCV Baseline | RGA Optimized |
| --- | ---: | ---: |
| Average CPU Usage | 36.40% | 17.03% |
| FPS | 15.705 | 21.351 |
| Estimated CPU Time per Frame | 23.18 ms | 7.98 ms |

估算单帧 CPU 开销降低约 65.6%。

该指标基于资源监控和 Benchmark 的平均值计算，并非直接测量的单帧 CPU 时间。

### 8. 检测结果验证

| Metric | OpenCV Baseline | RGA Optimized |
| --- | ---: | ---: |
| Detection Boxes | 6 | 7 |
| Maximum Confidence | 0.621 | 0.720 |

RGA 与 OpenCV Letterbox 输出的像素差异：

| Metric | Value |
| --- | ---: |
| Pixel MAE | 2.03853 |
| Pixel Max Error | 77 |

由于 RGA 与 OpenCV 的缩放插值实现存在差异，预处理结果并非完全一致，导致 INT8 模型输出的检测框位置及置信度发生变化。

通过单张图像验证，RGA 预处理后的检测流程正常，未出现明显的坐标还原异常，但存在疑似重复检测框。

当前尚未完成验证集上的 Precision、Recall 和 mAP 对比，因此不能认定 RGA 优化前后的检测精度完全一致。

### 9. 性能瓶颈分析

| Stage | OpenCV Baseline | RGA Optimized |
| --- | ---: | ---: |
| Preprocess | 41.34% | 18.61% |
| Inference | 57.26% | 79.40% |
| Others | 1.40% | 1.99% |

RGA 优化后，系统主要性能瓶颈由图像预处理与模型推理两个环节，转变为以模型推理为主。

当前预处理流程仍然存在以下数据拷贝：

```text
CPU Image → RGA Input DMA-BUF
RGA Output DMA-BUF → cv::Mat Clone
cv::Mat → RKNN Input Memory
```

后续可通过 DMA-BUF 共享、零拷贝及多线程流水线进一步减少内存访问开销，提高系统吞吐量。

### 10. 优化总结

- 预处理延迟：26.320 ms → 8.718 ms，降低 66.88%。
- 端到端延迟：63.674 ms → 46.836 ms，降低 26.44%。
- 推理吞吐量：15.705 FPS → 21.351 FPS，提升 35.95%。
- 平均 CPU 占用率：36.40% → 17.03%，降低 53.21%。
- 平均 NPU 利用率：54.57% → 72.26%，提升 32.42%。
- 完成 RGA 硬件加速、算子融合、DMA 缓冲区复用及 RAII 资源管理。

当前结果基于固定图像 Benchmark 和单次资源监控实验，不代表所有输入场景下的性能表现。

### 11. Optimization Roadmap

- [x] ONNX 模型导出
- [x] RKNN INT8 量化
- [x] 量化精度分析与输出拆分优化
- [x] C++ 推理引擎封装
- [x] ARM Linux 交叉编译与部署
- [x] Baseline Benchmark
- [x] CPU / Memory / NPU Resource Profiling
- [x] RGA Resize 硬件加速
- [x] RGA CvtColor 硬件加速
- [x] RGA Padding 硬件加速
- [x] RGA 算子融合
- [x] DMA 缓冲区复用
- [x] RAII 资源管理
- [x] RGA 工程集成
- [x] RGA Benchmark
- [x] RGA Resource Profiling
- [ ] RGA 检测精度一致性验证
- [ ] RGA + RKNN Zero-Copy
- [ ] 多线程流水线优化
- [ ] 模型推理性能优化
- [ ] 实时视频流人脸检测
