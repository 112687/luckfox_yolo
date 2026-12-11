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



## RGA + RKNN DMA-BUF 零拷贝优化

### 1. 优化背景

完成 RGA 硬件加速后，图像预处理耗时显著降低，但 RGA 与 RKNN 之间仍存在中间图像的数据拷贝。

原有数据传输流程：

```text
原始 BGR 图像
    ↓ memcpy
CMA 输入缓冲区
    ↓ RGA Resize + CvtColor
CMA 中间缓冲区
    ↓ RGA Padding
CMA 输出缓冲区
    ↓ clone
OpenCV Mat
    ↓ memcpy
RKNN 输入缓冲区
    ↓ rknn_run
NPU 推理
```

为了进一步降低 CPU 占用率和内存拷贝开销，采用 DMA-BUF 共享内存机制，使 RGA 直接将预处理结果写入 RKNN 输入张量内存。

### 2. 零拷贝实现原理

通过 RKNN Runtime 申请输入张量内存，获取对应的 DMA-BUF 文件描述符，并使用 RGA 的 `importbuffer_fd()` 接口导入共享内存。

核心接口：

| 接口 | 功能 |
|---|---|
| `rknn_create_mem()` | 申请 RKNN 张量内存 |
| `rknn_set_io_mem()` | 绑定模型输入输出内存 |
| `importbuffer_fd()` | RGA 导入 DMA-BUF |
| `wrapbuffer_handle()` | 封装 RGA 图像缓冲区 |
| `imresize()` | 图像缩放与颜色空间转换 |
| `immakeBorder()` | 图像边缘填充 |
| `rknn_run()` | 执行模型推理 |
| `releasebuffer_handle()` | 释放 RGA 导入句柄 |
| `rknn_destroy_mem()` | 释放 RKNN 张量内存 |

优化后的数据传输流程：

```text
原始 BGR 图像
    ↓ memcpy
CMA 输入缓冲区
    ↓ RGA Resize + CvtColor
CMA 中间缓冲区
    ↓ RGA Padding
RKNN 输入共享缓冲区
    ↓ rknn_run
NPU 推理
```

RGA 与 RKNN 共享同一块输入内存，消除了中间图像的 `clone()` 和 RKNN 输入 `memcpy()` 操作。

### 3. 零拷贝独立验证实验

实验代码位于 `tests/zero_copy/` 目录。

| 测试文件 | 实验内容 | 实验结果 |
|---|---|---|
| `test_import.cc` | RGA 导入 RKNN 输入内存 | 通过 |
| `test_write.cc` | RGA 写入 RKNN 内存及数据一致性验证 | 通过 |
| `test_inference.cc` | 普通拷贝与零拷贝推理结果对比 | 通过 |
| `test_letterbox.cc` | 完整 Letterbox 零拷贝验证 | 通过 |

#### 3.1 RKNN 输入内存验证

模型输入张量信息：

| 属性 | 数值 |
|---|---|
| 输入尺寸 | 1 × 320 × 320 × 3 |
| 数据布局 | NHWC |
| 输入内存大小 | 307200 Bytes |
| Width Stride | 320 |
| 内存偏移 | 0 |

成功获取 RKNN 输入内存的 DMA-BUF 文件描述符，并通过 RGA 导入。

#### 3.2 数据写入一致性验证

分别使用 RGA 将预处理结果写入普通 CMA 缓冲区和 RKNN 输入缓冲区，对两块内存进行逐字节比较。

| 指标 | 结果 |
|---|---:|
| 比较字节数 | 307200 |
| MAE | 0 |
| 最大绝对误差 | 0 |
| 不一致字节数 | 0 |

实验表明，测试条件下 RGA 可以正确写入 RKNN 输入内存。

#### 3.3 NPU 推理一致性验证

对比普通内存拷贝与 DMA-BUF 零拷贝方式的原始 INT8 推理输出，并通过全黑输入进行干扰验证，排除直接读取上一次推理结果的情况。

| 输出张量 | 元素数量 | MAE | 最大误差 | 不一致元素 |
|---|---:|---:|---:|---:|
| Boxes | 8400 | 0 | 0 | 0 |
| Scores | 2100 | 0 | 0 | 0 |

#### 3.4 完整 Letterbox 验证

实现 Resize、CvtColor 和 Padding 操作，并将最终 RGB 图像直接写入 RKNN 输入内存。

普通拷贝与零拷贝方式的两个 INT8 输出张量完全一致，验证了当前测试条件下完整 Letterbox 零拷贝方案的正确性。

### 4. 主工程集成

涉及以下模块：

| 模块 | 改造内容 |
|---|---|
| RKNNEngine | 暴露输入内存接口，增加零拷贝推理接口 |
| RGAPreprocessor | 导入外部 DMA-BUF，直接写入 RKNN 输入内存 |
| FaceDetector | 初始化时绑定共享内存，调用零拷贝检测流程 |
| Postprocess | 使用 LetterboxInfo 传递坐标还原参数 |

新增核心接口：

```cpp
// RKNNEngine
const rknn_tensor_mem *get_input_mem() const;

InferenceTime infer_zero_copy();

// RGAPreprocessor
void bind_output(int fd, uint32_t size);

LetterboxInfo process(const cv::Mat &src);
```

共享内存绑定：

```cpp
const auto *mem = engine_.get_input_mem();

preprocessor_.bind_output(mem->fd, mem->size);
```

零拷贝推理：

```cpp
LetterboxInfo result = preprocessor_.process(image);

InferenceTime inference_time = engine_.infer_zero_copy();
```

共享内存仅在初始化时导入，后续检测过程中重复使用。

### 5. 内存管理与 Cache 一致性

采用 RAII 管理 RKNN 上下文、张量内存、CMA 缓冲区及 RGA 导入句柄。

| 资源 | 所有者 |
|---|---|
| 原始图像 CMA 缓冲区 | RGAPreprocessor |
| 中间图像 CMA 缓冲区 | RGAPreprocessor |
| RKNN 输入输出张量内存 | RKNNEngine |
| RKNN 内存对应的 RGA 导入句柄 | RGAPreprocessor |

通过成员变量声明顺序保证 RGAPreprocessor 先析构，RKNNEngine 后析构，避免共享内存提前释放。

CPU 访问 DMA 内存时，通过 DMA-BUF 同步接口管理 Cache 一致性：

```cpp
dma_sync_device_to_cpu(fd);

// CPU 读取或写入内存

dma_sync_cpu_to_device(fd);
```

RGA 到 RKNN 的数据传递不再经过 CPU 图像读取和复制，使用同步 RGA 操作保证预处理完成后再执行推理。

### 6. 内存拷贝优化

以 1024 × 768 输入图像为例：

| 缓冲区 | RGA 版本 | 零拷贝版本 |
|---|---:|---:|
| 原始 BGR 图像 | 2304 KiB | 2304 KiB |
| 中间 RGB 图像 | 225 KiB | 225 KiB |
| 独立 RGB 输出 | 300 KiB | 0 KiB |
| RGA 自有缓冲区合计 | 2829 KiB | 2529 KiB |

优化结果：

- 减少 300 KiB 独立 CMA 输出缓冲区。
- RGA 自有缓冲区分配大小降低约 10.60%。
- 每帧减少两次 300 KiB 的应用层图像拷贝。
- 每帧减少约 600 KiB 的逻辑数据复制量。

上述数据不包含 RKNN 内部内存和驱动侧额外分配。

### 7. Benchmark 性能测试

#### 7.1 测试环境

| 项目 | 配置 |
|---|---|
| 硬件平台 | Luckfox Pico Max |
| SoC | Rockchip RV1106 |
| 检测模型 | YOLOv5nu Face |
| 推理框架 | RKNN Runtime |
| 量化精度 | INT8 |
| 模型输入 | 320 × 320 |
| 测试图像 | 1024 × 768 |
| 预热次数 | 50 次/轮 |
| 正式测试次数 | 200 次/轮 |
| 独立测试轮数 | 3 |
| 置信度阈值 | 0.25 |
| NMS IoU 阈值 | 0.45 |

#### 7.2 零拷贝测试结果

| 指标 | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| Preprocess (ms) | 7.688 | 7.268 | 7.288 |
| Input Copy (ms) | 0.000 | 0.000 | 0.000 |
| Inference (ms) | 37.074 | 36.832 | 36.799 |
| Dequantize (ms) | 0.282 | 0.302 | 0.309 |
| Postprocess (ms) | 0.111 | 0.095 | 0.115 |
| Mean (ms) | 45.168 | 44.510 | 44.524 |
| Min (ms) | 43.129 | 42.724 | 43.128 |
| Max (ms) | 53.222 | 49.843 | 53.297 |
| P95 (ms) | 48.756 | 46.797 | 46.862 |
| FPS | 22.140 | 22.467 | 22.460 |

最终测试结果：

```text
========== Final Benchmark ==========
Rounds: 3
Mean: 44.734 ms
Std: 0.376 ms
FPS: 22.354
```

#### 7.3 各阶段性能对比

| 指标 | OpenCV 基线 | RGA 加速 | RGA + Zero Copy |
|---|---:|---:|---:|
| Preprocess (ms) | 26.320 | 8.718 | 7.415 |
| Input Copy (ms) | 0.560 | 0.543 | 0.000 |
| Inference (ms) | 36.457 | 37.190 | 36.902 |
| Dequantize (ms) | 0.224 | 0.268 | 0.298 |
| Postprocess (ms) | 0.090 | 0.100 | 0.107 |
| Total (ms) | 63.674 | 46.836 | 44.734 |
| Std (ms) | 2.305 | 0.561 | 0.376 |
| FPS | 15.705 | 21.351 | 22.354 |

相比 RGA 加速版本：

- 端到端检测延迟降低 4.49%。
- FPS 提升 4.70%。
- 应用层 RKNN 输入拷贝耗时降至 0。

相比 OpenCV 基线版本：

- 图像预处理耗时降低 71.83%。
- 端到端检测延迟降低 29.74%。
- FPS 提升 42.34%。
- 整体检测加速比约为 1.42 倍。

### 8. Resource Profiling

复用资源监控脚本，对检测进程的 CPU 使用率、RSS 内存占用及 NPU 使用率进行采样分析。

#### 8.1 零拷贝资源监控结果

```text
========== Resource Profiling ==========
采样次数: 33
采样时长: 33 s
平均CPU使用率: 12.94%
最高采样CPU使用率: 25.00%
平均RSS: 5.47 MiB
峰值RSS: 8.14 MiB
平均NPU使用率: 77.03%
最高采样NPU使用率: 82.00%
```

#### 8.2 CPU 使用率

![CPU Usage](results/profiling/cpu_usage_zero_copy.png)

#### 8.3 内存占用

![Memory Usage](results/profiling/memory_usage_zero_copy.png)

#### 8.4 NPU 使用率

![NPU Usage](results/profiling/npu_usage_zero_copy.png)

#### 8.5 资源占用对比

| 指标 | OpenCV 基线 | RGA 加速 | RGA + Zero Copy |
|---|---:|---:|---:|
| 平均 CPU 使用率 | 36.40% | 17.03% | 12.94% |
| 最高采样 CPU 使用率 | 46.00% | 27.00% | 25.00% |
| 平均 RSS | 5.94 MiB | 5.75 MiB | 5.47 MiB |
| 峰值 RSS (HWM) | 8.04 MiB | 8.13 MiB | 8.14 MiB |
| 平均 NPU 使用率 | 54.57% | 72.26% | 77.03% |
| 最高采样 NPU 使用率 | 57.00% | 78.00% | 82.00% |

相比 RGA 加速版本，平均 CPU 使用率降低 24.02%，平均 NPU 使用率相对提升 6.60%。

相比 OpenCV 基线版本，平均 CPU 使用率降低 64.45%，平均 NPU 使用率由 54.57% 提升至 77.03%，增加 22.46 个百分点。

### 9. 检测结果一致性验证

使用相同的测试图像、RKNN 模型和检测阈值，对 RGA 加速版本与零拷贝版本进行对比。

两个版本均输出 7 个检测框，日志中显示的检测框坐标和置信度完全一致。

结合独立实验中的 INT8 输出张量逐元素比较结果，验证了零拷贝方案在当前测试图像上的正确性。

### 10. 性能瓶颈分析

| 阶段 | 平均耗时 | 耗时占比 |
|---|---:|---:|
| Preprocess | 7.415 ms | 16.58% |
| Input Copy | 0.000 ms | 0.00% |
| Inference | 36.902 ms | 82.49% |
| Dequantize | 0.298 ms | 0.67% |
| Postprocess | 0.107 ms | 0.24% |

经过 RGA 硬件加速和 DMA-BUF 零拷贝优化，主要性能瓶颈已经转移至 RKNN 推理阶段。

后续优化方向包括实时视频采集、异步流水线、双缓冲机制、模型算子性能分析及模型结构优化。

### 11. 实验限制

- Benchmark 使用固定图像，不包含视频采集、图像解码、绘制和编码耗时。
- Inference 耗时为 `rknn_run()` 的实际调用耗时，不等同于纯 NPU 硬件执行时间。
- RSS 无法完整反映 CMA、DMA-BUF 和驱动侧内存占用。
- NPU 使用率为驱动提供的全局采样数据。
- 不同版本的 Cache 同步策略存在差异。
- 零拷贝仅针对 RGA 与 RKNN 之间的应用层数据传递，不代表整个检测流程完全无拷贝。
- 当前一致性验证基于固定测试图像，尚未完成整个验证集的精度评估。

### 12. 优化进度

- [x] ONNX 模型导出
- [x] RKNN INT8 量化部署
- [x] 量化误差分析与输出节点拆分
- [x] C++ 推理引擎封装
- [x] Baseline Benchmark
- [x] Resource Profiling
- [x] RGA Resize 硬件加速
- [x] RGA CvtColor 硬件加速
- [x] RGA Padding 硬件加速
- [x] Resize + CvtColor 融合
- [x] RGA Letterbox 工程集成
- [x] DMA-BUF 共享内存验证
- [x] RGA + RKNN 零拷贝验证
- [x] 零拷贝主工程集成
- [x] 零拷贝 Benchmark
- [x] 零拷贝 Resource Profiling
- [ ] 实时视频采集与检测
- [ ] 多线程异步流水线
- [ ] 双缓冲机制
- [ ] 模型算子性能分析
- [ ] 量化精度进一步优化
- [ ] 模型轻量化评估




## VI + RGA + RKNN 联合零拷贝优化

### 优化方案

基于 Rockchip MPI VI 实现 SC3336 MIPI 摄像头实时视频采集，采用 DMA-BUF 共享机制，将摄像头输出的 NV12 视频帧直接导入 RGA。

利用 RGA 完成 Resize、CSC 色彩空间转换及 Letterbox 填充，并将预处理结果直接写入 RKNN 输入缓冲区，消除应用层图像数据复制，实现 VI、RGA 与 NPU 之间的零拷贝数据传递。

### 测试环境

- 硬件平台：Luckfox Pico Max（RV1106）
- 摄像头：SC3336
- 视频分辨率：1280 × 720
- 视频格式：NV12
- 模型输入：320 × 320 RGB888
- 模型精度：INT8
- 预热次数：50
- 测试次数：200 × 3轮
- 资源采样间隔：1 s

### 正确性验证

使用同一视频帧分别执行普通复制推理与零拷贝推理，对比模型输出结果。

| 输出 | 元素数量 | MAE | 最大误差 | 不一致元素 |
|---|---:|---:|---:|---:|
| Boxes | 8400 | 0 | 0 | 0 |
| Scores | 2100 | 0 | 0 | 0 |

两种推理路径输出完全一致，验证了联合零拷贝数据传递的正确性。

### 性能测试

| 指标 | RGA + RKNN 零拷贝 | VI + RGA + RKNN 零拷贝 |
|---|---:|---:|
| 采集等待（ms） | — | 0.067 |
| 预处理（ms） | 7.415 | 2.296 |
| 输入复制（ms） | 0 | 0 |
| NPU 推理（ms） | 36.902 | 32.735 |
| 反量化（ms） | 0.298 | 0.245 |
| 后处理（ms） | 0.107 | 0.076 |
| 平均总耗时（ms） | 44.734 | 35.433 |
| FPS | 22.354 | 28.216 |

### 资源占用测试

| 指标 | RGA + RKNN 零拷贝 | VI + RGA + RKNN 零拷贝 |
|---|---:|---:|
| 平均 CPU 使用率 | 12.94% | 9.08% |
| 峰值 CPU 使用率 | 25% | 27% |
| 平均 RSS | 5.47 MiB | 6.63 MiB |
| 峰值 RSS | 8.14 MiB | 10.83 MiB |
| 平均 NPU 使用率 | 77.03% | 79.88% |
| 峰值 NPU 使用率 | 82% | 91% |

![CPU Usage](results/profiling/cpu_usage_video_zero_copy.png)

![Memory Usage](results/profiling/memory_usage_video_zero_copy.png)

![NPU Usage](results/profiling/npu_usage_video_zero_copy.png)

### 优化总结

联合零拷贝方案实现了摄像头实时采集、RGA 硬件预处理及 NPU 推理的完整检测链路。

相比初始 OpenCV 基线，检测吞吐率由 15.705 FPS 提升至 28.216 FPS，平均 CPU 使用率由 36.40% 降至 9.08%，平均 NPU 使用率由 54.57% 提升至 79.88%。

由于静态图像与实时视频测试的输入内容和测量范围不同，上述数据作为阶段性性能对比，不将全部性能差异归因于零拷贝优化。

当前主要性能瓶颈为 NPU 推理，后续将进行正式工程集成、视频硬件编码、RTSP 推流及异步流水线优化。


## AI 人脸检测与 RTSP 双线程并行

### 功能实现

- 基于 `std::thread` 实现 AI 检测与 RTSP 视频推流并行运行。
- VI 通道同时支持主动取帧与 VENC 自动绑定。
- AI 检测线程采用 VI → RGA → RKNN 联合零拷贝方案。
- 视频推流采用 VI → VENC → RTSP 硬件编码链路。
- 使用 `std::atomic` 管理线程运行状态，使用 `std::mutex` 保证日志输出互斥。
- 实时统计检测帧率、推流帧率、各阶段耗时及编码码率。

### 性能测试

测试环境：Luckfox Pico Max（RV1106），视频分辨率 1280×720，模型输入尺寸 320×320，INT8 量化，H.264 编码。

| 性能指标 | 单独 AI 检测 | AI + RTSP 双线程 |
|---|---:|---:|
| 视频推流帧率 | — | 30.00 FPS |
| AI 检测帧率 | 20.00 FPS | 15.00 FPS |
| 视频取帧耗时 | 14.08 ms | 29.68 ms |
| RGA 预处理耗时 | 2.32 ms | 2.56 ms |
| 输入数据拷贝耗时 | 0 ms | 0 ms |
| NPU 推理耗时 | 32.97 ms | 33.88 ms |
| 反量化耗时 | 0.24 ms | 0.25 ms |
| 后处理耗时 | 0.07 ms | 0.08 ms |
| 检测总耗时 | 35.63 ms | 36.79 ms |
| 码流获取失败次数 | — | 0 |

### 测试结论

AI 检测与视频推流能够并行运行，视频推流帧率稳定在约 30 FPS，AI 检测帧率约为 15 FPS，联合零拷贝链路正常工作。

双线程运行后，NPU 推理耗时仅小幅增加，AI 检测帧率下降主要与 VI 取帧等待时间增加有关。

### 待优化内容

- 优化 VI 缓冲区数量及队列深度。
- 优化 VI 视频帧生命周期，减少缓冲区占用时间。
- 实现 RGN 动态人脸检测框叠加。
- 实现 OSD 实时性能指标显示。
- 实现 C++ 系统资源监控模块。
- 开展综合性能与长时间稳定性测试。


## 实时视频检测系统集成

### 已完成功能

- VI 摄像头实时视频采集
- RGA 硬件图像预处理
- DMA Buffer 与 RKNN 输入零拷贝
- RKNN INT8 人脸检测推理
- VENC H.264 硬件编码
- RTSP 实时视频推流
- AI 检测与视频推流双线程并行处理
- RGN 动态人脸检测框及置信度显示
- OSD 实时性能指标显示
- CPU、NPU、RSS、Peak RSS 资源监控
- RAII 资源管理及信号控制退出

### 资源监控实现

| 指标 | 数据来源 |
|---|---|
| CPU | `/proc/self/stat` |
| NPU | `/proc/rknpu/load` |
| RSS | `/proc/self/status` |
| Peak RSS | `/proc/self/status` |

### 当前实现

采用固定尺寸的 1280×720 RGN Overlay 画布，通过 OpenCV 绘制文字及检测框，使用 `RK_MPI_RGN_SetBitMap()` 更新叠加内容。

### 后续优化方向

- RGN 分段性能分析
- RGN 局部区域更新
- RGN Canvas 直接绘制
- VI 视频帧提前释放
- 视频采集与 NPU 推理流水线优化
- INT8 量化精度优化
- 长时间运行稳定性测试