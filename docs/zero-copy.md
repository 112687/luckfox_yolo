[返回项目首页](../README.md) · 以下为阶段实验记录，计划与结论以当时的测试条件为准。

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

![CPU Usage](../results/profiling/cpu_usage_zero_copy.png)

#### 8.3 内存占用

![Memory Usage](../results/profiling/memory_usage_zero_copy.png)

#### 8.4 NPU 使用率

![NPU Usage](../results/profiling/npu_usage_zero_copy.png)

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
