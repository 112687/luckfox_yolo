# Luckfox 端侧 AI 项目学习与优化规划

## 1. 技术定位

目标岗位：端侧 AI、嵌入式 AI、模型部署与推理优化。

以 C++、Linux 工程开发为基础，以模型部署、量化、NPU 推理、异构计算和系统性能优化为核心，音视频技术作为辅助能力。

## 2. 当前项目状态

- [x] YOLO 人脸检测模型训练与 ONNX 导出
- [x] RKNN INT8 模型转换与板端部署（精度仍待优化）
- [x] RGA 硬件预处理与 DMA 零拷贝
- [x] VI 视频采集与 VENC H.264 硬件编码
- [x] RTSP 实时推流
- [x] AI 检测与视频推流双线程
- [x] RGN 检测框、置信度及 OSD 性能指标
- [x] CPU、NPU、RSS、Peak RSS 资源监控
- [ ] 核心代码独立掌握
- [ ] 完整量化精度评估
- [ ] 系统级推理优化及长期稳定性验证

当前决策：保存现有功能版本，暂停新增功能及 RGN、VENC、RTSP 专项优化，优先复盘项目，再开展量化实验。

## 3. 第一阶段：项目复盘（建议 5～7 天）

### 3.1 整体架构

从 `apps/main.cc` 入手，理解初始化顺序、线程分工、数据流、资源所有权及退出流程。

```mermaid
flowchart TD
    A[VI 视频采集] --> B[RGA 硬件预处理]
    B --> C[RKNN 输入缓冲区]
    C --> D[NPU 推理]
    D --> E[反量化与 NMS]
    E --> F[RGN / OSD]
    A --> G[VENC 硬件编码]
    F --> G
    G --> H[RTSP 推流]
```

上图为简化运行架构，AI 检测与视频编码为并行链路，检测结果用于更新 OSD，并不代表每一帧编码都等待推理完成。

### 3.2 学习安排

| 时间 | 内容 | 验收标准 |
| --- | --- | --- |
| 第1天 | main.cc、模块关系、数据流 | 独立画出架构图，解释初始化及退出顺序 |
| 第2天 | RKNNEngine、Runtime API | 独立实现基础单图推理 |
| 第3天 | Preprocess、Postprocess、FaceDetector | 独立实现 Letterbox、反量化、坐标还原、NMS |
| 第4天 | RGA、DMA-BUF、零拷贝 | 解释内存共享、FD、Cache 同步并实现核心流程 |
| 第5天 | VI、ISP、视频缓冲区 | 理解采集、NV12、Stride、帧获取与释放 |
| 第6天 | VENC、RTSP、RGN、OSD | 解释接口、编码参数和推流流程 |
| 第7天 | 多线程、ResourceMonitor、CMake | 解释线程同步、RAII、资源统计及交叉编译 |

### 3.3 核心知识检查清单

- [ ] PyTorch → ONNX → RKNN 转换流程及张量属性
- [ ] `rknn_init`、`rknn_query`、`rknn_run` 等基础接口
- [ ] `rknn_create_mem`、`rknn_set_io_mem` 与零拷贝推理
- [ ] NHWC/NCHW、UINT8/INT8、Scale、Zero Point
- [ ] YOLO 检测头、DFL、输出解码与 NMS
- [ ] RGA 缩放、色彩转换及 Letterbox
- [ ] DMA-BUF、CMA、mmap、FD、Cache 同步与缓冲区生命周期
- [ ] C++ RAII、异常处理、原子变量、互斥锁及线程退出
- [ ] CPU、NPU、RSS、Peak RSS 指标含义及采样方式

### 3.4 音视频学习边界

| 模块 | 掌握程度 | 学习内容 |
| --- | --- | --- |
| VI | 基本掌握 | Device/Pipe/Channel、帧获取释放、Buffer Count、Depth、超时与丢帧 |
| ISP | 了解 | RAW、曝光、白平衡、降噪、初始化流程 |
| VENC | 基本掌握 | H.264、GOP、码率、CBR/VBR、PTS、绑定与码流释放 |
| RTSP | 基本掌握 | RTSP/RTP/RTCP、TCP/UDP、FFplay 测试 |
| RGN/OSD | 理解实现 | Overlay、像素格式、透明度、检测框与文字绘制 |
| 视频缓冲区与 DMA-BUF | 重点掌握 | 所有权、生命周期、共享内存、同步、生产者消费者 |

暂不深入 ISP 算法、编解码算法实现、RTSP 协议栈实现及 RGN Canvas 专项优化。

## 4. 第二阶段：INT8 量化精度优化（建议 5～7 天）

### 4.1 已有实验基准

此前前 100 张验证图像的测试结果（非完整验证集）：

| 模型 | mAP50 |
| --- | ---: |
| ONNX | 31.921% |
| 原始 INT8 RKNN | 0% |
| 拆分输出 INT8 RKNN | 17.451% |

拆分坐标与置信度输出恢复了部分精度，但量化精度损失尚未彻底解决。

### 4.2 学习与实验任务

- [ ] 理解 FP32、FP16、INT8 及量化、反量化公式
- [ ] 理解对称/非对称量化、Per-Tensor/Per-Channel 量化
- [ ] 复现原始输出与拆分输出的量化实验
- [ ] 分析坐标与置信度张量数值分布及量化误差
- [ ] 检查 ONNX 与 RKNN 前后处理、输入格式及评估流程一致性
- [ ] 对比不同校准数据集的规模、代表性与精度影响
- [ ] 进行逐层误差分析（以工具链支持为准）
- [ ] 研究混合精度量化（先确认 RV1106 和 RKNN SDK 支持情况）
- [ ] 使用完整验证集评估 mAP50、mAP50-95
- [ ] 对比模型大小、推理延迟、FPS、CPU/NPU 占用
- [ ] 整理量化实验报告、脚本与可复现配置

验收标准：能独立解释精度损失原因、设计对照实验，并用实际结果证明优化效果；不预设一定能恢复到 ONNX 精度。

## 5. 第三阶段：AI 系统级性能优化

### 5.1 已有单图性能基准

| 方案 | 总延迟（ms） | FPS |
| --- | ---: | ---: |
| OpenCV 基础方案 | 63.674 | 15.705 |
| RGA 硬件加速 | 46.836 | 21.351 |
| RGA + RKNN 零拷贝 | 44.734 | 22.354 |

以上为此前单图测试记录，不直接与实时视频链路结果混合比较。

### 5.2 后续任务

- [ ] 保存当前实时视频完整功能版本及性能基准
- [ ] 分析 VI 帧持有时间，尝试在 RGA 同步处理完成后提前释放 VI 帧
- [ ] 设计有界缓冲区、最新帧策略与推理流水线
- [ ] 分析 CPU、RGA、NPU 并行调度及同步开销
- [ ] 开展 NPU 算子及推理性能分析（以平台支持为准）
- [ ] 优化内存占用及缓冲区管理
- [ ] 在相同模型、输入、配置和场景下开展优化前后对照实验
- [ ] 记录平均延迟、P95 延迟、FPS、资源占用及丢帧
- [ ] 开展长时间稳定性测试，检查资源泄漏和异常退出

RGN 分段计时、局部更新、Canvas 直接绘制、VENC 与 RTSP 优化暂缓；仅当它们成为端到端性能的关键瓶颈时再处理。

## 6. 第四阶段：技术栈拓展

完成核心复盘与量化实验后，根据实习岗位需求逐步拓展：

- RK3588 平台模型部署及双板协同。
- ONNX Runtime、TensorRT 等推理框架。
- CUDA、GPU 推理、算子性能分析及优化。

不同时展开所有方向，也不以完成全部任务作为投递实习的前提。

## 7. 学习与开发方式

1. 先理解原理、数据流和 SDK 接口。
2. 自己设计实现思路并编写核心代码。
3. 遇到问题先尝试定位，再借助 AI 分析或审查代码。
4. 编译、部署、测试并记录实验结果。
5. 每完成一个独立阶段，更新文档并提交 Git。

核心 AI 模块以独立实现和排错为验收标准；音视频辅助模块以理解流程和正确调用 SDK 为主。时间安排为建议，以实际掌握程度调整。

## 8. 官方源码与学习资料

### 8.1 官方仓库

| 仓库 | 学习内容 | 优先级 |
| --- | --- | --- |
| [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) | YOLO 部署、Runtime、前后处理、零拷贝 | 最高 |
| [RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2) | 模型转换、量化、算子支持、精度分析 | 最高 |
| [Rockchip librga](https://github.com/airockchip/librga) | RGA、DMA-BUF、缩放、色彩转换 | 最高 |
| [Luckfox RKMPI Example](https://github.com/LuckfoxTECH/luckfox_pico_rkmpi_example) | VI、VENC、RTSP、人脸检测、OSD | 高 |
| [Luckfox Pico SDK](https://github.com/LuckfoxTECH/luckfox-pico) | 媒体 API、头文件、官方测试程序 | 中 |
| [Luckfox RKNN Example](https://github.com/LuckfoxTECH/luckfox_pico_rknn_example) | 板端基础推理示例 | 高 |
| [Luckfox 官方 Wiki：RKNN](https://wiki.luckfox.com/Luckfox-Pico-Pro-Max/RKNN/) | RV1106 模型部署教程 | 高 |
| [Linux DMA-BUF 文档](https://docs.kernel.org/driver-api/dma-buf.html) | 缓冲区共享、同步及生命周期 | 高 |
| [Linux procfs 文档](https://docs.kernel.org/filesystems/proc.html) | 进程 CPU、内存统计 | 中 |

### 8.2 本地项目与官方源码对应关系

| 项目模块（同时阅读对应头文件） | 官方参考位置 | 学习重点 |
| --- | --- | --- |
| `apps/main.cc` | RKMPI Example 实时检测示例 | 数据流、初始化、双线程、退出 |
| `src/rknn_engine.cc` | Model Zoo `examples/yolov5/cpp/` | Runtime API、张量属性、内存绑定 |
| `src/preprocess.cc` | librga 示例、Model Zoo `utils/` | RGA、Letterbox、DMA-BUF |
| `src/postprocess.cc` | Model Zoo YOLO 后处理示例 | 反量化、解码、NMS；适配自己的 anchor-free DFL 模型 |
| `src/face_detector.cc` | Model Zoo YOLO 推理示例 | 完整推理流程与 C++ 封装 |
| `src/video_capture.cc` | Luckfox SDK `media/samples/`、RKMPI Example | VI、ISP、帧获取释放 |
| `src/video_encoder.cc` | Luckfox SDK VI/VENC 示例 | H.264、绑定、码流生命周期 |
| `src/rtsp_server.cc` | RKMPI Example RTSP 示例 | 会话、PTS、码流发送 |
| `src/video_overlay.cc` | SDK `media/samples/simple_test/simple_vi_bind_venc_osd.c` | RGN 创建、绑定、位图更新 |
| `src/resource_monitor.cc` | Linux procfs 文档、现有 `scripts/resource_monitor.sh` | CPU、RSS、Peak RSS、`/proc/rknpu/load` |
| `CMakeLists.txt`、`cmake/` | Model Zoo 与 RKMPI Example 构建配置 | 交叉编译、依赖链接 |

### 8.3 获取与定位源码

本地已有 SDK：`~/Luckfox-pico-max/luckfox-pico`，无需重复下载。

```bash
cd ~/Luckfox-pico-max
git clone https://github.com/airockchip/rknn_model_zoo.git
git clone https://github.com/airockchip/rknn-toolkit2.git
git clone https://github.com/airockchip/librga.git
git clone https://github.com/LuckfoxTECH/luckfox_pico_rkmpi_example.git
```

下载前检查是否已有仓库；RKMPI Example 优先选择与板端 Linux 5.10.160 和 SDK 匹配的分支，先用 `git branch -a` 确认分支存在。

```bash
cd ~/Luckfox-pico-max/luckfox-pico/media/samples
find . -name '*.c' -o -name '*.cpp'
```

RKMPI Example 优先查找 `luckfox_pico_rtsp_opencv`、`luckfox_pico_rtsp_opencv_capture`、`luckfox_pico_rtsp_retinaface`、`luckfox_pico_rtsp_retinaface_osd`、`luckfox_pico_rtsp_yolov5` 等示例。具体名称及目录随分支变化，以实际仓库为准。

### 8.4 源码学习方法

- [ ] 阅读官方 API 文档及头文件，理解参数、返回值、资源所有权。
- [ ] 阅读对应官方最小示例并运行。
- [ ] 独立实现核心 AI 模块的最小测试程序。
- [ ] 对照现有项目的 C++ 封装，理解 RAII、异常处理和模块设计。
- [ ] 记录问题、实验结果及优化依据。

注意：官方调用示例不等于底层库完整源码。RKNN Runtime、Rockit 等部分实现可能仅提供预编译库与头文件。官方 YOLO 示例的输出格式也不一定与当前模型一致，不应直接照搬后处理。以上仓库与路径为学习参考，尚未逐一核对本地版本。

**当前下一步：从 `apps/main.cc` 开始复盘整个项目，不再新增功能。**



![alt text](image.png)

