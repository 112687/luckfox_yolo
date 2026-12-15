# Luckfox Pico Max 实时人脸检测与 RTSP 推流

在 RV1106 上运行 YOLOv5nu 人脸检测。摄像头采集 1280×720 视频，RGA 完成缩放和颜色转换，NPU 执行 INT8 推理。程序通过 RGN 叠加人脸框和性能信息，再用 VENC 编码为 H.264，供 VLC 等客户端播放。

[快速开始](#快速开始) · [数据流](#数据流) · [性能与精度](#性能与精度) · [实验记录](#实验记录)

## 最终优化效果

在 RV1106 上同时运行人脸检测和 720p RTSP 推流，**AI 检测帧率从 15 FPS 提升到约 30 FPS，推流保持约 30 FPS**。

| 指标 | 早期双线程基线 | 最新板端短测 | 变化 |
| --- | ---: | ---: | ---: |
| AI 检测帧率 | 15.00 FPS | 29.996 FPS | 约翻倍 |
| RTSP 推流帧率 | 30.00 FPS | 30.004 FPS | 基本持平 |
| 单帧检测处理耗时 | 36.79 ms | 21.160 ms | 降低 42.5% |
| NPU 推理耗时 | 33.88 ms | 17.690 ms | 降低 47.8% |

单帧检测处理耗时包含预处理、推理及后处理，另计取帧和画面叠加。最新日志覆盖约 30 秒，长期稳定性待验证。[查看分阶段耗时与 Canvas 重绘数据](docs/streaming.md#canvas-test)

## 快速开始

### 1. 交叉编译

在 Linux 主机上准备 CMake 3.15 或更高版本及 Luckfox SDK。将 [工具链文件](cmake/rv1106.toolchain.cmake) 中的 `TOOLCHAIN_DIR` 改为本机 SDK 下的 `arm-rockchip830-linux-uclibcgnueabihf` 目录。项目使用 C++17，依赖目录见 [CMakeLists.txt](CMakeLists.txt)。

在仓库根目录执行以下命令。

```bash
cmake -S . -B build-rv1106 -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/rv1106.toolchain.cmake"
cmake --build build-rv1106 --target luckfox_yolo -j2
```

### 2. 部署到开发板

确认开发板已接入摄像头，存在 `/oem/usr/share/iqfiles`，且系统能加载与固件兼容的 RKNN Runtime、RGA、Rockit、AIQ 和 OpenCV 运行库。以下示例假设开发板已启用 SSH，且允许 root 登录。请替换示例 IP。

```bash
BOARD_IP=172.32.0.93
scp build-rv1106/luckfox_yolo models/yolov5_face_raw_reg_mmse.rknn root@"$BOARD_IP":/tmp/
ssh root@"$BOARD_IP"
```

在开发板终端运行，按 Ctrl+C 退出。

```bash
cd /tmp
chmod +x luckfox_yolo
./luckfox_yolo ./yolov5_face_raw_reg_mmse.rknn
```

当前 [主程序](apps/main.cc) 默认使用 `models/yolov5_face_raw_reg_mmse.rknn`。示例将模型和程序放在同一目录，因此显式传入模型路径。部署前请确认本地已有该模型文件。

### 3. 查看视频

在 VLC 中选择“打开网络串流”，输入 `rtsp://<开发板实际IP>:554/live/0`。程序日志中的 IP 是固定值，请根据开发板实际地址替换。

## 数据流

```mermaid
flowchart LR
    VI[VI 视频采集] -->|NV12 帧的 DMA-BUF| RGA[RGA 缩放与 Letterbox]
    RGA -->|写入 RKNN 输入内存| NPU[NPU 推理]
    NPU -->|回归分布与分数| CPU[CPU 筛选、按需解码和 NMS]
    CPU --> RGN[RGN 检测框与统计信息]
    VI -->|通道绑定| VENC[VENC 编码]
    RGN -->|叠加| VENC
    VENC -->|H.264| RTSP[RTSP 推流]
```

- **输入零拷贝**。RGA 导入 VI 帧的 DMA-BUF，将预处理结果写入已绑定的 RKNN 输入内存，省去 CPU 再复制一份输入图像。需要补边时仍会用到中间缩放缓冲区。见 [预处理](src/preprocess.cc) 和 [推理引擎](src/rknn_engine.cc)。
- **按需解码**。[检测器](src/face_detector.cc) 先读取第 1 路的 2100 个分类分数，筛出超过或等于阈值的位置，再按索引反量化第 0 路的回归分布。[后处理](src/postprocess.cc) 仅对入选位置执行 DFL 和边界框解码，再做 NMS。
- **视频叠加**。VI 直接绑定 VENC。[叠加模块](src/video_overlay.cc) 单独更新 RGN 画布，检测线程无需逐帧修改原始视频。

## 性能与精度

### RV1106 板端性能

以下为不同运行条件下的阶段测试。单独测试的处理速度与包含取帧等待的实时检测帧率分开统计。

| 测试场景 | 预处理 | NPU 推理 | 帧率 |
| --- | ---: | ---: | ---: |
| [VI + RGA + RKNN 联合零拷贝测试](docs/vi.md) | 2.296 ms | 32.735 ms | 28.216 FPS |
| [单独运行 AI 检测](docs/streaming.md) | 2.32 ms | 32.97 ms | 20 FPS |
| [早期双线程测试](docs/streaming.md) | 2.56 ms | 33.88 ms | 检测 15 FPS，推流 30 FPS |
| [按需解码与 RGN Canvas 直接绘制](docs/streaming.md#canvas-test) | 3.120 ms | 17.690 ms | 检测 29.996 FPS，推流 30.004 FPS |

最新日志记录了 910 帧检测和 918 帧推流。帧率为当期统计值，仍需验证多人场景和长时间运行表现。

### RKNN 模拟器量化实验

使用 WIDER FACE 验证集的 3226 张图片，对比 ONNX FP32 与将 DFL 和边界框解码移到 CPU 的 INT8 实验方案。**该组精度尚未在 RV1106 上复测，也不代表上述板端运行示例的精度。**

| 指标 | ONNX FP32 | RKNN INT8 | 下降幅度（百分点） |
| --- | ---: | ---: | ---: |
| Precision | 71.3716% | 70.3226% | 1.0490 |
| Recall | 36.6256% | 36.1142% | 0.5114 |
| mAP50 | 42.5428% | 42.2958% | 0.2470 |
| mAP50-95 | 23.1300% | 22.5856% | 0.5444 |

外置解码后，输出元素数量从 10,500 增至 136,500。当前板端实现按需反量化回归数据，完整验证集的板端精度仍待复核。[查看量化配置与实验限制](docs/quantization.md)

## 实验记录

| 文档 | 主要内容 |
| --- | --- |
| [性能基线](docs/baseline.md) | 分阶段计时、CPU、内存与 NPU 监控 |
| [RGA 硬件加速](docs/rga.md) | 算子耗时、Letterbox 方案和检测结果验证 |
| [RGA 与 RKNN 共享输入内存](docs/zero-copy.md) | DMA-BUF 绑定、缓存一致性与独立验证 |
| [VI 联合零拷贝](docs/vi.md) | 摄像头接入、预处理耗时与资源占用 |
| [双线程推流与 RGN](docs/streaming.md) | 取帧等待、编码、检测和画面叠加 |
| [INT8 量化与验证集评估](docs/quantization.md) | 校准策略、量化算法及完整验证集结果 |

## 代码导航

- [应用入口](apps/main.cc) 管理采集、推理、编码、叠加与推流模块的生命周期。
- [src](src/) 和 [include](include/) 存放 C++ 实现及接口。
- [scripts](scripts/) 提供模型转换、精度分析、评估及资源监控脚本。
- [models](models/) 存放 ONNX 与 RKNN 模型。[tests](tests/) 包含 RGA、零拷贝及视频模块测试。
- [资源监控结果](results/profiling/) 保存各阶段的采样数据和图表。
