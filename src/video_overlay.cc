#include "video_overlay.h"

#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <opencv2/imgproc.hpp>
using namespace std;

namespace
{
    void check_ret(int ret, const char *name)
    {
        if (ret != RK_SUCCESS)
        {
            cerr << name << " failed: 0x"
                 << hex
                 << static_cast<uint32_t>(ret)
                 << dec << endl;

            throw runtime_error(name);
        }
    }
}

// 构造函数
/**
 *
 *
 * 这个构造函数初始化了整个 YOLO 目标检测项目中最精巧的子系统——
 * RGN（Region）叠加层。它的作用是在 VENC 输出的视频画面上叠加
 * 绘制检测框、标签和性能统计信息，而且是硬件零拷贝叠加，不走 CPU 合成。
 *
 *
 *
 *  */
VideoOverlay::VideoOverlay(
    int width,
    int height,
    int border_width,
    int venc_chn)
    : width_(width),
      height_(height),
      border_width_(border_width)
{
    // 检查画布参数
    if (width_ < 16 ||
        height_ < 16 ||
        width_ > 8192 ||
        height_ > 8192 ||
        width_ % 16 != 0 ||
        height_ % 16 != 0 ||
        border_width_ <= 0 ||
        border_width_ > 16 ||
        venc_chn < 0)
    {
        throw invalid_argument(
            "Invalid VideoOverlay parameters");
    }

    // 设置 VENC 通道
    venc_chn_.enModId = RK_ID_VENC; // 视频编码模块 ID
    venc_chn_.s32DevId = 0;         // 设备 ID
    venc_chn_.s32ChnId = venc_chn;  // VENC 通道编号



    try
    {
        init();
    }
    catch (...)
    {
        release();
        throw;
    }
}

// 析构函数
VideoOverlay::~VideoOverlay()
{
    release();
}

// 初始化 RGN
void VideoOverlay::init()
{
    // 1. 创建固定尺寸 RGN
    RGN_ATTR_S attr{};

    attr.enType = OVERLAY_RGN;

    auto &overlay = attr.unAttr.stOverlay;

    overlay.enPixelFmt = RK_FMT_ARGB8888;

    overlay.stSize.u32Width = width_;
    overlay.stSize.u32Height = height_;

    overlay.u32ClutNum = 0;

    // 保持之前已经验证的默认 Canvas 配置

    check_ret(
        RK_MPI_RGN_Create(
            handle_,
            &attr),
        "RK_MPI_RGN_Create");

    created_ = true;

    // 2. 设置 RGN 显示属性
    RGN_CHN_ATTR_S chn_attr{};

    chn_attr.bShow = RK_TRUE;
    chn_attr.enType = OVERLAY_RGN;

    auto &display =
        chn_attr.unChnAttr.stOverlayChn;

    // 全屏画布固定在左上角
    display.stPoint.s32X = 0;
    display.stPoint.s32Y = 0;

    // 使用之前验证成功的显示参数
    display.u32FgAlpha = 0;
    display.u32BgAlpha = 0;

    display.u32Layer = 0;

    // QP 参数
    display.stQpInfo.bEnable = RK_FALSE;
    display.stQpInfo.bForceIntra = RK_TRUE;
    display.stQpInfo.bAbsQp = RK_FALSE;
    display.stQpInfo.s32Qp = 0;

    // 颜色查找表
    display.u32ColorLUT[0] = 0x00;
    display.u32ColorLUT[1] = 0xFFFFFF;

    // 禁用反色
    display.stInvertColor.bInvColEn =
        RK_FALSE;

    display.stInvertColor
        .stInvColArea.u32Width = 16;

    display.stInvertColor
        .stInvColArea.u32Height = 16;

    display.stInvertColor.enChgMod =
        LESSTHAN_LUM_THRESH;

    display.stInvertColor.u32LumThresh =
        100;

    // 3. 绑定 VENC
    check_ret(
        RK_MPI_RGN_AttachToChn(
            handle_,
            &venc_chn_,
            &chn_attr),
        "RK_MPI_RGN_AttachToChn");

    attached_ = true;

    // 4. 初始化透明画布
    acquire_canvas();
    clear_canvas();
    upload_bitmap();

    cout << "VideoOverlay initialized"
         << endl;

    cout << "Canvas: "
         << width_ << "x" << height_
         << endl;

    cout << "Border width: "
         << border_width_
         << endl;


}

// 获取并提交 SDK 画布
void VideoOverlay::acquire_canvas()
{
    canvas_pixels_ = nullptr;
    canvas_stride_ = 0;
    RGN_CANVAS_INFO_S info{};
    check_ret(RK_MPI_RGN_GetCanvasInfo(handle_, &info),
              "RK_MPI_RGN_GetCanvasInfo");
    if (!info.u64VirAddr ||
        info.enPixelFmt != RK_FMT_ARGB8888 ||
        info.stSize.u32Width != static_cast<RK_U32>(width_) ||
        info.stSize.u32Height != static_cast<RK_U32>(height_) ||
        info.u32VirWidth < static_cast<RK_U32>(width_) ||
        info.u32VirHeight < static_cast<RK_U32>(height_))
        throw runtime_error("Unexpected RGN canvas layout");
    canvas_pixels_ = reinterpret_cast<uint32_t *>(
        static_cast<uintptr_t>(info.u64VirAddr));
    canvas_stride_ = info.u32VirWidth;
}

void VideoOverlay::clear_canvas()
{
    for (int y = 0; y < height_; ++y)
        fill_n(canvas_pixels_ + static_cast<size_t>(y) * canvas_stride_,
               width_, TRANSPARENT);
}

void VideoOverlay::upload_bitmap()
{
    // 提交后不再访问本次获取的画布地址
    canvas_pixels_ = nullptr;
    canvas_stride_ = 0;
    check_ret(RK_MPI_RGN_UpdateCanvas(handle_), "RK_MPI_RGN_UpdateCanvas");
}

// 填充矩形区域
void VideoOverlay::fill_rect(
    int x1,
    int y1,
    int x2,
    int y2,
    uint32_t color)
{
    // 坐标边界检查
    x1 = clamp(x1, 0, width_);
    y1 = clamp(y1, 0, height_);

    x2 = clamp(x2, 0, width_);
    y2 = clamp(y2, 0, height_);

    if (x2 <= x1 || y2 <= y1)
    {
        return;
    }

    int rect_width = x2 - x1;

    // 按行填充
    for (int y = y1; y < y2; ++y)
    {
        auto *row =
            canvas_pixels_ +
            static_cast<size_t>(y) * canvas_stride_ +
            x1;

        fill_n(
            row,
            rect_width,
            color);
    }
}

// 绘制矩形框
void VideoOverlay::draw_box(
    const Box &box,
    uint32_t color)
{
    int x1 = box.x1;
    int y1 = box.y1;

    int x2 = box.x2;
    int y2 = box.y2;

    int width = x2 - x1;
    int height = y2 - y1;

    if (width <= 0 || height <= 0)
    {
        return;
    }

    // 防止边框宽度超过检测框尺寸
    int thickness = min({border_width_,
                         width,
                         height});

    // 上边框
    fill_rect(
        x1,
        y1,
        x2,
        y1 + thickness,
        color);

    // 下边框
    fill_rect(
        x1,
        y2 - thickness,
        x2,
        y2,
        color);

    // 左边框
    fill_rect(
        x1,
        y1 + thickness,
        x1 + thickness,
        y2 - thickness,
        color);

    // 右边框
    fill_rect(
        x2 - thickness,
        y1 + thickness,
        x2,
        y2 - thickness,
        color);
}

// 将 YOLO 检测结果转换为画布坐标
bool VideoOverlay::convert_box(
    const Detection &detection,
    Box &box) const
{
    // 检查非法坐标
    if (!isfinite(detection.x1) ||
        !isfinite(detection.y1) ||
        !isfinite(detection.x2) ||
        !isfinite(detection.y2))
    {
        return false;
    }

    if (detection.x2 <= detection.x1 ||
        detection.y2 <= detection.y1)
    {
        return false;
    }

    // 将坐标限制在视频范围内
    box.x1 = static_cast<int>(
        floor(
            clamp(
                static_cast<float>(detection.x1),
                0.0f,
                static_cast<float>(width_))));

    box.y1 = static_cast<int>(
        floor(
            clamp(
                static_cast<float>(detection.y1),
                0.0f,
                static_cast<float>(height_))));

    box.x2 = static_cast<int>(
        ceil(
            clamp(
                static_cast<float>(detection.x2),
                0.0f,
                static_cast<float>(width_))));

    box.y2 = static_cast<int>(
        ceil(
            clamp(
                static_cast<float>(detection.y2),
                0.0f,
                static_cast<float>(height_))));

    if (box.x2 <= box.x1 ||
        box.y2 <= box.y1)
    {
        return false;
    }

    if (!isfinite(detection.score))
        return false;
    box.confidence = static_cast<int>(round(clamp(
                                                static_cast<float>(detection.score), 0.0f, 1.0f) *
                                            100));
    return true;
}

// OpenCV 直接引用 RGN 位图内存，按小端字节顺序写入颜色。
void VideoOverlay::draw_text(const string &text, int x, int y,
                             double scale, uint32_t color)
{
    cv::Mat canvas(height_, width_, CV_8UC4, canvas_pixels_, canvas_stride_ * sizeof(uint32_t));
    cv::Scalar scalar(color & 255, (color >> 8) & 255,
                      (color >> 16) & 255, (color >> 24) & 255);
    cv::putText(canvas, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                scale, scalar, 1, cv::LINE_8);
}

void VideoOverlay::draw_label(const Box &box)
{
    ostringstream oss;
    oss << "Face " << fixed << setprecision(2) << box.confidence / 100.0;
    const string text = oss.str();
    int baseline = 0;
    auto size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);

    int w = size.width + 8, h = size.height + baseline + 8;
    int x = clamp(box.x1, 0, max(0, width_ - w));
    int y = clamp(box.y1 >= h ? box.y1 - h : box.y1, 0, max(0, height_ - h));

    fill_rect(x, y, x + w, y + h, BLACK);
    draw_text(text, x + 4, y + size.height + 4, 0.6, GREEN);
}

// 把 OverlayStats 结构体格式化为可绘制的文本行数组
// stats: 性能统计（每秒刷新一次，valid=false 表示首帧或采样尚未完成）
// face_count: 当前帧检测到的人脸数量（始终可用，不依赖 stats.valid）
// 返回 vector<string>，按行序排列，draw_stats 逐行绘制
vector<string> VideoOverlay::make_stats_lines(
    const OverlayStats &stats,
    size_t face_count) const
{
    vector<string> lines;

    // 局部 lambda：统一格式化 {名称, 数值, 单位} → 一行字符串
    // 处理非法值（NaN/Inf/负数）为 "N/A"，避免屏幕上出现乱码
    auto format = [](
                      const string &name,
                      double value,
                      const string &unit)
    {
        ostringstream oss;

        oss << name;

        // isfinite 排除 NaN 和 Inf；value < 0 排除未初始化的占位值
        if (!isfinite(value) || value < 0.0)
        {
            oss << "N/A";
        }
        else
        {
            // fixed + setprecision(2)：固定小数位，保证同一指标显示宽度一致
            // 例如 "32.50" 而非 "32.5"，避免统计面板抖动
            oss << fixed
                << setprecision(2)
                << value
                << unit;
        }

        return oss.str();
    };

    // ── 上半部分：FPS（仅 stats 有效时显示） ──

    if (stats.valid)
    {
        // AI FPS：NPU 推理完成帧率（每帧检测耗时的倒数）
        lines.push_back(
            format(
                "AI FPS: ",
                stats.ai_fps,
                ""));

        // Video FPS：VI 采集 + VENC 编码的视频帧率
        // 正常应 ≈ 30，如果明显低于 AI FPS 说明编码瓶颈
        lines.push_back(
            format(
                "Video FPS: ",
                stats.video_fps,
                ""));
    }

    // Faces：当前帧人脸数量（不依赖 stats.valid，始终显示）
    lines.push_back(
        "Faces: " + to_string(face_count));

    // ── 下半部分：流水线各阶段耗时 + 系统资源（仅 stats 有效时显示） ──

    if (stats.valid)
    {
        // Capture：VI get_frame() + release_frame() 的帧往返耗时
        lines.push_back(
            format(
                "Capture: ",
                stats.capture_ms,
                " ms"));

        // Preprocess：RGA 硬件 NV12→RGB + Resize + Letterbox 耗时
        lines.push_back(
            format(
                "Preprocess: ",
                stats.preprocess_ms,
                " ms"));

        // Inference：rknn_run() NPU 纯推理耗时（不含前后处理）
        lines.push_back(
            format(
                "Inference: ",
                stats.inference_ms,
                " ms"));

        // Detect：RGA 预处理 + NPU 推理 + YOLO 后处理的总时间
        // ≈ Preprocess + Inference + NMS
        lines.push_back(
            format(
                "Detect: ",
                stats.detect_ms,
                " ms"));

        // Overlay：update() 里画框 + 脏检测 + upload_bitmap 的耗时
        // 脏检测命中时应该接近 0
        lines.push_back(
            format(
                "Overlay: ",
                stats.overlay_ms,
                " ms"));

        // CPU：系统整体 CPU 占用率（读 /proc/stat 计算）
        lines.push_back(
            format(
                "CPU: ",
                stats.resources.cpu_usage,
                " %"));

        // NPU：RKNN 报告的 NPU 计算单元利用率
        // 高利用率 ≈ NPU 饱和，低利用率说明模型小或帧间空闲多
        lines.push_back(
            format(
                "NPU: ",
                stats.resources.npu_usage,
                " %"));

        // RSS：进程实际占用的物理内存（读 /proc/self/status VmRSS）
        lines.push_back(
            format(
                "RSS: ",
                stats.resources.rss_mb,
                " MiB"));
    }

    return lines;
}

void VideoOverlay::draw_stats(const vector<string> &lines)
{
    // 缓存上一次绘制的性能统计文本
    static thread_local vector<string> cached_lines;

    // 缓存性能统计面板
    static thread_local cv::Mat cached_panel;

    // 性能文本发生变化时，重新生成缓存
    if (cached_panel.empty() || lines != cached_lines)
    {
        int w = 0;

        // 计算面板所需宽度
        for (const auto &line : lines)
        {
            int baseline = 0;

            auto size = cv::getTextSize(
                line,
                cv::FONT_HERSHEY_SIMPLEX,
                0.65,
                1,
                &baseline
            );

            w = max(w, size.width);
        }

        // 面板尺寸
        int panel_width = w + 20;

        int panel_height =
            20 + 26 * static_cast<int>(lines.size());

        // 创建黑色背景面板
        cached_panel.create(
            panel_height,
            panel_width,
            CV_8UC4
        );

        cached_panel.setTo(
            cv::Scalar(
                BLACK & 255,
                (BLACK >> 8) & 255,
                (BLACK >> 16) & 255,
                (BLACK >> 24) & 255
            )
        );

        // 白色文字
        cv::Scalar text_color(
            WHITE & 255,
            (WHITE >> 8) & 255,
            (WHITE >> 16) & 255,
            (WHITE >> 24) & 255
        );

        // 将性能统计文字绘制到缓存面板
        for (size_t i = 0; i < lines.size(); ++i)
        {
            cv::putText(
                cached_panel,
                lines[i],
                cv::Point(
                    10,
                    28 + 26 * static_cast<int>(i)
                ),
                cv::FONT_HERSHEY_SIMPLEX,
                0.65,
                text_color,
                1,
                cv::LINE_8
            );
        }

        // 保存本次文本
        cached_lines = lines;
    }

    // 性能面板在全屏画布中的位置
    const int x = 12;
    const int y = 12;

    // 检查画布边界
    int copy_width = min(
        cached_panel.cols,
        width_ - x
    );

    int copy_height = min(
        cached_panel.rows,
        height_ - y
    );

    if (copy_width <= 0 || copy_height <= 0)
    {
        return;
    }

    // 引用原有 RGN 全屏位图内存
    cv::Mat canvas(
        height_,
        width_,
        CV_8UC4,
        canvas_pixels_, canvas_stride_ * sizeof(uint32_t)
    );

    // 缓存面板区域
    cv::Rect src_roi(
        0,
        0,
        copy_width,
        copy_height
    );

    // 全屏画布中的目标区域
    cv::Rect dst_roi(
        x,
        y,
        copy_width,
        copy_height
    );

    // 直接复制缓存面板，避免重复绘制文字
    cached_panel(src_roi).copyTo(canvas(dst_roi));
}

// 更新 RGN 叠加层：绘制检测框、标签和性能统计
// detections: YOLO 后处理输出的检测结果（归一化 float 坐标）
// stats: 性能统计数据（AI FPS、各阶段耗时、CPU/NPU 占用等）
void VideoOverlay::update(const vector<Detection> &detections,
                          const OverlayStats &stats)
{
    // ── 阶段 1：坐标过滤 + 置信度排序 + 截断 ──
    // 后处理传入的预测框数量
    size_t box_count = detections.size();
    current_boxes_.clear();
    current_boxes_.reserve(box_count);

    // convert_box: 把 YOLO 归一化坐标 [0,1] 映射为画布像素坐标 int
    // 同时做边界 clamp + NaN 检查 + 面积为 0 过滤
    for (const auto &d : detections)
    {
        Box box{};
        if (convert_box(d, box))
            current_boxes_.push_back(box); // 仅收集有效检测框的指针
    }

    // 按位置稳定排序（左上角 → 右下角）
    // 目的：让 current_boxes_ 与 previous_boxes_ 的比较语义稳定
    // 如果不排位置，同样一组框只是输出顺序不同就会被误判为"变化了"
    sort(current_boxes_.begin(), current_boxes_.end(), [](const Box &a, const Box &b)
         {
        if (a.x1 != b.x1) return a.x1 < b.x1;
        if (a.y1 != b.y1) return a.y1 < b.y1;
        if (a.x2 != b.x2) return a.x2 < b.x2;
        if (a.y2 != b.y2) return a.y2 < b.y2;
        return a.confidence < b.confidence; });

    // ── 阶段 2：生成性能统计文本 ──

    auto lines = make_stats_lines(stats, detections.size());
    /*  ┌─────────────────────────────┐
        │ AI FPS: 32.500              │
        │ Video FPS: 30.000           │
        │ Faces: 2                    │
        │ Capture: 2.15 ms            │
        │ Preprocess: 0.32 ms         │
        │ Inference: 4.21 ms          │
        │ Detect: 4.98 ms             │
        │ Overlay: 0.08 ms            │
        │ CPU: 12.3 %                 │
        │ NPU: 28.7 %                 │
        │ RSS: 45.2 MiB               │
        └─────────────────────────────┘ */
    // ── 阶段 3：脏检测（性能优化核心） ──
    // 如果检测框坐标+置信度 和 性能统计文本 都和上次完全一致，
    // 跳过整帧重绘（清屏 + 画框 + 画标签 + 画统计 + 上传），节省 ~0.5ms/帧
    // 典型场景：30fps 视频中人脸不动时，30 帧里有 25+ 帧可以跳过重绘

    if (!dirty_ && current_boxes_ == previous_boxes_ && lines == previous_lines_)
        return;

    dirty_ = true;

    using Clock = chrono::steady_clock;
    const auto start = Clock::now();
    acquire_canvas();
    const auto t0 = Clock::now();
    clear_canvas();
    const auto t1 = Clock::now();
    for (const auto &box : current_boxes_)
        draw_box(box, GREEN);
    const auto t2 = Clock::now();
    for (const auto &box : current_boxes_)
        draw_label(box);
    const auto t3 = Clock::now();
    draw_stats(lines);
    const auto t4 = Clock::now();
    upload_bitmap();
    const auto t5 = Clock::now();

    // 每30次实际重绘输出一次平均耗时（不含脏检测跳过的帧）。
    auto elapsed_ms = [](auto a, auto b) {
        return chrono::duration<double, milli>(b - a).count();
    };
    static thread_local size_t count = 0;
    static thread_local double sums[6] = {};
    sums[5] += elapsed_ms(start, t0);
    sums[0] += elapsed_ms(t0, t1);
    sums[1] += elapsed_ms(t1, t2);
    sums[2] += elapsed_ms(t2, t3);
    sums[3] += elapsed_ms(t3, t4);
    sums[4] += elapsed_ms(t4, t5);
    if (++count == 30)
    {
        ostringstream report;
        report << fixed << setprecision(3)
               << "\n========== Overlay Profile (30 redraws) ==========\n"
               << "Boxes (last frame): " << current_boxes_.size() << "\n"
               << "GetCanvas: " << sums[5] / count << " ms\n"
               << "Clear:  " << sums[0] / count << " ms\n"
               << "Box:    " << sums[1] / count << " ms\n"
               << "Label:  " << sums[2] / count << " ms\n"
               << "Stats:  " << sums[3] / count << " ms\n"
               << "UpdateCanvas: " << sums[4] / count << " ms\n"
               << "Total:  " << (sums[0]+sums[1]+sums[2]+sums[3]+sums[4]+sums[5]) / count << " ms\n"
               << "=================================================\n";
        cout << report.str();
        count = 0;
        for (auto &sum : sums) sum = 0.0;
    }

    // swap 比拷贝高效：把 current_boxes_ 的内存直接交给 previous_boxes_
    // current_boxes_ 随之变空，下一帧可以直接 push_back
    previous_boxes_.swap(current_boxes_);
    previous_lines_.swap(lines);

    dirty_ = false;
}

void VideoOverlay::clear()
{
    dirty_ = true;
    acquire_canvas();
    clear_canvas();
    upload_bitmap();
    previous_boxes_.clear();
    current_boxes_.clear();
    previous_lines_.clear();
    dirty_ = false;
}

// 释放 RGN 资源
void VideoOverlay::release() noexcept
{
    // 1. 解除 RGN 与 VENC 的绑定
    if (attached_)
    {
        int ret =
            RK_MPI_RGN_DetachFromChn(
                handle_,
                &venc_chn_);

        if (ret != RK_SUCCESS)
        {
            cerr << "RGN detach failed: 0x"
                 << hex
                 << static_cast<uint32_t>(ret)
                 << dec << endl;
        }

        attached_ = false;
    }

    // 2. 销毁 RGN
    if (created_)
    {
        int ret =
            RK_MPI_RGN_Destroy(
                handle_);

        if (ret != RK_SUCCESS)
        {
            cerr << "RGN destroy failed: 0x"
                 << hex
                 << static_cast<uint32_t>(ret)
                 << dec << endl;
        }

        created_ = false;
    }
}
