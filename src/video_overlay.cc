#include "video_overlay.h"

#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <iomanip>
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
VideoOverlay::VideoOverlay(
    int width,
    int height,
    int max_boxes,
    int border_width,
    int venc_chn)
    : width_(width),
      height_(height),
      max_boxes_(max_boxes),
      border_width_(border_width)
{
    // 检查画布参数
    if (width_ < 16 ||
        height_ < 16 ||
        width_ > 8192 ||
        height_ > 8192 ||
        width_ % 16 != 0 ||
        height_ % 16 != 0 ||
        max_boxes_ <= 0 ||
        border_width_ <= 0 ||
        border_width_ > 16 ||
        venc_chn < 0)
    {
        throw invalid_argument(
            "Invalid VideoOverlay parameters");
    }

    // 设置 VENC 通道
    venc_chn_.enModId = RK_ID_VENC;
    venc_chn_.s32DevId = 0;
    venc_chn_.s32ChnId = venc_chn;

    // 一次性分配全屏位图
    pixels_.resize(
        static_cast<size_t>(width_) * height_,
        TRANSPARENT);

    // 预分配检测框存储空间
    previous_boxes_.reserve(max_boxes_);
    current_boxes_.reserve(max_boxes_);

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

    // 4. 上传初始透明位图
    upload_bitmap();

    cout << "VideoOverlay initialized"
         << endl;

    cout << "Canvas: "
         << width_ << "x" << height_
         << endl;

    cout << "Max boxes: "
         << max_boxes_
         << endl;

    cout << "Border width: "
         << border_width_
         << endl;

    cout << "Bitmap memory: "
         << pixels_.size() *
                sizeof(uint32_t) /
                1024.0 / 1024.0
         << " MiB"
         << endl;
}

// 上传全屏位图
void VideoOverlay::upload_bitmap()
{
    BITMAP_S bitmap{};

    bitmap.enPixelFormat =
        RK_FMT_ARGB8888;

    bitmap.u32Width = width_;
    bitmap.u32Height = height_;

    bitmap.pData = pixels_.data();

    check_ret(
        RK_MPI_RGN_SetBitMap(
            handle_,
            &bitmap),
        "RK_MPI_RGN_SetBitMap");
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
            pixels_.data() +
            static_cast<size_t>(y) * width_ +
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
    cv::Mat canvas(height_, width_, CV_8UC4, pixels_.data());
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

vector<string> VideoOverlay::make_stats_lines(
    const OverlayStats &stats,
    size_t face_count
) const
{
    vector<string> lines;

    auto format = [](
        const string &name,
        double value,
        const string &unit
    )
    {
        ostringstream oss;

        oss << name;

        if (!isfinite(value) || value < 0.0)
        {
            oss << "N/A";
        }
        else
        {
            oss << fixed
                << setprecision(2)
                << value
                << unit;
        }

        return oss.str();
    };

    if (stats.valid)
    {
        lines.push_back(
            format(
                "AI FPS: ",
                stats.ai_fps,
                ""
            )
        );

        lines.push_back(
            format(
                "Video FPS: ",
                stats.video_fps,
                ""
            )
        );
    }

    lines.push_back(
        "Faces: " + to_string(face_count)
    );

    if (stats.valid)
    {
        lines.push_back(
            format(
                "Capture: ",
                stats.capture_ms,
                " ms"
            )
        );

        lines.push_back(
            format(
                "Preprocess: ",
                stats.preprocess_ms,
                " ms"
            )
        );

        lines.push_back(
            format(
                "Inference: ",
                stats.inference_ms,
                " ms"
            )
        );

        lines.push_back(
            format(
                "Detect: ",
                stats.detect_ms,
                " ms"
            )
        );

        lines.push_back(
            format(
                "Overlay: ",
                stats.overlay_ms,
                " ms"
            )
        );

        // 新增 CPU 占用率
        lines.push_back(
            format(
                "CPU: ",
                stats.resources.cpu_usage,
                " %"
            )
        );

        // 新增 NPU 利用率
        lines.push_back(
            format(
                "NPU: ",
                stats.resources.npu_usage,
                " %"
            )
        );

        // 新增进程内存占用
        lines.push_back(
            format(
                "RSS: ",
                stats.resources.rss_mb,
                " MiB"
            )
        );
    }

    return lines;
}

void VideoOverlay::draw_stats(const vector<string> &lines)
{
    int w = 0;
    for (const auto &line : lines)
    {
        int baseline = 0;
        w = max(w, cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX,
                                   0.65, 1, &baseline)
                       .width);
    }
    fill_rect(12, 12, 32 + w, 32 + 26 * static_cast<int>(lines.size()), BLACK);
    for (size_t i = 0; i < lines.size(); ++i)
        draw_text(lines[i], 22, 40 + 26 * static_cast<int>(i), 0.65, WHITE);
}

void VideoOverlay::update(const vector<Detection> &detections,
                          const OverlayStats &stats)
{
    current_boxes_.clear();
    vector<const Detection *> sorted;
    sorted.reserve(detections.size());
    for (const auto &d : detections)
    {
        Box box{};
        if (convert_box(d, box))
            sorted.push_back(&d);
    }
    stable_sort(sorted.begin(), sorted.end(), [](auto a, auto b)
                { return a->score > b->score; });
    for (size_t i = 0; i < min(sorted.size(), static_cast<size_t>(max_boxes_)); ++i)
    {
        Box box{};
        if (convert_box(*sorted[i], box))
            current_boxes_.push_back(box);
    }
    sort(current_boxes_.begin(), current_boxes_.end(), [](const Box &a, const Box &b)
         {
        if (a.x1 != b.x1) return a.x1 < b.x1;
        if (a.y1 != b.y1) return a.y1 < b.y1;
        if (a.x2 != b.x2) return a.x2 < b.x2;
        if (a.y2 != b.y2) return a.y2 < b.y2;
        return a.confidence < b.confidence; });
    auto lines = make_stats_lines(stats, detections.size());
    if (!dirty_ && current_boxes_ == previous_boxes_ && lines == previous_lines_)
        return;
    dirty_ = true;
    fill(pixels_.begin(), pixels_.end(), TRANSPARENT);
    for (const auto &box : current_boxes_)
        draw_box(box, GREEN);
    for (const auto &box : current_boxes_)
        draw_label(box);
    draw_stats(lines);
    upload_bitmap();
    previous_boxes_.swap(current_boxes_);
    previous_lines_.swap(lines);
    dirty_ = false;
}

void VideoOverlay::clear()
{
    dirty_ = true;
    fill(pixels_.begin(), pixels_.end(), TRANSPARENT);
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