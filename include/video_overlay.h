#ifndef VIDEO_OVERLAY_H
#define VIDEO_OVERLAY_H

#include <vector>
#include <cstdint>
#include <cstddef>
#include <string>

#include <opencv2/core.hpp>

#include "rk_mpi_rgn.h"
#include "postprocess.h"

#include "resource_monitor.h"
// OSD 性能指标
struct OverlayStats
{
    double ai_fps = 0.0;
    double video_fps = 0.0;

    double capture_ms = 0.0;
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double detect_ms = 0.0;
    double overlay_ms = 0.0;
    // 硬件资源监控数据
    ResourceStats resources{};

    bool valid = false;
};

class VideoOverlay
{
public:
    explicit VideoOverlay(
        int width = 1280,
        int height = 720,
        int border_width = 4,
        int venc_chn = 0
    );

    ~VideoOverlay();

    VideoOverlay(const VideoOverlay &) = delete;

    VideoOverlay &operator=(
        const VideoOverlay &
    ) = delete;

    // 更新检测框、置信度和性能指标
    void update(
        const std::vector<Detection> &detections,
        const OverlayStats &stats = OverlayStats{}
    );

    // 清除画布
    void clear();

private:
    struct Box
    {
        int x1 = 0;
        int y1 = 0;
        int x2 = 0;
        int y2 = 0;

        int confidence = 0;

        bool operator==(const Box &other) const
        {
            return x1 == other.x1 &&
                   y1 == other.y1 &&
                   x2 == other.x2 &&
                   y2 == other.y2 &&
                   confidence == other.confidence;
        }
    };

    // 初始化 RGN
    void init();

    // 上传位图
    void acquire_canvas();
    void clear_canvas();
    void upload_bitmap();

    // 绘制矩形框
    void draw_box(
        const Box &box,
        uint32_t color
    );

    // 填充矩形区域
    void fill_rect(
        int x1,
        int y1,
        int x2,
        int y2,
        uint32_t color
    );

    // 转换检测框坐标及置信度
    bool convert_box(
        const Detection &detection,
        Box &box
    ) const;

    // RGN 颜色转换
    static cv::Scalar to_scalar(
        uint32_t color
    );

    // 绘制文字
    void draw_text(
        const std::string &text,
        int x,
        int y,
        double font_scale,
        uint32_t color
    );

    // 绘制人脸置信度
    void draw_label(
        const Box &box
    );

    // 绘制性能指标面板
    void draw_stats(
        const std::vector<std::string> &lines
    );

    // 生成性能指标字符串
    std::vector<std::string> make_stats_lines(
        const OverlayStats &stats,
        std::size_t face_count
    ) const;

    // 释放资源
    void release() noexcept;

private:
    int width_;
    int height_;

    int border_width_;

    // RGN 句柄
    RGN_HANDLE handle_ = 0;

    // VENC 通道
    MPP_CHN_S venc_chn_{};

    // 资源状态
    bool created_ = false;
    bool attached_ = false;

    // 位图修改状态
    bool dirty_ = false;

    // 全屏位图缓冲区
    uint32_t *canvas_pixels_ = nullptr;
    std::size_t canvas_stride_ = 0; // pixels

    // 上一次检测框
    std::vector<Box> previous_boxes_;

    // 当前检测框
    std::vector<Box> current_boxes_;

    // 上一次性能指标文字
    std::vector<std::string> previous_lines_;

    // RGN 颜色常量
    static constexpr uint32_t GREEN =
        0x00FF00FF;

    static constexpr uint32_t TRANSPARENT =
        0x00000000;

    static constexpr uint32_t WHITE =
        0xFFFFFFFF;

    static constexpr uint32_t BLACK =
        0x000000FF;
};

#endif
