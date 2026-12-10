#ifndef PREPROCESS_H
#define PREPROCESS_H

#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include "im2d.hpp"
#include <cstdint>

#include "rk_mpi_vi.h"
#include "rk_mpi_mb.h"


using namespace cv;

// 保存 Letterbox 预处理结果
struct LetterboxResult
{
    cv::Mat image;      // 预处理后的图像
    float scale;        // 缩放比例
    int pad_x;          // 左侧填充像素数
    int pad_y;          // 顶部填充像素数
};

// 保存零拷贝预处理的坐标信息
struct LetterboxInfo
{
    float scale;
    int pad_x;
    int pad_y;
};

// OpenCV 预处理
LetterboxResult letterbox(
    const cv::Mat &image,
    int target_w,
    int target_h);

// RGA 预处理
class RGAPreprocessor
{
public:
    explicit RGAPreprocessor(
        int target_w = 320,
        int target_h = 320);

    ~RGAPreprocessor();

    // 禁止拷贝
    RGAPreprocessor(const RGAPreprocessor &) = delete;
    RGAPreprocessor &operator=(const RGAPreprocessor &) = delete;

    // 绑定外部 RKNN 输入内存
    void bind_output(int fd, uint32_t size);

    // 零拷贝预处理
    LetterboxInfo process(const cv::Mat &src);

    // NV12 视频帧零拷贝预处理
    LetterboxInfo process(const VIDEO_FRAME_INFO_S &frame);

private:
    // DMA 缓冲区
    struct DMABuffer
    {
        int fd = -1;
        void *data = nullptr;
        int size = 0;

        rga_buffer_handle_t handle = 0;
        rga_buffer_t image{};
    };

    // 初始化缓冲区
    void init_buffer(
        DMABuffer &buffer,
        int width,
        int height,
        int format);

    // 释放缓冲区
    void release_buffer(DMABuffer &buffer);

    // 准备及复用缓冲区
    void prepare_buffers(
        int src_w,
        int src_h,
        int resize_w,
        int resize_h);

    // 释放内部 CMA 缓冲区
    void release();

    // 解除外部共享内存绑定
    void release_output();
    // 视频预处理的中间缓冲区
    DMABuffer video_resize_buffer_;

    int video_resize_w_ = 0;
    int video_resize_h_ = 0;

    // 准备视频预处理中间缓冲区
    void prepare_video_buffer(int width, int height);
private:
    int target_w_;
    int target_h_;

    // 当前输入图像尺寸
    int src_w_ = 0;
    int src_h_ = 0;

    // 自己持有的 CMA 缓冲区
    DMABuffer src_buffer_;
    DMABuffer resize_rgb_buffer_;

    // 外部 RKNN 共享内存
    rga_buffer_handle_t rknn_handle_ = 0;
    rga_buffer_t rknn_image_{};
};

#endif