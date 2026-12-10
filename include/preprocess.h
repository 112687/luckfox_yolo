#ifndef PREPROCESS_H
#define PREPROCESS_H

#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include "im2d.hpp"

using namespace cv;
// 保存 Letterbox 预处理的结果
struct LetterboxResult
{
    cv::Mat image;      // 预处理后的图像
    float scale;        // 图像缩放比例
    int pad_x;          // 左侧填充像素数
    int pad_y;          // 顶部填充像素数
};

// 等比例缩放图像，并填充至目标尺寸
LetterboxResult letterbox(
    const cv::Mat& image,
    int target_w,
    int target_h
);

// RGA预处理
class RGAPreprocessor
{
public:
    explicit RGAPreprocessor(
        int target_w = 320,
        int target_h = 320);

    ~RGAPreprocessor();

    // 禁止拷贝，避免资源重复释放
    RGAPreprocessor(const RGAPreprocessor &) = delete;
    RGAPreprocessor &operator=(const RGAPreprocessor &) = delete;

    // RGA预处理
    LetterboxResult process(const cv::Mat &src);

private:
    // DMA缓冲区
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

    // 释放全部资源
    void release();

private:
    int target_w_;
    int target_h_;

    // 记录当前输入图像尺寸
    int src_w_ = 0;
    int src_h_ = 0;

    // DMA缓冲区
    DMABuffer src_buffer_;
    DMABuffer resize_rgb_buffer_;
    DMABuffer rgb_buffer_;
};
#endif