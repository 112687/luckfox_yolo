#include "preprocess.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "RgaUtils.h"
#include "dma_alloc.h"  // 重点检查这一行
using namespace std;
LetterboxResult letterbox(
    const Mat& image,
    int target_w,
    int target_h)
{
    // 检查输入图像和目标尺寸
    if (image.empty() || image.type() != CV_8UC3 ||
        target_w <= 0 || target_h <= 0) {
        throw runtime_error("Invalid input image or size");
    }

    // 获取原始图像宽高
    int w = image.cols;
    int h = image.rows;

    // 计算等比例缩放系数
    float scale = min(
        static_cast<float>(target_w) / w,
        static_cast<float>(target_h) / h
    );

    // 计算缩放后的图像尺寸
    int new_w = max(1, static_cast<int>(round(w * scale)));
    int new_h = max(1, static_cast<int>(round(h * scale)));

    // 等比例缩放图像
    Mat resized;
    resize(image, resized, Size(new_w, new_h));

    // 计算需要填充的宽度和高度
    int dw = target_w - new_w;
    int dh = target_h - new_h;

    // 计算上下左右的填充像素数
    int left = dw / 2;
    int right = dw - left;
    int top = dh / 2;
    int bottom = dh - top;

    // 使用灰色像素填充图像
    Mat padded;
    copyMakeBorder(
        resized,
        padded,
        top,
        bottom,
        left,
        right,
        BORDER_CONSTANT,
        Scalar(114, 114, 114)
    );

    // 将 OpenCV 的 BGR 图像转换为模型需要的 RGB 图像
    Mat rgb;
    cvtColor(padded, rgb, COLOR_BGR2RGB);

    // 返回预处理图像、缩放比例和填充信息
    return {rgb, scale, left, top};
}


// ==================== RGA预处理 ====================
// 构造函数
RGAPreprocessor::RGAPreprocessor(
    int target_w,
    int target_h)
    : target_w_(target_w),
      target_h_(target_h)
{
    if (target_w_ <= 0 || target_h_ <= 0)
        throw std::invalid_argument("Invalid target size");
}

// 析构函数
RGAPreprocessor::~RGAPreprocessor()
{
    release();
}

// 初始化DMA缓冲区
void RGAPreprocessor::init_buffer(
    DMABuffer &buffer,
    int width,
    int height,
    int format)
{
    buffer.size = width * height * 3;

    // 申请CMA内存
    if (dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            buffer.size,
            &buffer.fd,
            &buffer.data) < 0)
    {
        throw std::runtime_error("Allocate CMA failed");
    }

    // 导入DMA-BUF
    buffer.handle = importbuffer_fd(
        buffer.fd,
        buffer.size);

    if (!buffer.handle)
    {
        release_buffer(buffer);
        throw std::runtime_error("Import DMA buffer failed");
    }

    // 封装RGA图像
    buffer.image = wrapbuffer_handle(
        buffer.handle,
        width,
        height,
        format);
}

// 释放单个DMA缓冲区
void RGAPreprocessor::release_buffer(
    DMABuffer &buffer)
{
    // 先释放RGA句柄
    if (buffer.handle)
    {
        releasebuffer_handle(buffer.handle);
    }

    // 再释放DMA内存
    if (buffer.fd >= 0)
    {
        dma_buf_free(
            buffer.size,
            &buffer.fd,
            buffer.data);
    }

    buffer = DMABuffer{};
}

// 释放全部缓冲区
void RGAPreprocessor::release()
{
    release_buffer(rgb_buffer_);
    release_buffer(resize_rgb_buffer_);
    release_buffer(src_buffer_);

    src_w_ = 0;
    src_h_ = 0;
}

// 初始化或复用缓冲区
void RGAPreprocessor::prepare_buffers(
    int src_w,
    int src_h,
    int resize_w,
    int resize_h)
{
    // 输入尺寸不变，直接复用缓冲区
    if (src_w_ == src_w &&
        src_h_ == src_h &&
        src_buffer_.handle &&
        resize_rgb_buffer_.handle &&
        rgb_buffer_.handle)
    {
        return;
    }

    // 输入尺寸变化，重新申请缓冲区
    release();

    try
    {
        // 原始BGR图像
        init_buffer(
            src_buffer_,
            src_w,
            src_h,
            RK_FORMAT_BGR_888);

        // 缩放后的RGB图像
        init_buffer(
            resize_rgb_buffer_,
            resize_w,
            resize_h,
            RK_FORMAT_RGB_888);

        // 最终RGB图像
        init_buffer(
            rgb_buffer_,
            target_w_,
            target_h_,
            RK_FORMAT_RGB_888);

        src_w_ = src_w;
        src_h_ = src_h;
    }
    catch (...)
    {
        release();
        throw;
    }
}

// RGA Letterbox预处理
LetterboxResult RGAPreprocessor::process(
    const cv::Mat &src)
{
    if (src.empty() || src.type() != CV_8UC3)
        throw std::invalid_argument("Invalid source image");

    int src_w = src.cols;
    int src_h = src.rows;

    // 1. 计算缩放比例
    float scale = std::min(
        static_cast<float>(target_w_) / src_w,
        static_cast<float>(target_h_) / src_h);

    int resize_w = std::max(
        1, static_cast<int>(std::round(src_w * scale)));

    int resize_h = std::max(
        1, static_cast<int>(std::round(src_h * scale)));

    // 2. 计算Padding参数
    int left = (target_w_ - resize_w) / 2;
    int right = target_w_ - resize_w - left;

    int top = (target_h_ - resize_h) / 2;
    int bottom = target_h_ - resize_h - top;

    // 3. 初始化或复用DMA缓冲区
    prepare_buffers(
        src_w,
        src_h,
        resize_w,
        resize_h);

    // 4. 开始CPU访问输入DMA内存
    if (dma_sync_device_to_cpu(src_buffer_.fd) < 0)
        throw std::runtime_error("Input sync failed");

    // 5. 将原始图像拷贝到DMA内存
    if (src.isContinuous())
    {
        memcpy(
            src_buffer_.data,
            src.data,
            src_buffer_.size);
    }
    else
    {
        // 非连续图像逐行拷贝
        auto *dst = static_cast<unsigned char *>(
            src_buffer_.data);

        size_t row_bytes = src_w * 3;

        for (int y = 0; y < src_h; ++y)
        {
            memcpy(
                dst + y * row_bytes,
                src.ptr(y),
                row_bytes);
        }
    }

    // 6. 结束CPU访问
    if (dma_sync_cpu_to_device(src_buffer_.fd) < 0)
        throw std::runtime_error("Input sync failed");

    // 7. RGA融合Resize和CvtColor
    IM_STATUS status = imresize(
        src_buffer_.image,
        resize_rgb_buffer_.image);

    if (status != IM_STATUS_SUCCESS)
        throw std::runtime_error(imStrError(status));

    // 8. RGA Padding
    status = immakeBorder(
        resize_rgb_buffer_.image,
        rgb_buffer_.image,
        top,
        bottom,
        left,
        right,
        IM_BORDER_CONSTANT,
        0x72727272);

    if (status != IM_STATUS_SUCCESS)
        throw std::runtime_error(imStrError(status));

    // 9. 开始CPU访问输出DMA内存
    if (dma_sync_device_to_cpu(rgb_buffer_.fd) < 0)
        throw std::runtime_error("Output sync failed");

    cv::Mat rgb;

    try
    {
        // 封装DMA内存
        cv::Mat dma_rgb(
            target_h_,
            target_w_,
            CV_8UC3,
            rgb_buffer_.data);

        // 复制到独立的CPU内存
        rgb = dma_rgb.clone();
    }
    catch (...)
    {
        dma_sync_cpu_to_device(rgb_buffer_.fd);
        throw;
    }

    // 10. 结束CPU访问
    if (dma_sync_cpu_to_device(rgb_buffer_.fd) < 0)
        throw std::runtime_error("Output sync failed");

    // 11. 返回预处理结果
    return {rgb, scale, left, top};
}