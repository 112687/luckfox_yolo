#include "preprocess.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "RgaUtils.h"
#include "dma_alloc.h"  // 重点检查这一行
#include <cstring>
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
// ==================== RGA预处理 ====================

// 构造函数
RGAPreprocessor::RGAPreprocessor(
    int target_w,
    int target_h)
    : target_w_(target_w),
      target_h_(target_h)
{
    if (target_w_ <= 0 || target_h_ <= 0)
    {
        throw std::invalid_argument("Invalid target size");
    }
}

// 析构函数
RGAPreprocessor::~RGAPreprocessor()
{
    // 解除 RKNN 共享内存绑定
    release_output();

    // 释放内部 CMA 缓冲区
    release();
}

// 绑定外部 RKNN 输入内存
void RGAPreprocessor::bind_output(
    int fd,
    uint32_t size)
{
    // 检查外部内存
    if (fd < 0 ||
        size < static_cast<uint32_t>(
            target_w_ * target_h_ * 3))
    {
        throw std::runtime_error("Invalid output DMA buffer");
    }

    // 先导入新的共享内存
    rga_buffer_handle_t handle =
        importbuffer_fd(fd, size);

    if (!handle)
    {
        throw std::runtime_error("Import RKNN memory failed");
    }

    // 封装为 RGA 图像
    rga_buffer_t image = wrapbuffer_handle(
        handle,
        target_w_,
        target_h_,
        RK_FORMAT_RGB_888);

    // 解除旧的共享内存绑定
    release_output();

    rknn_handle_ = handle;
    rknn_image_ = image;
}

// 解除外部共享内存绑定
void RGAPreprocessor::release_output()
{
    if (rknn_handle_)
    {
        releasebuffer_handle(rknn_handle_);
        rknn_handle_ = 0;
    }

    rknn_image_ = rga_buffer_t{};
}

// 初始化内部 DMA 缓冲区
void RGAPreprocessor::init_buffer(
    DMABuffer &buffer,
    int width,
    int height,
    int format)
{
    buffer.size = width * height * 3;

    // 申请 CMA 内存
    if (dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            buffer.size,
            &buffer.fd,
            &buffer.data) != 0)
    {
        throw std::runtime_error("Allocate CMA failed");
    }

    // 导入 DMA-BUF
    buffer.handle = importbuffer_fd(
        buffer.fd,
        buffer.size);

    if (!buffer.handle)
    {
        release_buffer(buffer);
        throw std::runtime_error("Import DMA buffer failed");
    }

    // 封装 RGA 图像
    buffer.image = wrapbuffer_handle(
        buffer.handle,
        width,
        height,
        format);
}

// 释放单个内部 DMA 缓冲区
void RGAPreprocessor::release_buffer(
    DMABuffer &buffer)
{
    // 释放 RGA 句柄
    if (buffer.handle)
    {
        releasebuffer_handle(buffer.handle);
    }

    // 释放自己申请的 DMA 内存
    if (buffer.fd >= 0 && buffer.data)
    {
        dma_buf_free(
            buffer.size,
            &buffer.fd,
            buffer.data);
    }

    buffer = DMABuffer{};
}

// 释放内部 CMA 缓冲区
void RGAPreprocessor::release()
{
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
    // 输入尺寸不变，直接复用
    if (src_w_ == src_w &&
        src_h_ == src_h &&
        src_buffer_.handle &&
        resize_rgb_buffer_.handle)
    {
        return;
    }

    // 只释放内部缓冲区
    // 不解除 RKNN 共享内存绑定
    release();

    try
    {
        // 原始 BGR 图像
        init_buffer(
            src_buffer_,
            src_w,
            src_h,
            RK_FORMAT_BGR_888);

        // 缩放后的 RGB 图像
        init_buffer(
            resize_rgb_buffer_,
            resize_w,
            resize_h,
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

// RGA Letterbox 零拷贝预处理
LetterboxInfo RGAPreprocessor::process(
    const cv::Mat &src)
{
    // 检查源图像
    if (src.empty() || src.type() != CV_8UC3)
    {
        throw std::invalid_argument("Invalid source image");
    }

    // 检查是否已经绑定 RKNN 输入内存
    if (!rknn_handle_)
    {
        throw std::runtime_error("Output DMA buffer is not bound");
    }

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

    // 2. 计算 Padding 参数
    int left = (target_w_ - resize_w) / 2;
    int right = target_w_ - resize_w - left;

    int top = (target_h_ - resize_h) / 2;
    int bottom = target_h_ - resize_h - top;

    // 3. 初始化或复用内部 DMA 缓冲区
    prepare_buffers(
        src_w,
        src_h,
        resize_w,
        resize_h);

    // 4. 开始 CPU 访问源 DMA 内存
    if (dma_sync_device_to_cpu(src_buffer_.fd) != 0)
    {
        throw std::runtime_error("Input sync START failed");
    }

    // 5. 将原始图像复制到 CMA 内存
    if (src.isContinuous())
    {
        memcpy(
            src_buffer_.data,
            src.data,
            src_buffer_.size);
    }
    else
    {
        // 非连续图像逐行复制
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

    // 6. 结束 CPU 访问
    if (dma_sync_cpu_to_device(src_buffer_.fd) != 0)
    {
        throw std::runtime_error("Input sync END failed");
    }

    IM_STATUS status;

    // 7. 判断是否需要 Padding
    if (left == 0 && right == 0 &&
        top == 0 && bottom == 0)
    {
        // 不需要 Padding
        // Resize + CvtColor 直接写入 RKNN 内存
        status = imresize(
            src_buffer_.image,
            rknn_image_);

        if (status != IM_STATUS_SUCCESS)
        {
            throw std::runtime_error(imStrError(status));
        }
    }
    else
    {
        // 需要 Padding
        // Resize + CvtColor
        status = imresize(
            src_buffer_.image,
            resize_rgb_buffer_.image);

        if (status != IM_STATUS_SUCCESS)
        {
            throw std::runtime_error(imStrError(status));
        }

        // 8. Padding 直接写入 RKNN 共享内存
        status = immakeBorder(
            resize_rgb_buffer_.image,
            rknn_image_,
            top,
            bottom,
            left,
            right,
            IM_BORDER_CONSTANT,
            0x72727272);

        if (status != IM_STATUS_SUCCESS)
        {
            throw std::runtime_error(imStrError(status));
        }
    }

    // 9. 不再读取或复制 RKNN 输入内存
    // 只返回后处理需要的坐标信息
    return {scale, left, top};
}