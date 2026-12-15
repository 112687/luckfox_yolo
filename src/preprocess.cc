#include "preprocess.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "RgaUtils.h"
#include "dma_alloc.h"  // 重点检查这一行
#include <cstring>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstddef>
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
    release_buffer(video_resize_buffer_);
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

void RGAPreprocessor::prepare_video_buffer(
    int width,
    int height)
{
    // 尺寸不变时直接复用缓冲区
    if (video_resize_buffer_.handle &&
        video_resize_w_ == width &&
        video_resize_h_ == height)
    {
        return;
    }

    release_buffer(video_resize_buffer_);

    video_resize_w_ = 0;
    video_resize_h_ = 0;

    try
    {
        // 分配 RGB888 中间缓冲区
        init_buffer(
            video_resize_buffer_,
            width,
            height,
            RK_FORMAT_RGB_888
        );

        video_resize_w_ = width;
        video_resize_h_ = height;
    }
    catch (...)
    {
        release_buffer(video_resize_buffer_);
        throw;
    }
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

/**
 * @brief RGA Letterbox 零拷贝预处理
 * 
 * @param src 输入图像
 * @return LetterboxInfo 预处理信息
 */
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
/**
 * @brief RGA 视频零拷贝预处理
 * 
 * @param frame 输入视频帧
 * @return LetterboxInfo 预处理信息
 */
LetterboxInfo RGAPreprocessor::process(
    const VIDEO_FRAME_INFO_S &frame)
{
    // 检查 RKNN 输出缓冲区是否已绑定
    if (!rknn_handle_)
    {
        throw std::runtime_error(
            "RKNN input buffer is not bound"
        );
    }

    const auto &vf = frame.stVFrame;

    // 检查视频格式
    if (vf.enPixelFormat != RK_FMT_YUV420SP ||
        vf.enCompressMode != COMPRESS_MODE_NONE)
    {
        throw std::runtime_error(
            "Unsupported video format"
        );
    }

    // 获取原始帧分辨率
    int width = vf.u32Width;
    int height = vf.u32Height;

    int stride_w = vf.u32VirWidth;
    int stride_h = vf.u32VirHeight;

    // 检查 NV12 图像布局
    if (width <= 0 ||
        height <= 0 ||
        stride_w < width ||
        stride_h < height ||
        width % 2 != 0 ||
        height % 2 != 0 ||
        stride_w % 2 != 0 ||
        stride_h % 2 != 0)
    {
        throw std::runtime_error(
            "Invalid video frame layout"
        );
    }

    // 获取 VI 视频帧 DMA-BUF 文件描述符
    int fd = RK_MPI_MB_Handle2Fd(vf.pMbBlk);

    // 获取 VI 视频帧 DMA-BUF 大小
    auto size = RK_MPI_MB_GetSize(vf.pMbBlk);

    size_t required_size =
        static_cast<size_t>(stride_w) *
        stride_h * 3 / 2;

    if (fd < 0 || size < required_size)
    {
        throw std::runtime_error(
            "Invalid video DMA-BUF"
        );
    }

    // 计算 Letterbox 缩放比例
    float scale = std::min(
        static_cast<float>(target_w_) / width,
        static_cast<float>(target_h_) / height
    );

    int resize_w = static_cast<int>(
        std::round(width * scale)
    );

    int resize_h = static_cast<int>(
        std::round(height * scale)
    );

    if (resize_w <= 0 ||
        resize_h <= 0 ||
        resize_w > target_w_ ||
        resize_h > target_h_)
    {
        throw std::runtime_error(
            "Invalid resize dimensions"
        );
    }

    // 计算 Letterbox 填充尺寸
    int left = (target_w_ - resize_w) / 2;
    int right = target_w_ - resize_w - left;

    int top = (target_h_ - resize_h) / 2;
    int bottom = target_h_ - resize_h - top;

    bool need_padding =left || right || top || bottom;
        

    // 通过 DMA-BUF 文件描述符，将摄像头图像缓冲区导入 RGA
    rga_buffer_handle_t src_handle =
        importbuffer_fd(fd, size);

    if (!src_handle)
    {
        throw std::runtime_error(
            "Import video DMA-BUF failed"
        );
    }

    try
    {
        // 封装 NV12 视频帧 成 RGA 图像缓冲区
        rga_buffer_t src = wrapbuffer_handle(
            src_handle,
            width,
            height,
            RK_FORMAT_YCbCr_420_SP,
            stride_w,
            stride_h
        );

        IM_STATUS ret;

        if (need_padding)
        {
            // 准备 RGA 图像缓冲区
            prepare_video_buffer(resize_w, resize_h);
            // NV12 -> RGB888 + Resize
            ret = imresize(
                src,
                video_resize_buffer_.image
            );
            //根据 Letterbox 缩放比例，将 RGA 图像缓冲区的图像缩放为目标尺寸
            // RGA 内部：
            //   NV12 (src) → RGB 颜色空间转换
            //   640×480 → 320×240 缩放
            //   写入 video_resize_buffer_ 的 DMA-BUF

            if (ret != IM_STATUS_SUCCESS)
            {
                throw std::runtime_error(
                    imStrError(ret)
                );
            }

            // Padding 直接写入 RKNN 输入内存
            ret = immakeBorder(
                video_resize_buffer_.image, //缩放后的RGB图

                rknn_image_, //目标:RKNN输入张量DMA-BUF内存
                top,
                bottom,
                left,
                right,
                IM_BORDER_CONSTANT, //填充模式:常量填充
                0x72727272 //填充颜色:灰色填充
            );

            if (ret != IM_STATUS_SUCCESS)
            {
                throw std::runtime_error(
                    imStrError(ret)
                );
            }
        }
        else
        {
            // 无需填充，直接写入 RKNN 输入内存
            ret = imresize(
                src,
                rknn_image_
            );

            if (ret != IM_STATUS_SUCCESS)
            {
                throw std::runtime_error(
                    imStrError(ret)
                );
            }
        }
    }
    catch (...)
    {
        releasebuffer_handle(src_handle);
        throw;
    }

    // RGA 同步操作完成后释放导入句柄
    releasebuffer_handle(src_handle);

    // 不关闭 VI 管理的 FD
    // 不在这里归还 VI 视频帧

    return {scale, left, top};
}