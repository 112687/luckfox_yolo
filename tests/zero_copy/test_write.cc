#include <iostream>
#include <cstring>
#include <stdexcept>

#include <opencv2/opencv.hpp>

#include "rknn_api.h"
#include "im2d.hpp"
#include "dma_alloc.h"

int main()
{
    // 1. 读取源图像
    cv::Mat src = cv::imread("face.jpg");

    if (src.empty())
    {
        std::cerr << "Read image failed\n";
        return 1;
    }

    if (!src.isContinuous())
        src = src.clone();

    const int dst_w = 320;
    const int dst_h = 320;

    int src_size = src.cols * src.rows * 3;
    int dst_size = dst_w * dst_h * 3;

    rknn_context ctx = 0;
    rknn_tensor_mem *mem = nullptr;

    int src_fd = -1;
    int dst_fd = -1;

    void *src_buf = nullptr;
    void *dst_buf = nullptr;

    rga_buffer_handle_t src_handle = 0;
    rga_buffer_handle_t dst_handle = 0;
    rga_buffer_handle_t rknn_handle = 0;

    int result = 0;

    try
    {
        // 2. 初始化 RKNN
        int ret = rknn_init(
            &ctx,
            (void *)"models/yolov5_face_split.rknn",
            0, 0, nullptr);

        if (ret != RKNN_SUCC)
            throw std::runtime_error("RKNN init failed");

        // 查询模型输入属性
        rknn_tensor_attr attr{};
        attr.index = 0;

        ret = rknn_query(
            ctx,
            RKNN_QUERY_INPUT_ATTR,
            &attr,
            sizeof(attr));

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Query input failed");

        if (attr.n_dims != 4 ||
            attr.fmt != RKNN_TENSOR_NHWC ||
            attr.dims[0] != 1 ||
            attr.dims[1] != dst_h ||
            attr.dims[2] != dst_w ||
            attr.dims[3] != 3 ||
            attr.size_with_stride != dst_size ||
            (attr.w_stride != 0 && attr.w_stride != dst_w))
        {
            throw std::runtime_error("Unexpected input layout");
        }

        // 分配 RKNN 输入内存
        mem = rknn_create_mem(ctx, attr.size_with_stride);

        if (!mem)
            throw std::runtime_error("RKNN alloc failed");

        if (mem->fd < 0 || mem->offset != 0 ||
            mem->size < dst_size || !mem->virt_addr)
        {
            throw std::runtime_error("Invalid RKNN memory");
        }

        // 3. 分配源图像 CMA 内存
        ret = dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            src_size,
            &src_fd,
            &src_buf);

        if (ret != 0)
            throw std::runtime_error("Source CMA alloc failed");

        // 分配对照组目标 CMA 内存
        ret = dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            dst_size,
            &dst_fd,
            &dst_buf);

        if (ret != 0)
            throw std::runtime_error("Destination CMA alloc failed");

        // CPU 写入源图像
        if (dma_sync_device_to_cpu(src_fd) != 0)
            throw std::runtime_error("Source sync START failed");

        std::memcpy(src_buf, src.data, src_size);

        if (dma_sync_cpu_to_device(src_fd) != 0)
            throw std::runtime_error("Source sync END failed");

        // 4. 导入 RGA
        src_handle = importbuffer_fd(src_fd, src_size);

        dst_handle = importbuffer_fd(dst_fd, dst_size);

        rknn_handle = importbuffer_fd(mem->fd, mem->size);

        if (!src_handle || !dst_handle || !rknn_handle)
            throw std::runtime_error("RGA import failed");

        // 封装源图像
        rga_buffer_t src_img = wrapbuffer_handle(
            src_handle,
            src.cols,
            src.rows,
            RK_FORMAT_BGR_888);

        // 对照组：普通 CMA 内存
        rga_buffer_t dst_img = wrapbuffer_handle(
            dst_handle,
            dst_w,
            dst_h,
            RK_FORMAT_RGB_888);

        // 实验组：RKNN 内存
        rga_buffer_t rknn_img = wrapbuffer_handle(
            rknn_handle,
            dst_w,
            dst_h,
            RK_FORMAT_RGB_888);

        // 5. 检查 RGA 参数
        if (imcheck(src_img, dst_img, {}, {}) != IM_STATUS_NOERROR ||
            imcheck(src_img, rknn_img, {}, {}) != IM_STATUS_NOERROR)
        {
            throw std::runtime_error("RGA imcheck failed");
        }

        // 对照组：写入 CMA 内存
        if (imresize(src_img, dst_img) != IM_STATUS_SUCCESS)
            throw std::runtime_error("CMA resize failed");

        std::cout << "RGA write CMA memory success\n";

        // 实验组：直接写入 RKNN 内存
        if (imresize(src_img, rknn_img) != IM_STATUS_SUCCESS)
            throw std::runtime_error("RKNN resize failed");

        std::cout << "RGA write RKNN memory success\n";        // 6. CPU 读取前进行 DMA-BUF Cache 同步
        if (dma_sync_device_to_cpu(dst_fd) != 0)
            throw std::runtime_error("CMA sync START failed");

        if (dma_sync_device_to_cpu(mem->fd) != 0)
        {
            dma_sync_cpu_to_device(dst_fd);
            throw std::runtime_error("RKNN sync START failed");
        }

        // 获取两块内存的 CPU 虚拟地址
        const uint8_t *a =
            static_cast<const uint8_t *>(dst_buf);

        const uint8_t *b =
            static_cast<const uint8_t *>(mem->virt_addr);

        uint64_t sum_error = 0;
        int max_error = 0;
        int diff_count = 0;

        // 逐字节比较
        for (int i = 0; i < dst_size; ++i)
        {
            int error = std::abs(
                static_cast<int>(a[i]) -
                static_cast<int>(b[i]));

            sum_error += error;

            if (error > max_error)
                max_error = error;

            if (error != 0)
                ++diff_count;
        }

        int sync1 = dma_sync_cpu_to_device(mem->fd);
        int sync2 = dma_sync_cpu_to_device(dst_fd);

        if (sync1 != 0 || sync2 != 0)
            throw std::runtime_error("Cache sync END failed");

        double mae = static_cast<double>(sum_error) / dst_size;

        std::cout << "\n========== Comparison ==========\n";
        std::cout << "Total Bytes: " << dst_size << "\n";
        std::cout << "MAE: " << mae << "\n";
        std::cout << "Max Error: " << max_error << "\n";
        std::cout << "Different Bytes: " << diff_count << "\n";

        if (diff_count == 0)
        {
            std::cout << "PASS: Both buffers are identical!\n";
        }
        else
        {
            std::cout << "FAIL: Buffer data mismatch!\n";
            result = 1;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        result = 1;
    }


        // 7. 先释放 RGA 导入句柄
    if (rknn_handle)
        releasebuffer_handle(rknn_handle);

    if (dst_handle)
        releasebuffer_handle(dst_handle);

    if (src_handle)
        releasebuffer_handle(src_handle);

    // 再释放实际内存
    if (dst_fd >= 0 && dst_buf)
        dma_buf_free(dst_size, &dst_fd, dst_buf);

    if (src_fd >= 0 && src_buf)
        dma_buf_free(src_size, &src_fd, src_buf);

    if (mem)
        rknn_destroy_mem(ctx, mem);

    if (ctx)
        rknn_destroy(ctx);

    return result;
}