#include <iostream>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>

#include <opencv2/opencv.hpp>

#include "rknn_api.h"
#include "im2d.hpp"
#include "dma_alloc.h"

// DMA 缓冲区
struct DMABuffer
{
    int fd = -1;
    void *data = nullptr;
    int size = 0;

    rga_buffer_handle_t handle = 0;
    rga_buffer_t image{};
};

// 初始化 CMA 缓冲区
void init_buffer(
    DMABuffer &buffer,
    int width,
    int height,
    int format)
{
    buffer.size = width * height * 3;

    int ret = dma_buf_alloc(
        RV1106_CMA_HEAP_PATH,
        buffer.size,
        &buffer.fd,
        &buffer.data);

    if (ret != 0)
        throw std::runtime_error("CMA alloc failed");

    buffer.handle = importbuffer_fd(
        buffer.fd,
        buffer.size);

    if (!buffer.handle)
        throw std::runtime_error("RGA import failed");

    buffer.image = wrapbuffer_handle(
        buffer.handle,
        width,
        height,
        format);
}

// 释放 CMA 缓冲区
void release_buffer(DMABuffer &buffer)
{
    if (buffer.handle)
        releasebuffer_handle(buffer.handle);

    if (buffer.fd >= 0 && buffer.data)
        dma_buf_free(
            buffer.size,
            &buffer.fd,
            buffer.data);

    buffer = DMABuffer{};
}

// 比较 INT8 原始输出
bool compare_output(
    const std::vector<int8_t> &a,
    const std::vector<int8_t> &b,
    const char *name)
{
    if (a.empty() || a.size() != b.size())
        return false;

    uint64_t sum_error = 0;
    int max_error = 0;
    size_t diff_count = 0;

    for (size_t i = 0; i < a.size(); ++i)
    {
        int error = std::abs(
            static_cast<int>(a[i]) -
            static_cast<int>(b[i]));

        sum_error += error;
        max_error = std::max(max_error, error);

        if (error != 0)
            ++diff_count;
    }

    double mae =
        static_cast<double>(sum_error) / a.size();

    std::cout << "\n========== "
              << name << " ==========\n";

    std::cout << "Elements: " << a.size() << "\n";
    std::cout << "MAE (INT8): " << mae << "\n";
    std::cout << "Max Error (INT8): " << max_error << "\n";
    std::cout << "Different Elements: "
              << diff_count << "\n";

    return diff_count == 0;
}

int main()
{
    // ========================================
    // 1. 读取图像
    // ========================================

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
    const int dst_size = dst_w * dst_h * 3;

    // ========================================
    // 2. 计算 Letterbox 参数
    // ========================================

    float scale = std::min(
        static_cast<float>(dst_w) / src.cols,
        static_cast<float>(dst_h) / src.rows);

    int resize_w = std::round(src.cols * scale);
    int resize_h = std::round(src.rows * scale);

    int pad_w = dst_w - resize_w;
    int pad_h = dst_h - resize_h;

    int left = pad_w / 2;
    int right = pad_w - left;

    int top = pad_h / 2;
    int bottom = pad_h - top;

    std::cout << "\n========== Letterbox Info ==========\n";

    std::cout << "Source: "
              << src.cols << " x " << src.rows << "\n";

    std::cout << "Resize: "
              << resize_w << " x " << resize_h << "\n";

    std::cout << "Target: "
              << dst_w << " x " << dst_h << "\n";

    std::cout << "Scale: " << scale << "\n";

    std::cout << "Padding: "
              << "top=" << top
              << ", bottom=" << bottom
              << ", left=" << left
              << ", right=" << right << "\n";

    // RKNN 资源
    rknn_context ctx = 0;
    rknn_tensor_mem *input_mem = nullptr;

    std::vector<rknn_tensor_attr> output_attrs;
    std::vector<rknn_tensor_mem *> output_mems;

    // CMA 缓冲区
    DMABuffer src_buffer;
    DMABuffer resize_buffer;
    DMABuffer dst_buffer;

    // RKNN 输入内存对应的 RGA 句柄
    rga_buffer_handle_t rknn_handle = 0;

    int result = 0;

    try
    {
        // ========================================
        // 3. 初始化 RKNN
        // ========================================

        int ret = rknn_init(
            &ctx,
            (void *)"models/yolov5_face_split.rknn",
            0,
            0,
            nullptr);

        if (ret != RKNN_SUCC)
            throw std::runtime_error("RKNN init failed");

        rknn_input_output_num io_num{};

        ret = rknn_query(
            ctx,
            RKNN_QUERY_IN_OUT_NUM,
            &io_num,
            sizeof(io_num));

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Query IO number failed");

        if (io_num.n_input != 1 || io_num.n_output != 2)
            throw std::runtime_error("Unexpected IO number");

        // ========================================
        // 4. 查询并绑定输入内存
        // ========================================

        rknn_tensor_attr input_attr{};
        input_attr.index = 0;

        ret = rknn_query(
            ctx,
            RKNN_QUERY_INPUT_ATTR,
            &input_attr,
            sizeof(input_attr));

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Query input failed");

        if (input_attr.n_dims != 4 ||
            input_attr.fmt != RKNN_TENSOR_NHWC ||
            input_attr.dims[0] != 1 ||
            input_attr.dims[1] != dst_h ||
            input_attr.dims[2] != dst_w ||
            input_attr.dims[3] != 3 ||
            input_attr.size_with_stride != dst_size ||
            (input_attr.w_stride != 0 &&
             input_attr.w_stride != dst_w))
        {
            throw std::runtime_error("Unexpected input layout");
        }

        input_mem = rknn_create_mem(
            ctx,
            input_attr.size_with_stride);

        if (!input_mem)
            throw std::runtime_error("Input alloc failed");

        if (input_mem->fd < 0 ||
            input_mem->offset != 0 ||
            input_mem->size < dst_size ||
            !input_mem->virt_addr)
        {
            throw std::runtime_error("Invalid input memory");
        }

        // RGA 输出为 RGB888 UINT8
        input_attr.type = RKNN_TENSOR_UINT8;
        input_attr.fmt = RKNN_TENSOR_NHWC;
        input_attr.pass_through = 0;
        input_attr.h_stride = 0;

        ret = rknn_set_io_mem(
            ctx,
            input_mem,
            &input_attr);

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Bind input failed");

        std::cout << "\n========== Input Memory ==========\n";
        std::cout << "FD: " << input_mem->fd << "\n";
        std::cout << "Offset: " << input_mem->offset << "\n";
        std::cout << "Size: " << input_mem->size << "\n";

        // ========================================
        // 5. 分配并绑定输出内存
        // ========================================

        output_attrs.resize(io_num.n_output);
        output_mems.resize(io_num.n_output, nullptr);

        std::cout << "\n========== Output Memory ==========\n";

        for (uint32_t i = 0; i < io_num.n_output; ++i)
        {
            auto &attr = output_attrs[i];

            attr.index = i;

            ret = rknn_query(
                ctx,
                RKNN_QUERY_OUTPUT_ATTR,
                &attr,
                sizeof(attr));

            if (ret != RKNN_SUCC)
                throw std::runtime_error("Query output failed");

            if (attr.type != RKNN_TENSOR_INT8)
                throw std::runtime_error("Output is not INT8");

            uint32_t size = attr.size_with_stride;

            if (size == 0)
                size = attr.size;

            if (size != attr.n_elems)
                throw std::runtime_error("Unexpected output stride");

            output_mems[i] = rknn_create_mem(ctx, size);

            if (!output_mems[i])
                throw std::runtime_error("Output alloc failed");

            if (!output_mems[i]->virt_addr ||
                output_mems[i]->fd < 0 ||
                output_mems[i]->size < size)
            {
                throw std::runtime_error("Invalid output memory");
            }

            ret = rknn_set_io_mem(
                ctx,
                output_mems[i],
                &attr);

            if (ret != RKNN_SUCC)
                throw std::runtime_error("Bind output failed");

            std::cout << "Output " << i
                      << ", Elements: " << attr.n_elems
                      << ", Scale: " << attr.scale
                      << ", ZP: " << attr.zp
                      << "\n";
        }

        // ========================================
        // 6. 分配 CMA 缓冲区
        // ========================================

        // 原始 BGR 图像
        init_buffer(
            src_buffer,
            src.cols,
            src.rows,
            RK_FORMAT_BGR_888);

        // Resize + CvtColor 后的 RGB 图像
        init_buffer(
            resize_buffer,
            resize_w,
            resize_h,
            RK_FORMAT_RGB_888);

        // 普通拷贝组的 Letterbox 输出
        init_buffer(
            dst_buffer,
            dst_w,
            dst_h,
            RK_FORMAT_RGB_888);

        // CPU 写入源图像
        if (dma_sync_device_to_cpu(src_buffer.fd) != 0)
            throw std::runtime_error("Source sync START failed");

        std::memcpy(
            src_buffer.data,
            src.data,
            src_buffer.size);

        if (dma_sync_cpu_to_device(src_buffer.fd) != 0)
            throw std::runtime_error("Source sync END failed");

        // ========================================
        // 7. 将 RKNN 内存导入 RGA
        // ========================================

        rknn_handle = importbuffer_fd(
            input_mem->fd,
            input_mem->size);

        if (!rknn_handle)
            throw std::runtime_error("RKNN import failed");

        rga_buffer_t rknn_img = wrapbuffer_handle(
            rknn_handle,
            dst_w,
            dst_h,
            RK_FORMAT_RGB_888);

        // 检查 Resize 参数
        if (imcheck(
                src_buffer.image,
                resize_buffer.image,
                {},
                {}) != IM_STATUS_NOERROR)
        {
            throw std::runtime_error("Resize imcheck failed");
        }

        // ========================================
        // 8. 定义 Letterbox 预处理函数
        // ========================================

        auto letterbox = [&](rga_buffer_t &dst_img)
        {
            // Resize + BGR 转 RGB
            if (imresize(
                    src_buffer.image,
                    resize_buffer.image) != IM_STATUS_SUCCESS)
            {
                throw std::runtime_error("RGA resize failed");
            }

            // 如果不需要 Padding，则直接复制到目标
            if (pad_w == 0 && pad_h == 0)
            {
                if (imcopy(
                        resize_buffer.image,
                        dst_img) != IM_STATUS_SUCCESS)
                {
                    throw std::runtime_error("RGA copy failed");
                }
            }
            else
            {
                // Padding，填充值为 114
                if (immakeBorder(
                        resize_buffer.image,
                        dst_img,
                        top,
                        bottom,
                        left,
                        right,
                        IM_BORDER_CONSTANT,
                        0x72727272) != IM_STATUS_SUCCESS)
                {
                    throw std::runtime_error("RGA padding failed");
                }
            }
        };

        // ========================================
        // 9. 定义推理函数
        // ========================================

        auto run_inference = [&]()
        {
            int ret = rknn_run(ctx, nullptr);

            if (ret != RKNN_SUCC)
                throw std::runtime_error("RKNN run failed");

            std::vector<std::vector<int8_t>> outputs(
                io_num.n_output);

            for (uint32_t i = 0; i < io_num.n_output; ++i)
            {
                auto *mem = output_mems[i];

                outputs[i].resize(output_attrs[i].n_elems);

                // CPU 读取输出前同步 Cache
                if (dma_sync_device_to_cpu(mem->fd) != 0)
                {
                    throw std::runtime_error(
                        "Output sync START failed");
                }

                std::memcpy(
                    outputs[i].data(),
                    mem->virt_addr,
                    output_attrs[i].n_elems);

                if (dma_sync_cpu_to_device(mem->fd) != 0)
                {
                    throw std::runtime_error(
                        "Output sync END failed");
                }
            }

            return outputs;
        };

        // ========================================
        // 10. 对照组：Letterbox + memcpy + NPU
        // ========================================

        std::cout << "\n========== Copy Inference ==========\n";

        // RGA 写入普通 CMA 内存
        letterbox(dst_buffer.image);

        // CPU 读取 CMA 内存
        if (dma_sync_device_to_cpu(dst_buffer.fd) != 0)
            throw std::runtime_error("CMA sync START failed");

        // CPU 写入 RKNN 内存
        if (dma_sync_device_to_cpu(input_mem->fd) != 0)
        {
            dma_sync_cpu_to_device(dst_buffer.fd);

            throw std::runtime_error("Input sync START failed");
        }

        // 中间 CPU 拷贝
        std::memcpy(
            input_mem->virt_addr,
            dst_buffer.data,
            dst_size);

        int sync1 = dma_sync_cpu_to_device(input_mem->fd);
        int sync2 = dma_sync_cpu_to_device(dst_buffer.fd);

        if (sync1 != 0 || sync2 != 0)
            throw std::runtime_error("Input sync END failed");

        auto copy_outputs = run_inference();

        std::cout << "Copy inference success\n";

        // ========================================
        // 11. 干扰推理：覆盖输入和输出
        // ========================================

        std::cout << "\n========== Black Image Inference ==========\n";

        if (dma_sync_device_to_cpu(input_mem->fd) != 0)
            throw std::runtime_error("Input sync START failed");

        std::memset(
            input_mem->virt_addr,
            0,
            dst_size);

        if (dma_sync_cpu_to_device(input_mem->fd) != 0)
            throw std::runtime_error("Input sync END failed");

        auto black_outputs = run_inference();

        if (black_outputs == copy_outputs)
            throw std::runtime_error("Black image outputs unchanged");

        std::cout << "Black image inference success\n";

        // ========================================
        // 12. 实验组：Letterbox Zero-Copy + NPU
        // ========================================

        std::cout << "\n========== Zero-Copy Inference ==========\n";

        // Padding 直接写入 RKNN 输入内存
        letterbox(rknn_img);

        // 不读取输入内存，不执行 CPU memcpy
        auto zero_copy_outputs = run_inference();

        std::cout << "Zero-copy inference success\n";

        // ========================================
        // 13. 比较推理输出
        // ========================================

        bool boxes_equal = compare_output(
            copy_outputs[0],
            zero_copy_outputs[0],
            "Boxes");

        bool scores_equal = compare_output(
            copy_outputs[1],
            zero_copy_outputs[1],
            "Scores");

        if (boxes_equal && scores_equal)
        {
            std::cout
                << "\nPASS: Letterbox zero-copy verified!\n";
        }
        else
        {
            std::cout
                << "\nFAIL: Inference output mismatch!\n";

            result = 1;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "\nError: " << e.what() << "\n";

        result = 1;
    }

    // ========================================
    // 14. 释放资源
    // ========================================

    // 先解除 RGA 对 RKNN 内存的引用
    if (rknn_handle)
        releasebuffer_handle(rknn_handle);

    // 释放 CMA 内存
    release_buffer(dst_buffer);
    release_buffer(resize_buffer);
    release_buffer(src_buffer);

    // 释放 RKNN 输出内存
    for (auto *mem : output_mems)
    {
        if (mem)
            rknn_destroy_mem(ctx, mem);
    }

    // 释放 RKNN 输入内存
    if (input_mem)
        rknn_destroy_mem(ctx, input_mem);

    // 销毁 RKNN 上下文
    if (ctx)
        rknn_destroy(ctx);

    return result;
}