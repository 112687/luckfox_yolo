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

// 比较两组 INT8 原始输出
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

    std::cout << "\n========== " << name
              << " ==========\n";

    std::cout << "Elements: " << a.size() << "\n";
    std::cout << "MAE (INT8): " << mae << "\n";
    std::cout << "Max Error (INT8): " << max_error << "\n";
    std::cout << "Different Elements: " << diff_count << "\n";

    return diff_count == 0;
}

int main()
{
    // ========================================
    // 1. 读取源图像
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

    const int src_size = src.cols * src.rows * 3;
    const int dst_size = dst_w * dst_h * 3;

    // RKNN 相关资源
    rknn_context ctx = 0;
    rknn_tensor_mem *mem = nullptr;

    std::vector<rknn_tensor_attr> output_attrs;
    std::vector<rknn_tensor_mem *> output_mems;

    // CMA 内存资源
    int src_fd = -1;
    int dst_fd = -1;

    void *src_buf = nullptr;
    void *dst_buf = nullptr;

    // RGA 内存句柄
    rga_buffer_handle_t src_handle = 0;
    rga_buffer_handle_t dst_handle = 0;
    rga_buffer_handle_t rknn_handle = 0;

    int result = 0;

    try
    {
        // ========================================
        // 2. 初始化 RKNN
        // ========================================

        int ret = rknn_init(
            &ctx,
            (void *)"models/yolov5_face_split.rknn",
            0,
            0,
            nullptr);

        if (ret != RKNN_SUCC)
            throw std::runtime_error("RKNN init failed");

        // 查询输入输出数量
        rknn_input_output_num io_num{};

        ret = rknn_query(
            ctx,
            RKNN_QUERY_IN_OUT_NUM,
            &io_num,
            sizeof(io_num));

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Query IO number failed");

        std::cout << "\n========== Model Info ==========\n";
        std::cout << "Input Number: " << io_num.n_input << "\n";
        std::cout << "Output Number: " << io_num.n_output << "\n";

        if (io_num.n_input != 1 || io_num.n_output != 2)
            throw std::runtime_error("Unexpected IO number");

        // ========================================
        // 3. 查询输入属性
        // ========================================

        rknn_tensor_attr attr{};
        attr.index = 0;

        ret = rknn_query(
            ctx,
            RKNN_QUERY_INPUT_ATTR,
            &attr,
            sizeof(attr));

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Query input failed");

        // 检查输入布局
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

        // ========================================
        // 4. 分配并绑定 RKNN 输入内存
        // ========================================

        mem = rknn_create_mem(
            ctx,
            attr.size_with_stride);

        if (!mem)
            throw std::runtime_error("RKNN alloc failed");

        if (mem->fd < 0 ||
            mem->offset != 0 ||
            mem->size < dst_size ||
            !mem->virt_addr)
        {
            throw std::runtime_error("Invalid RKNN memory");
        }

        // RGA 输出 RGB888，使用 UINT8 输入
        attr.type = RKNN_TENSOR_UINT8;
        attr.fmt = RKNN_TENSOR_NHWC;
        attr.pass_through = 0;
        attr.h_stride = 0;

        ret = rknn_set_io_mem(ctx, mem, &attr);

        if (ret != RKNN_SUCC)
            throw std::runtime_error("Bind input memory failed");

        std::cout << "\n========== Input Memory ==========\n";
        std::cout << "FD: " << mem->fd << "\n";
        std::cout << "Offset: " << mem->offset << "\n";
        std::cout << "Size: " << mem->size << "\n";

        // ========================================
        // 5. 分配并绑定 RKNN 输出内存
        // ========================================

        output_attrs.resize(io_num.n_output);
        output_mems.resize(io_num.n_output, nullptr);

        std::cout << "\n========== Output Memory ==========\n";

        for (uint32_t i = 0; i < io_num.n_output; ++i)
        {
            auto &out_attr = output_attrs[i];

            out_attr.index = i;

            ret = rknn_query(
                ctx,
                RKNN_QUERY_OUTPUT_ATTR,
                &out_attr,
                sizeof(out_attr));

            if (ret != RKNN_SUCC)
                throw std::runtime_error("Query output failed");

            // 当前模型输出为 INT8
            if (out_attr.type != RKNN_TENSOR_INT8)
                throw std::runtime_error("Output is not INT8");

            uint32_t size = out_attr.size_with_stride;

            if (size == 0)
                size = out_attr.size;

            std::cout << "Output " << i
                      << ", Elements: " << out_attr.n_elems
                      << ", Size: " << size
                      << ", Scale: " << out_attr.scale
                      << ", ZP: " << out_attr.zp
                      << "\n";

            // 本次实验仅处理连续 INT8 输出
            if (size != out_attr.n_elems)
                throw std::runtime_error("Unexpected output stride");

            output_mems[i] = rknn_create_mem(ctx, size);

            if (!output_mems[i])
                throw std::runtime_error("Alloc output failed");

            if (!output_mems[i]->virt_addr ||
                output_mems[i]->fd < 0 ||
                output_mems[i]->size < size)
            {
                throw std::runtime_error("Invalid output memory");
            }

            ret = rknn_set_io_mem(
                ctx,
                output_mems[i],
                &out_attr);

            if (ret != RKNN_SUCC)
                throw std::runtime_error("Bind output failed");
        }

        // ========================================
        // 6. 分配 CMA 内存
        // ========================================

        // 源图像 CMA 内存
        ret = dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            src_size,
            &src_fd,
            &src_buf);

        if (ret != 0)
            throw std::runtime_error("Source CMA alloc failed");

        // 普通拷贝组目标 CMA 内存
        ret = dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            dst_size,
            &dst_fd,
            &dst_buf);

        if (ret != 0)
            throw std::runtime_error("Destination CMA alloc failed");

        // CPU 写入源图像前同步
        if (dma_sync_device_to_cpu(src_fd) != 0)
            throw std::runtime_error("Source sync START failed");

        std::memcpy(src_buf, src.data, src_size);

        // CPU 写入完成后同步
        if (dma_sync_cpu_to_device(src_fd) != 0)
            throw std::runtime_error("Source sync END failed");

        // ========================================
        // 7. 将 DMA-BUF 导入 RGA
        // ========================================

        src_handle = importbuffer_fd(
            src_fd,
            src_size);

        dst_handle = importbuffer_fd(
            dst_fd,
            dst_size);

        rknn_handle = importbuffer_fd(
            mem->fd,
            mem->size);

        if (!src_handle || !dst_handle || !rknn_handle)
            throw std::runtime_error("RGA import failed");

        // 源图像：BGR888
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

        // 实验组：RKNN 输入内存
        rga_buffer_t rknn_img = wrapbuffer_handle(
            rknn_handle,
            dst_w,
            dst_h,
            RK_FORMAT_RGB_888);

        // 检查 RGA 参数
        if (imcheck(src_img, dst_img, {}, {}) != IM_STATUS_NOERROR ||
            imcheck(src_img, rknn_img, {}, {}) != IM_STATUS_NOERROR)
        {
            throw std::runtime_error("RGA imcheck failed");
        }

        // ========================================
        // 8. 定义推理函数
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
                auto *out_mem = output_mems[i];

                // 提前分配空间，避免同步期间分配内存
                outputs[i].resize(output_attrs[i].n_elems);

                // CPU 读取输出前同步 Cache
                if (dma_sync_device_to_cpu(out_mem->fd) != 0)
                {
                    throw std::runtime_error(
                        "Output sync START failed");
                }

                // 保存原始 INT8 输出
                std::memcpy(
                    outputs[i].data(),
                    out_mem->virt_addr,
                    output_attrs[i].n_elems);

                // CPU 访问结束
                if (dma_sync_cpu_to_device(out_mem->fd) != 0)
                {
                    throw std::runtime_error(
                        "Output sync END failed");
                }
            }

            return outputs;
        };

        // ========================================
        // 9. 对照组：RGA + memcpy + NPU
        // ========================================

        std::cout << "\n========== Copy Inference ==========\n";

        // RGA 写入普通 CMA 内存
        if (imresize(src_img, dst_img) != IM_STATUS_SUCCESS)
            throw std::runtime_error("CMA resize failed");

        // CPU 读取 CMA 内存前同步
        if (dma_sync_device_to_cpu(dst_fd) != 0)
            throw std::runtime_error("CMA sync START failed");

        // CPU 写入 RKNN 内存前同步
        if (dma_sync_device_to_cpu(mem->fd) != 0)
        {
            dma_sync_cpu_to_device(dst_fd);

            throw std::runtime_error("RKNN sync START failed");
        }

        // CPU 拷贝图像到 RKNN 输入内存
        std::memcpy(
            mem->virt_addr,
            dst_buf,
            dst_size);

        // CPU 访问结束
        int sync1 = dma_sync_cpu_to_device(mem->fd);
        int sync2 = dma_sync_cpu_to_device(dst_fd);

        if (sync1 != 0 || sync2 != 0)
            throw std::runtime_error("Input sync END failed");

        // 执行普通拷贝推理
        auto copy_outputs = run_inference();

        std::cout << "Copy inference success\n";

        // ========================================
        // 10. 干扰推理：覆盖原有输入和输出
        // ========================================

        std::cout << "\n========== Black Image Inference ==========\n";

        if (dma_sync_device_to_cpu(mem->fd) != 0)
            throw std::runtime_error("Input sync START failed");

        // 使用纯黑图像覆盖原有输入
        std::memset(
            mem->virt_addr,
            0,
            dst_size);

        if (dma_sync_cpu_to_device(mem->fd) != 0)
            throw std::runtime_error("Input sync END failed");

        auto black_outputs = run_inference();

        // 确保模型输出确实发生变化
        if (black_outputs == copy_outputs)
        {
            throw std::runtime_error(
                "Black image outputs unchanged");
        }

        std::cout << "Black image inference success\n";

        // ========================================
        // 11. 实验组：RGA Zero-Copy + NPU
        // ========================================

        std::cout << "\n========== Zero-Copy Inference ==========\n";

        // RGA 直接写入 RKNN 输入内存
        if (imresize(src_img, rknn_img) != IM_STATUS_SUCCESS)
            throw std::runtime_error("RKNN resize failed");

        // 不读取共享输入内存
        // 不执行 CPU memcpy
        // 同步 RGA 操作完成后直接启动 NPU
        auto zero_copy_outputs = run_inference();

        std::cout << "Zero-copy inference success\n";

        // ========================================
        // 12. 比较两组推理输出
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
                << "\nPASS: Zero-copy inference verified!\n";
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
    // 13. 释放资源
    // ========================================

    // 先释放 RGA 导入句柄
    if (rknn_handle)
        releasebuffer_handle(rknn_handle);

    if (dst_handle)
        releasebuffer_handle(dst_handle);

    if (src_handle)
        releasebuffer_handle(src_handle);

    // 释放 CMA 内存
    if (dst_fd >= 0 && dst_buf)
        dma_buf_free(dst_size, &dst_fd, dst_buf);

    if (src_fd >= 0 && src_buf)
        dma_buf_free(src_size, &src_fd, src_buf);

    // 释放 RKNN 输出内存
    for (auto *out_mem : output_mems)
    {
        if (out_mem)
            rknn_destroy_mem(ctx, out_mem);
    }

    // 释放 RKNN 输入内存
    if (mem)
        rknn_destroy_mem(ctx, mem);

    // 销毁 RKNN 上下文
    if (ctx)
        rknn_destroy(ctx);

    return result;
}