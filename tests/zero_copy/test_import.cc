#include <iostream>

#include "rknn_api.h"
#include "im2d.hpp"

int main()
{
    rknn_context ctx = 0;

    // 1. 初始化模型
    int ret = rknn_init(
        &ctx,
        (void *)"models/yolov5_face_split.rknn",
        0,
        0,
        nullptr);

    if (ret != RKNN_SUCC)
    {
        std::cerr << "RKNN init failed: " << ret << std::endl;
        return 1;
    }

    // 2. 查询模型输入属性
    rknn_tensor_attr attr{};
    attr.index = 0;

    ret = rknn_query(
        ctx,
        RKNN_QUERY_INPUT_ATTR,
        &attr,
        sizeof(attr));

    if (ret != RKNN_SUCC)
    {
        std::cerr << "Query input failed" << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    std::cout << "\n========== Input Attr ==========\n";

    std::cout << "Dims: ";
    for (uint32_t i = 0; i < attr.n_dims; ++i)
        std::cout << attr.dims[i] << " ";

    std::cout << std::endl;
    std::cout << "Format: " << attr.fmt << std::endl;
    std::cout << "Type: " << attr.type << std::endl;
    std::cout << "Size: " << attr.size << std::endl;
    std::cout << "Width Stride: " << attr.w_stride << std::endl;
    std::cout << "Size With Stride: "
              << attr.size_with_stride << std::endl;

    // 3. 申请 RKNN 内存
    uint32_t size = attr.size_with_stride;

    if (size == 0)
        size = attr.size;

    rknn_tensor_mem *mem = rknn_create_mem(ctx, size);

    if (mem == nullptr)
    {
        std::cerr << "Create memory failed" << std::endl;
        rknn_destroy(ctx);
        return 1;
    }

    // 4. 查看内存信息
    std::cout << "\n========== RKNN Memory ==========\n";

    std::cout << "Virtual Address: "
              << mem->virt_addr << std::endl;

    std::cout << "Physical Address: 0x"
              << std::hex << mem->phys_addr
              << std::dec << std::endl;

    std::cout << "FD: " << mem->fd << std::endl;
    std::cout << "Offset: " << mem->offset << std::endl;
    std::cout << "Size: " << mem->size << std::endl;
    std::cout << "Flags: " << mem->flags << std::endl;

    // 5. 检查 FD 和内存偏移
    if (mem->fd < 0 || mem->offset != 0)
    {
        std::cerr << "Invalid FD or unsupported offset"
                  << std::endl;

        rknn_destroy_mem(ctx, mem);
        rknn_destroy(ctx);
        return 1;
    }

    // 6. 将 RKNN 内存导入 RGA
    std::cout << "\n========== RGA Import ==========\n";

    rga_buffer_handle_t handle = importbuffer_fd(
        mem->fd,
        mem->size);

    if (!handle)
    {
        std::cerr << "RGA import RKNN memory failed"
                  << std::endl;

        rknn_destroy_mem(ctx, mem);
        rknn_destroy(ctx);
        return 1;
    }

    std::cout << "RGA Handle: " << handle << std::endl;
    std::cout << "RGA import RKNN memory success!"
              << std::endl;

    // 7. 释放资源
    releasebuffer_handle(handle);

    rknn_destroy_mem(ctx, mem);
    rknn_destroy(ctx);

    return 0;
}