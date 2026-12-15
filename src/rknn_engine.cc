#include "rknn_engine.h"

#include <iostream>
#include <stdexcept>
#include <chrono>
#include <cstring>
#include "dma_alloc.h"
RKNNEngine::RKNNEngine(const string &model_path)
{
    // 初始化rknn模型,加载模型并创建 ctx_
    int ret = rknn_init(&ctx_, const_cast<char *>(model_path.c_str()), 0, 0, nullptr);
    if (ret != RKNN_SUCC)
    {
        throw runtime_error("rknn_init failed" + to_string(ret));
    }
    try
    {
        cerr << "[DEBUG] Start query_model_info" << endl;

        // 查询模型属性
        query_model_info();

        cerr << "[DEBUG] query_model_info OK" << endl;
        cerr << "[DEBUG] Start init_memory" << endl;

        // 分配并绑定内存
        init_memory();

        cerr << "[DEBUG] init_memory OK" << endl;
    }
    catch (...)
    {
        // 释放所有内存
        release_memory();
        // 构造失败时主动释放资源
        rknn_destroy(ctx_);

        throw;
    }
}
RKNNEngine::~RKNNEngine()
{ // 释放所有内存
    release_memory();
    rknn_destroy(ctx_);
}

/**
 * @brief 单图的cpu零拷贝推理接口
 *
 * @param image 输入图像 320x320x3
 * @return InferenceTime 推理耗时
 * */
InferenceTime RKNNEngine::infer(const cv::Mat &image)
{ //   单图的cpu零拷贝推理接口
    // 检查输入图像
    if (image.empty())
    {
        throw runtime_error("Input image is empty");
    }

    if (image.type() != CV_8UC3)
    {
        throw runtime_error("Image invalid type");
    }

    // 获取输入张量属性和内存
    auto &input_attr = input_attrs_[0]; // shape ,stride,fmt...
    auto &input_mem = input_mems_[0];   // virt_addr,size,fd,offset...

    int h = image.rows;
    int w = image.cols;
    int c = image.channels();

    if (h != 320 || w != 320)
    {
        throw runtime_error("Image invalid size");
    }

    auto *dst =
        static_cast<uint8_t *>(input_mem->virt_addr); // 输入可访问的cpu内存虚拟地址

    int stride =
        input_attr.w_stride > 0 ? input_attr.w_stride : w; // stride 为0时，默认使用图像宽度

    size_t row_bytes = w * c;
    size_t stride_bytes = stride * c;

    if (stride_bytes * h > input_mem->size)
    {
        throw runtime_error("Input memory size is not enough");
    }

    // 开始输入数据传输计时
    auto t0 = chrono::steady_clock::now();

    // CPU 写入内存前进行 Cache 同步 // ① CPU 写之前，让 D-Cache 失效（确保能看到 DMA 最近的写入）
    if (dma_sync_device_to_cpu(input_mem->fd) != 0)
    {
        throw runtime_error("Input sync START failed");
    }

    // 逐行复制，处理 stride 对齐 存入输入内存
    for (int y = 0; y < h; y++)
    {
        memcpy(
            dst + y * stride_bytes, // 输入内存地址 + 行索引 * stride 字节数
            image.ptr(y),           // 输入图像指针 + 行索引 * w * c
            row_bytes);             // 复制 w * c 字节数
    }

    // CPU 写入完成后进行 Cache 同步
    // ③ CPU 写完后，Clean D-Cache（让 NPU/DMA 能看到 CPU 刚写的数据）
    if (dma_sync_cpu_to_device(input_mem->fd) != 0)
    {
        throw runtime_error("Input sync END failed");
    }

    auto t1 = chrono::steady_clock::now();

    InferenceTime time = infer_zero_copy();

    // 输入数据传输耗时（包含 Cache 同步）
    time.copy_ms =
        chrono::duration<double, milli>(t1 - t0).count();

    return time;
}
const rknn_tensor_mem *RKNNEngine::get_input_mem() const
{ /**
   * 维度数：4
   * 布局：NHWC
   * 类型：UINT8
   * 形状：[1, 320, 320, 3]
   * 宽度步长：0 或 320
   * 带步长的张量大小：320 × 320 × 3 字节
   * DMA-BUF：fd 有效，offset 为 0 */
    // 检查输入内存是否有效
    if (input_mems_.empty() || !input_mems_[0])
    {
        throw runtime_error("Input memory is null");
    }

    const auto *mem = input_mems_[0];
    const auto &attr = input_attrs_[0];

    // 检查共享内存属性
    if (mem->fd < 0 || mem->offset != 0)
    {
        throw runtime_error("Invalid input DMA-BUF");
    }

    // 检查输入张量布局
    if (attr.n_dims != 4 ||
        attr.fmt != RKNN_TENSOR_NHWC ||
        attr.type != RKNN_TENSOR_UINT8 ||
        attr.dims[0] != 1 ||
        attr.dims[1] != 320 ||
        attr.dims[2] != 320 ||
        attr.dims[3] != 3 ||
        (attr.w_stride != 0 && attr.w_stride != 320) ||
        attr.size_with_stride != 320 * 320 * 3 ||
        mem->size < 320 * 320 * 3)
    {
        throw runtime_error("Unsupported zero-copy input layout");
    }

    return mem;
}

InferenceTime RKNNEngine::infer_zero_copy()
{
    // 开始推理计时
    auto t0 = chrono::steady_clock::now();
    
    // 直接执行 NPU 推理
    int ret = rknn_run(ctx_, nullptr);

    // 推理结束
    auto t1 = chrono::steady_clock::now();

    if (ret != RKNN_SUCC)
    {
        throw runtime_error(
            "rknn_run failed: " + to_string(ret));
    }

    InferenceTime time;

    // 零拷贝不需要 CPU 输入内存拷贝
    time.copy_ms = 0.0;

    // NPU 推理调用耗时
    time.inference_ms =
        chrono::duration<double, milli>(t1 - t0).count();

    return time;
}
vector<float> RKNNEngine::get_output(
    uint32_t index,
    const vector<size_t> *indices) const
{
    // 检查输出索引
    if (index >= output_mems_.size())
    {
        throw runtime_error("Invalid output index");
    }

    const auto &output_attr = output_attrs_[index];
    const auto &output_mem = output_mems_[index];

    // 检查输出内存
    if (!output_mem || !output_mem->virt_addr ||
        output_mem->fd < 0)
    {
        throw runtime_error("Invalid output memory");
    }

    // 检查量化类型
    if (output_attr.type != RKNN_TENSOR_INT8 ||
        output_attr.qnt_type !=
            RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
    {
        throw runtime_error("Invalid output tensor type");
    }

    // 检查输出内存布局
    if (output_mem->size < output_attr.n_elems ||
        output_attr.size != output_attr.n_elems ||
        (output_attr.size_with_stride != 0 &&
         output_attr.size_with_stride != output_attr.n_elems))
    {
        throw runtime_error("Unsupported output memory layout");
    }

    size_t channels = 1;
    size_t n = output_attr.n_elems;
    size_t k = n;

    // 按需反量化
    if (indices != nullptr)
    {
        // 检查张量形状：[1, C, N]
        if (output_attr.n_dims != 3 ||
            output_attr.dims[0] != 1)
        {
            throw runtime_error("Invalid selective output shape");
        }

        channels = output_attr.dims[1];
        n = output_attr.dims[2];
        k = indices->size();

        if (channels == 0 || n == 0 ||
            channels * n != output_attr.n_elems)
        {
            throw runtime_error("Invalid output dimensions");
        }

        // 提前检查原始候选框索引
        for (size_t i : *indices)
        {
            if (i >= n)
            {
                throw runtime_error("Invalid candidate index");
            }
        }

        // 没有候选框，不读取回归张量
        if (k == 0)
        {
            return {};
        }
    }

    // 分配压缩后的输出空间
    vector<float> output(channels * k);

    // CPU 读取前同步 Cache
    if (dma_sync_device_to_cpu(output_mem->fd) != 0)
    {
        throw runtime_error("Output sync START failed");
    }

    const auto *data =
        static_cast<const int8_t *>(output_mem->virt_addr);

    if (indices == nullptr)
    {
        // 全量反量化
        for (size_t i = 0; i < n; ++i)
        {
            output[i] = dequantize(
                data[i],
                output_attr.zp,
                output_attr.scale
            );
        }
    }
    else
    {
        // 按需反量化：[C, N] -> [C, K]
        for (size_t c = 0; c < channels; ++c)
        {
            for (size_t j = 0; j < k; ++j)
            {
                size_t i = (*indices)[j];

                output[c * k + j] = dequantize(
                    data[c * n + i],
                    output_attr.zp,
                    output_attr.scale
                );
            }
        }
    }

    // CPU 读取结束后同步
    if (dma_sync_cpu_to_device(output_mem->fd) != 0)
    {
        throw runtime_error("Output sync END failed");
    }

    return output;
}

void RKNNEngine::query_model_info()
{
    // 查询模型输入输出数量
    int ret = rknn_query(
        ctx_, // 模型上下文
        RKNN_QUERY_IN_OUT_NUM, // 查询类型
        &io_num_, // 输入输出数量
        sizeof(io_num_)); // 输入输出数量结构体大小
    if (ret != RKNN_SUCC)
    {
        throw runtime_error("rknn_query failed" + to_string(ret));
    }
    // 根据张量数据分配vector 空间
    input_attrs_.resize(io_num_.n_input);
    output_attrs_.resize(io_num_.n_output);

    // 查询模型输入张量属性
    for (uint32_t i = 0; i < io_num_.n_input; i++)
    {
        input_attrs_[i].index = i;
        ret = rknn_query(
            ctx_, // 模型上下文
            RKNN_QUERY_INPUT_ATTR, // 查询类型
            &input_attrs_[i], // 输入张量属性
            sizeof(input_attrs_[i])); // 输入张量属性结构体大小
        if (ret != RKNN_SUCC)
        {
            throw runtime_error("rknn_query failed" + to_string(ret));
        }
    }
    // 查询模型输出张量属性
    for (uint32_t i = 0; i < io_num_.n_output; i++)
    {
        output_attrs_[i].index = i;

        ret = rknn_query(
            ctx_, // 模型上下文
            RKNN_QUERY_OUTPUT_ATTR, // 查询类型
            &output_attrs_[i], // 输出张量属性
            sizeof(output_attrs_[i])); // 输出张量属性结构体大小

        if (ret != RKNN_SUCC)
        {
            throw runtime_error("rknn_query failed" + to_string(ret));
        }


        const auto &attr = output_attrs_[i];

    cout << "\nOutput Tensor " << i << endl;

    cout << "name: " << attr.name << endl;

    cout << "dims: [";

    for (uint32_t j = 0; j < attr.n_dims; j++)
    {
        cout << attr.dims[j];

        if (j + 1 < attr.n_dims)
        {
            cout << ", ";
        }
    }

    cout << "]" << endl;

    cout << "fmt: " << attr.fmt << endl;
    cout << "type: " << attr.type << endl;
    cout << "qnt_type: " << attr.qnt_type << endl;
    cout << "n_elems: " << attr.n_elems << endl;
    cout << "size: " << attr.size << endl;
    cout << "size_with_stride: "
        << attr.size_with_stride << endl;
    cout << "w_stride: " << attr.w_stride << endl;
    cout << "zp: " << attr.zp << endl;
    cout << "scale: " << attr.scale << endl;
    }

    



}

void RKNNEngine::init_memory()
{

    // 根据输入输出张量属性调整vector 空间
    input_mems_.resize(io_num_.n_input, nullptr);
    output_mems_.resize(io_num_.n_output, nullptr);

    // 输入张量 初始化内存
    for (uint32_t i = 0; i < io_num_.n_input; i++)
    {
        // 获取当前输入的张量属性
        auto &attr = input_attrs_[i];

        // 设置输入的数据类型为UINT8
        attr.type = RKNN_TENSOR_UINT8;

        // 设置数据分布 为NHWC
        // N：批次，H：高度，W：宽度，C：通道
        attr.fmt = RKNN_TENSOR_NHWC;

        // 允许 RKNN 进行必要的输入数据转换
        attr.pass_through = 0;

        // 高度步长等于实际高度
        attr.h_stride = 0;

        // 根据包含 stride 对齐的张量大小申请内存
        // size_with_stride 的单位为字节  
        input_mems_[i] = rknn_create_mem(
            ctx_,
            attr.size_with_stride);

        // 检查内存是否申请成功
        if (input_mems_[i] == nullptr)
        {
            throw runtime_error("rknn_create_mem failed" + to_string(i));
        }
        // 将申请的内存绑定到对应的输入张量
        // 后续可以通过 virt_addr 向该内存写入图像数据
        int ret = rknn_set_io_mem(
            ctx_,
            input_mems_[i],
            &attr);
        // 检查内存绑定是否成功
        if (ret != RKNN_SUCC)
        {
            throw runtime_error("rknn_set_io_mem failed" + to_string(ret));
        }
    }

    // ===============输出张量==================
    for (uint32_t i = 0; i < io_num_.n_output; i++)
    {
        // 获取当前输出的张量属性
        auto &attr = output_attrs_[i];

        // 保留查询得到的输出数据类型和量化属性
        // 为输出张量申请内存，用于存放 NPU 推理结果
        output_mems_[i] = rknn_create_mem(
            ctx_,
            attr.size_with_stride);

        // 检查内存是否申请成功
        if (output_mems_[i] == nullptr)
        {
            throw runtime_error("rknn_create_mem failed" + to_string(i));
        }
        // 将申请的内存绑定到对应的输出张量
        // 后续可以通过 virt_addr 从该内存读取推理结果
        int ret = rknn_set_io_mem(
            ctx_,
            output_mems_[i],
            &attr);
        // 检查内存绑定是否成功
        if (ret != RKNN_SUCC)
        {
            throw runtime_error("rknn_set_io_mem failed" + to_string(ret));
        }
    }
}
void RKNNEngine::release_memory()
{
    // 遍历所有输入张量内容
    for (auto &mem : input_mems_)
    {
        if (mem != nullptr)
        {
            // 通过rknn_destroy_mem释放内存
            rknn_destroy_mem(ctx_, mem);
            // 释放后将指针设为 nullptr
            mem = nullptr;
        }
    }
    // 遍历所有输出张量内容
    for (auto &mem : output_mems_)
    {
        if (mem != nullptr)
        {
            // 通过rknn_destroy_mem释放内存
            rknn_destroy_mem(ctx_, mem);
            // 释放后将指针设为 nullptr
            mem = nullptr;
        }
    }

    // 清空 vector 中保存的内存指针
    input_mems_.clear();
    output_mems_.clear();
}

float RKNNEngine::dequantize(int8_t value, int32_t zp, float scale) const
{
    // 根据零点和缩放因子反量化
    //  先将INT8数据转换为INT32数据，再减去零点，最后乘以缩放因子
    return ((static_cast<int32_t>(value) - zp) * scale);
}
