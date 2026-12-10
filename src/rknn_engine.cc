#include "rknn_engine.h"

#include <iostream>
#include <stdexcept>
#include <chrono>
RKNNEngine::RKNNEngine(const string &model_path)
{
    // 初始化rknn模型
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

InferenceTime RKNNEngine::infer(const cv::Mat &image)
{
    // 检查输入图像是否是空
    if (image.empty())
    {
        throw runtime_error("Input image is empty");
    }
    // 检查输入的图像类型
    if (image.type() != CV_8UC3)
    {
        throw runtime_error("Image invalid type");
    }
    // 获取输入张量属性
    auto &input_attr = input_attrs_[0];

    // 获取输入张量内存
    auto &input_mem = input_mems_[0];

    // 获取图像的h,w,c
    int h = image.rows;
    int w = image.cols;
    int c = image.channels();
    // 检查图像的h,w,c是否与输入张量属性匹配
    if (h != 320 || w != 320)
    {
        throw runtime_error("Image invalid size");
    }
    // 获取输入内存的虚拟地址
    auto *dst = static_cast<uint8_t *>(input_mem->virt_addr);
    // 获取输入张量的实际宽度步长
    int stride = input_attr.w_stride > 0 ? input_attr.w_stride : w;
    // 计算每行图像数据的字节数
    size_t row_bytes = w * c;

    // 计算每一行图像数据的字节数
    size_t stride_bytes = stride * c;
    // 检查目标内存是否够用
    if (stride_bytes * h > input_mem->size)
    {
        throw runtime_error("Input memory size is not enough");
    }

    // 开始计时
    auto t0 = chrono::steady_clock::now();


    // 逐行复制图像数据,处理stride对齐

    for (int y = 0; y < h; y++)
    {
        memcpy(dst + y * stride_bytes, image.ptr(y), row_bytes);
    }
    // 内存拷贝结束
    auto t1 = chrono::steady_clock::now();

    // 执行推理
    int ret = rknn_run(ctx_, nullptr);
    
    // 推理结束
    auto t2 = chrono::steady_clock::now();
    // 检查推理是否成功
    if (ret != RKNN_SUCC)
    {
        throw runtime_error("rknn_run failed" + to_string(ret));
    }
      InferenceTime time;

    // 计算内存拷贝耗时（ms）
    time.copy_ms =
        chrono::duration<double, milli>(t1 - t0).count();

    // 计算NPU推理调用耗时（ms）
    time.inference_ms =
        chrono::duration<double, milli>(t2 - t1).count();

    return time;
}

vector<float> RKNNEngine::get_output(uint32_t index) const
{
    // 检查输出索引是否有效
    if (index >= output_mems_.size())
    {
        throw runtime_error("Invalid output index out of range");
    }
    // 获取输出张量属性
    const auto &output_attr = output_attrs_[index];

    //获取对应的输出张量内存
    const auto &output_mem = output_mems_[index];

    // 检查输出内存是否有效
    if (!output_mem || !output_mem->virt_addr)
    {
        throw runtime_error("Output memory is null");
    }
    //检查输出是否为INT8仿射量化类型
    if (output_attr.type != RKNN_TENSOR_INT8 || output_attr.qnt_type != RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)
    {
        throw runtime_error("Output tensor type is not INT8 affine quantized");
    }
//检查内存大小是否足够
    if (output_mem->size < output_attr.size)
    {
        throw runtime_error("Output memory size is not enough");
    }

    //获取INT8数据的指针
    const auto *data = static_cast<const int8_t *>(output_mem->virt_addr);


    //用于保存反量化结果
    vector<float> output(output_attr.n_elems);

    //遍历输出张量，反量化数据
    for (uint32_t i = 0; i < output_attr.n_elems; i++)
    {
        output[i] = dequantize(data[i], output_attr.zp, output_attr.scale);
    }

    return output;
}

void RKNNEngine::query_model_info()
{
    // 查询模型输入输出数量
    int ret = rknn_query(
        ctx_,
        RKNN_QUERY_IN_OUT_NUM,
        &io_num_,
        sizeof(io_num_));
    if (ret != RKNN_SUCC)
    {
        throw runtime_error("rknn_query failed" + to_string(ret));
    }
    // 根据张量数据分配vector 空间
    input_attrs_.resize(io_num_.n_input);
    output_attrs_.resize(io_num_.n_output);

    // 查询模型输入输出张量属性
    for (uint32_t i = 0; i < io_num_.n_input; i++)
    {
        input_attrs_[i].index = i;
        ret = rknn_query(
            ctx_,
            RKNN_QUERY_INPUT_ATTR,
            &input_attrs_[i],
            sizeof(input_attrs_[i]));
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
            ctx_,
            RKNN_QUERY_OUTPUT_ATTR,
            &output_attrs_[i],
            sizeof(output_attrs_[i]));

        if (ret != RKNN_SUCC)
        {
            throw runtime_error("Query output attr failed: " + to_string(ret));
        }
    }
}

void RKNNEngine::init_memory()
{

    // 根据输入输出张量属性调整vector 空间
    input_mems_.resize(io_num_.n_input, nullptr);
    output_mems_.resize(io_num_.n_output, nullptr);
    // 输入张量
    for (uint32_t i = 0; i < io_num_.n_input; i++)
    {
        // 获取当前输入的张量属性
        auto &attr = input_attrs_[i];

        // 设置输入的数据类型为UINT8
        attr.type = RKNN_TENSOR_UINT8;

        // 设置数据分布 为NHWC
        // N：批次，H：高度，W：宽度，C：通道
        attr.fmt = RKNN_TENSOR_NHWC;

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
    //根据零点和缩放因子反量化
    // 先将INT8数据转换为INT32数据，再减去零点，最后乘以缩放因子
    return ((static_cast<int32_t>(value) - zp) * scale);
}
