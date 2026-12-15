#if !defined(RKNN_ENGINE_H)
#define RKNN_ENGINE_H

#include "rknn_api.h"
#include <string>
#include <vector>
#include <opencv2/core.hpp>
using namespace std;
struct InferenceTime
{
    double copy_ms = 0.0;       // 输入内存拷贝耗时
    double inference_ms = 0.0;  // NPU推理调用耗时
};

class RKNNEngine
{
public:
    RKNNEngine(const string &model_path);
    ~RKNNEngine();


    // 禁止拷贝
    RKNNEngine(const RKNNEngine &) = delete;
    RKNNEngine &operator=(const RKNNEngine &) = delete;


    // 接收预处理后的图像，执行 NPU 推理
    InferenceTime infer(const cv::Mat& image);

    //获取指定输出张量的反量化结果
    vector<float> get_output(
    uint32_t index,
    const vector<size_t> *indices = nullptr
) const;


    // 获取输入张量内存（不转移内存所有权）
    const rknn_tensor_mem *get_input_mem() const;

    // 执行零拷贝推理
    InferenceTime infer_zero_copy();

private:
    rknn_context ctx_ = 0;  // RKNN 上下文句柄 ,用于标识ctx_ 本身实际上只是一个占用 4 字节的无符号整数句柄

    // 模型输入 输出张量数量
    rknn_input_output_num io_num_{};

    // 输入输出张量属性  包含张量的形状、数据类型、缩放因子等信息
    vector<rknn_tensor_attr> input_attrs_;
    vector<rknn_tensor_attr> output_attrs_;

    // 查询模型输入输出属性
    void query_model_info();

    // 输入输出张量内存  用于存储输入图像和推理结果
    vector<rknn_tensor_mem *> input_mems_; // 已分配的并绑定的输入张量内存
    vector<rknn_tensor_mem *> output_mems_; // 已分配的并绑定的输出张量内存

    // 分配并绑定张量内存
    void init_memory();

    // 释放张量内存
    void release_memory();

    //将INT8数据反量化为FLOAT32数据
    float dequantize(int8_t value,int32_t zp,float scale)const;

};

#endif // RKNN_ENGINE_H
