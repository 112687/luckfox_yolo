#ifndef FACE_DETECTOR_H
#define FACE_DETECTOR_H

#include <string>
#include <vector>
#include <opencv2/core.hpp>

#include "rknn_engine.h"
#include "preprocess.h"
#include "postprocess.h"
using namespace std;

struct DetectionTime
{
    double preprocess_ms = 0.0;   // 图像预处理
    double copy_ms = 0.0;         // 输入内存拷贝
    double inference_ms = 0.0;    // NPU推理
    double dequantize_ms = 0.0;   // 输出读取与反量化
    double postprocess_ms = 0.0;  // 后处理
    double total_ms = 0.0;        // 总耗时
};

class FaceDetector
{
public:
    // 构造函数：初始化模型和检测参数
    explicit FaceDetector(
        const string& model_path,
        float conf_threshold = 0.25f,
        float iou_threshold = 0.45f
    );

    // 执行人脸检测   静态图片检测（原有接口）
    vector<Detection> detect(const cv::Mat& image);


    // 视频帧检测（新增接口）
    std::vector<Detection> detect(const VIDEO_FRAME_INFO_S &frame);

    // 在原始图像上绘制检测结果
    void draw(
        cv::Mat& image,
        const vector<Detection>& detections
    ) const;
    // 获取检测耗时
    const DetectionTime& get_time() const;

private:
    RKNNEngine engine_;       // RKNN 推理引擎
    DetectionTime time_;      // 检测耗时

    float conf_threshold_;    // 置信度阈值
    float iou_threshold_;     // NMS 阈值

    int input_w_ = 320;       // 模型输入宽度
    int input_h_ = 320;       // 模型输入高度

    // RGA预处理对象
    RGAPreprocessor preprocessor_{320, 320};

    // 执行 NPU 推理、反量化和后处理
    std::vector<Detection> inference(
        const LetterboxInfo &info,
        int original_w,
        int original_h
    );

};

#endif