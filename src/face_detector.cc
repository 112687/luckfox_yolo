#include "face_detector.h"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <chrono>

FaceDetector::FaceDetector(
    const string &model_path,
    float conf_threshold,
    float iou_threshold)
    : engine_(model_path),
      conf_threshold_(conf_threshold),
      iou_threshold_(iou_threshold)
{
    // 获取 RKNN 输入张量内存
    const auto *mem = engine_.get_input_mem();

    // 将 RKNN 输入内存绑定到 RGA 预处理模块
    preprocessor_.bind_output(mem->fd, mem->size);
}

vector<Detection> FaceDetector::detect(const cv::Mat &image)
{
    // 检查原始图像
    if (image.empty())
    {
        throw runtime_error("image is empty");
    }

    using Clock = std::chrono::steady_clock;
    using Milliseconds =
        std::chrono::duration<double, std::milli>;

    auto t0 = Clock::now();

    // 1. RGA 零拷贝预处理
    // 直接将预处理结果写入 RKNN 输入内存
    LetterboxInfo result = preprocessor_.process(image);

    auto t1 = Clock::now();

    // 2. 执行 NPU 推理
    // 不再执行输入内存拷贝
    InferenceTime inference_time = engine_.infer_zero_copy();

    auto t2 = Clock::now();

    // 3. 获取反量化后的输出
    auto boxes = engine_.get_output(0);
    auto scores = engine_.get_output(1);

    auto t3 = Clock::now();

    // 4. 执行后处理
    auto detections = postprocess(
        boxes,
        scores,
        result,
        image.cols,
        image.rows,
        conf_threshold_,
        iou_threshold_);

    auto t4 = Clock::now();

    // 5. 保存各阶段耗时
    time_.preprocess_ms = Milliseconds(t1 - t0).count();
    time_.copy_ms = inference_time.copy_ms;
    time_.inference_ms = inference_time.inference_ms;
    time_.dequantize_ms = Milliseconds(t3 - t2).count();
    time_.postprocess_ms = Milliseconds(t4 - t3).count();
    time_.total_ms = Milliseconds(t4 - t0).count();

    return detections;
}

void FaceDetector::draw(cv::Mat &image, const vector<Detection> &detections) const
{
    // 遍历所有检测框
    for (const auto &det : detections)
    {
        //获取检测框左上角坐标
        cv::Point p1(static_cast<int>(det.x1), static_cast<int>(det.y1));
        //获取检测框右下角坐标
        cv::Point p2(static_cast<int>(det.x2), static_cast<int>(det.y2));

        // 绘制人脸框
        cv::rectangle(image, p1, p2, cv::Scalar(0, 255, 0), 2);

        //格式化置信度
        char label[64];
        snprintf(label, sizeof(label), "%.2f", det.score);

        // 绘制置信度标签
        cv::putText(image, label, cv::Point(p1.x, max(15, p1.y - 5)), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);

    }
}

const DetectionTime &FaceDetector::get_time() const
{
    return time_;
}
