#include "face_detector.h"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <chrono>

FaceDetector::FaceDetector(const string &model_path, float conf_threshold, float iou_threshold):
    engine_(model_path),
    conf_threshold_(conf_threshold),
    iou_threshold_(iou_threshold)
{}

vector<Detection> FaceDetector::detect(const cv::Mat &image)
{
//检查原始图像是否为空
    if (image.empty())
    {
        throw runtime_error("image is empty");
    }
    using Clock = std::chrono::steady_clock;

    using Milliseconds = std::chrono::duration<double, std::milli>;

    auto t0 = Clock::now();





    // 图像预处理
    // auto result = letterbox(image, input_w_, input_h_);
    LetterboxResult result = preprocessor_.process(image);


    auto t1 = Clock::now();

    // // 保存预处理后的 RGB 图像原始数据
    // ofstream file("input_cpp.bin", ios::binary);

    // file.write(
    //     reinterpret_cast<const char*>(result.image.data),
    //     result.image.total() * result.image.elemSize()
    // );

    // file.close();

    // 执行NPU
    InferenceTime inference_time = engine_.infer(result.image);
    auto t2 = Clock::now();




    //获取反量化的坐标
    auto boxes = engine_.get_output(0);

    //获取反量化的置信度
    auto scores = engine_.get_output(1);

    auto t3 = Clock::now();

    // // 保存反量化后的坐标数据
    // ofstream box_file("boxes_cpp.bin", ios::binary);
    // box_file.write(
    //     reinterpret_cast<const char*>(boxes.data()),
    //     boxes.size() * sizeof(float)
    // );
    // box_file.close();

    // // 保存反量化后的置信度数据
    // ofstream score_file("scores_cpp.bin", ios::binary);
    // score_file.write(
    //     reinterpret_cast<const char*>(scores.data()),
    //     scores.size() * sizeof(float)
    // );
    // score_file.close();



    // 执行后处理
    auto detections = postprocess(boxes, scores,result,image.cols, image.rows, conf_threshold_, iou_threshold_);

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
