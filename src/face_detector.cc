#include "face_detector.h"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <chrono>
#include <chrono>
#include <stdexcept>

FaceDetector::FaceDetector(
    const string &model_path,
    float conf_threshold,
    float iou_threshold)
    : engine_(model_path),
      conf_threshold_(conf_threshold),
      iou_threshold_(iou_threshold)
{
    // 获取 RKNN 输入张量内存 作用是让预处理模块把结果直接写进 RKNN 输入内存，省去再复制到输入内存的一步。
    const auto *mem = engine_.get_input_mem();

    // 将 RKNN 输入内存绑定到 RGA 预处理模块 用DMA-BUF共享内存
    preprocessor_.bind_output(mem->fd, mem->size);

}
/**
 * @brief 执行人脸检测
 * 
 * @param image 输入图像
 * @return vector<Detection> 人脸检测结果
 * */
std::vector<Detection> FaceDetector::detect(
    const cv::Mat &image)
{
    if (image.empty())
    {
        throw std::invalid_argument("Empty input image");
    }

    auto t0 = std::chrono::steady_clock::now();

    // RGA 静态图片预处理
    LetterboxInfo info = preprocessor_.process(image);

    auto t1 = std::chrono::steady_clock::now();

    // 记录预处理耗时
    time_.preprocess_ms =
        std::chrono::duration<double, std::milli>(
            t1 - t0
        ).count();

    // 执行推理和后处理
    auto detections = inference(
        info,
        image.cols,
        image.rows
    );

    auto t2 = std::chrono::steady_clock::now();

    // 记录完整检测耗时
    time_.total_ms =
        std::chrono::duration<double, std::milli>(
            t2 - t0
        ).count();

    return detections;
}
/**
 * @brief 执行人脸检测
 * 
 * @param frame 输入视频帧
 * @return vector<Detection> 人脸检测结果
 * */
std::vector<Detection> FaceDetector::detect(
    const VIDEO_FRAME_INFO_S &frame)
{
    auto t0 = std::chrono::steady_clock::now();


    //包含原始帧的分辨率信息（u32Width, u32Height）。
    const auto &vf = frame.stVFrame;

    // RGA 视频零拷贝预处理
    //返回LetterboxInfo结构体，包含缩放比例、填充信息等

    LetterboxInfo info = preprocessor_.process(frame); 

    auto t1 = std::chrono::steady_clock::now();

    // 记录预处理耗时
    time_.preprocess_ms =
        std::chrono::duration<double, std::milli>(
            t1 - t0
        ).count();


    
    // 执行推理和后处理
    auto detections = inference(
        info,  
        vf.u32Width, //原始帧宽度
        vf.u32Height //原始帧高度
    );

    auto t2 = std::chrono::steady_clock::now();

    // 记录完整检测耗时
    time_.total_ms =
        std::chrono::duration<double, std::milli>(
            t2 - t0
        ).count();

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

std::vector<Detection> FaceDetector::inference(
    const LetterboxInfo &info,
    int original_w,
    int original_h)
{
    // 1. NPU 零拷贝推理
    InferenceTime inference_time =
        engine_.infer_zero_copy();

    auto t0 = std::chrono::steady_clock::now();

    // 2. 优先获取分类分支并反量化
    auto scores = engine_.get_output(1);

    // 3. 置信度前置过滤
    auto indices = filter_indices(
        scores,
        conf_threshold_
    );

    // 4. 按需反量化回归分支
    auto boxes = engine_.get_output(
        0,
        &indices
    );

    auto t1 = std::chrono::steady_clock::now();

    // 首帧调试信息
    static bool printed = false;

    if (!printed)
    {
        std::cout << "scores size: "
                  << scores.size() << std::endl;

        std::cout << "Selected candidates: "
                  << indices.size() << std::endl;

        std::cout << "Selective boxes size: "
                  << boxes.size() << std::endl;

        printed = true;
    }

    // 5. YOLO 后处理
    auto detections = postprocess(
        boxes,
        scores,
        info,
        original_w,
        original_h,
        conf_threshold_,
        iou_threshold_,
        &indices
    );

    auto t2 = std::chrono::steady_clock::now();

    // 6. 记录各阶段耗时
    time_.copy_ms = inference_time.copy_ms;

    time_.inference_ms =
        inference_time.inference_ms;

    time_.dequantize_ms =
        std::chrono::duration<double, std::milli>(
            t1 - t0
        ).count();

    time_.postprocess_ms =
        std::chrono::duration<double, std::milli>(
            t2 - t1
        ).count();

    return detections;
}