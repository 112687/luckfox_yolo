#ifndef PREPROCESS_H
#define PREPROCESS_H

#include <opencv2/core.hpp>

using namespace cv;
// 保存 Letterbox 预处理的结果
struct LetterboxResult
{
    cv::Mat image;      // 预处理后的图像
    float scale;        // 图像缩放比例
    int pad_x;          // 左侧填充像素数
    int pad_y;          // 顶部填充像素数
};

// 等比例缩放图像，并填充至目标尺寸
LetterboxResult letterbox(
    const cv::Mat& image,
    int target_w,
    int target_h
);

#endif