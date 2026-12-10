#include "preprocess.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
using namespace std;
LetterboxResult letterbox(
    const Mat& image,
    int target_w,
    int target_h)
{
    // 检查输入图像和目标尺寸
    if (image.empty() || image.type() != CV_8UC3 ||
        target_w <= 0 || target_h <= 0) {
        throw runtime_error("Invalid input image or size");
    }

    // 获取原始图像宽高
    int w = image.cols;
    int h = image.rows;

    // 计算等比例缩放系数
    float scale = min(
        static_cast<float>(target_w) / w,
        static_cast<float>(target_h) / h
    );

    // 计算缩放后的图像尺寸
    int new_w = max(1, static_cast<int>(round(w * scale)));
    int new_h = max(1, static_cast<int>(round(h * scale)));

    // 等比例缩放图像
    Mat resized;
    resize(image, resized, Size(new_w, new_h));

    // 计算需要填充的宽度和高度
    int dw = target_w - new_w;
    int dh = target_h - new_h;

    // 计算上下左右的填充像素数
    int left = dw / 2;
    int right = dw - left;
    int top = dh / 2;
    int bottom = dh - top;

    // 使用灰色像素填充图像
    Mat padded;
    copyMakeBorder(
        resized,
        padded,
        top,
        bottom,
        left,
        right,
        BORDER_CONSTANT,
        Scalar(114, 114, 114)
    );

    // 将 OpenCV 的 BGR 图像转换为模型需要的 RGB 图像
    Mat rgb;
    cvtColor(padded, rgb, COLOR_BGR2RGB);

    // 返回预处理图像、缩放比例和填充信息
    return {rgb, scale, left, top};
}