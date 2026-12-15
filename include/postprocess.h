#ifndef POSTPROCESS_H
#define POSTPROCESS_H
#include <vector>
#include "preprocess.h"
using namespace std;
// 单个人脸检测结果
struct Detection
{

    // 检测框的坐标 x1,y1,x2,y2 分别表示检测框的左上角和右下角的坐标 置信度 score

    float x1;
    float y1;
    float x2;
    float y2;
    float score;
};

vector<float> dfl_decode(
    const vector<float> &reg_output,
    size_t num_boxes,
    int reg_max 
);


vector<size_t> filter_indices(
    const vector<float> &scores,
    float score_threshold
);

// 置信度与坐标格式转换
vector<Detection> filter_boxes(
    /**
     * @brief boxes 检测框的坐标
     * @param scores 检测框的置信度
     * @param score_threshold 置信度阈值
     * @return vector<Detection> 筛选后的检测框
     *
     */
    const vector<float> &boxes,
    const vector<float> &scores,
    float score_threshold);

// 计算IOU
float iou(
    const Detection &box1,
    const Detection &box2);
// 非极大值抑制
vector<Detection> nms(
    /**
     * @brief detections 检测框的坐标
     * @param iou_threshold IOU阈值
     * @return vector<Detection> 非极大值抑制后的检测框
     *
     */
    vector<Detection> detections,
    float iou_threshold

);

// 将检测坐标还原到原始图像
void scale_boxes(
    /**
     * @brief detections 检测框的坐标
     * @param result 预处理结果
     * @param original_h 原始图像的高
     * @param original_w 原始图像的宽
     *
     */
    vector<Detection> &detections,
    const LetterboxInfo &result,
    int original_w,
    int original_h);
// 完整的后处理流程
// 完整的后处理流程
vector<Detection> postprocess(
    const vector<float> &boxes,
    const vector<float> &scores,
    const LetterboxInfo &result,
    int original_w,
    int original_h,
    float conf_threshold = 0.25f,
    float iou_threshold = 0.45f,
    const vector<size_t> *selected_indices = nullptr
);

#endif
