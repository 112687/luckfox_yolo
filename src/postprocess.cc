#include "postprocess.h"

#include <algorithm>
#include <vector>
#include <stdexcept>
using namespace std;

vector<Detection> filter_boxes(
    const vector<float> &boxes,
    const vector<float> &scores,
    float score_threshold)
{
    // 获取候选框数量
    size_t num_boxes = scores.size();
    // 判断每个候选框有四个坐标
    if (boxes.size() != num_boxes * 4)
    {
        throw runtime_error("boxes size is not equal to scores size");
    }

    // 保存筛选后的检测框
    vector<Detection> detections;

    // 遍历所有候选框
    for (size_t i = 0; i < num_boxes; i++)
    {
        /* code */
        // 获取置信度
        float score = scores[i];

        // 判断当前候选框的置信度是否大于阈值
        if (score < score_threshold)
        {
            continue;
        }
        // 获取检测框的中心坐标及宽高
        float cx = boxes[i];
        float cy = boxes[num_boxes + i];
        float w = boxes[2 * num_boxes + i];
        float h = boxes[3 * num_boxes + i];

        // 过滤 宽高小于0的框
        if (w < 0 || h < 0)
        {
            continue;
        }
        // 将检测框的中心坐标及宽高转换为左上角坐标
        Detection det{};
        det.score = score;
        det.x1 = cx - w / 2;
        det.y1 = cy - h / 2;
        det.x2 = cx + w / 2;
        det.y2 = cy + h / 2;

        // 将筛选后的检测框添加到结果中
        detections.push_back(det);
    }
    return detections;
}

float iou(
    const Detection &box1,
    const Detection &box2)
{
    // 计算交集区域左上角
    float x1 = max(box1.x1, box2.x1);
    float y1 = max(box1.y1, box2.y1);
    // 计算交集区域右下角
    float x2 = min(box1.x2, box2.x2);
    float y2 = min(box1.y2, box2.y2);

    // 计算交集区域的宽高
    float w = max(0.0f, x2 - x1);
    float h = max(0.0f, y2 - y1);

    // 计算交集区域的面积
    float inter_area = w * h;

    // 分别计算两个检测框的面积
    float area1 = (box1.x2 - box1.x1) * (box1.y2 - box1.y1);
    float area2 = (box2.x2 - box2.x1) * (box2.y2 - box2.y1);

    // 计算并集区域的面积
    float union_area = area1 + area2 - inter_area;

    // 防止除0错误
    if (union_area == 0.0f)
    {
        return 0.0f;
    }
    // 计算IOU
    float iou = inter_area / union_area;
    return iou;
}

vector<Detection> nms(
    vector<Detection> detections,
    float iou_threshold)
{

    /***
     * @brief 非极大值抑制（NMS） 筛选出最终的检测框
     * @param detections 输入的检测框向量
     * @param iou_threshold IOU阈值
     * @return vector<Detection> 最终的检测框向量
     */
    // 根据置信度排序 从高到低
    // 确保排序的稳定性，即相同置信度的检测框顺序保持不变
       stable_sort(
        detections.begin(),
        detections.end(),
        [](const Detection &box1, const Detection &box2)
        {
            return box1.score > box2.score;
        });
    // 保存最终保留的检测框
    vector<Detection> result;
    // 记录每一个检测框是否被抑制
    vector<bool> suppressed(detections.size(), false);

    // 遍历所有检测框
    for (size_t i = 0; i < detections.size(); i++)
    {
        // 判断当前检测框是否已被抑制
        if (suppressed[i])
        {
            continue;
        }
        // 将当前检测框添加到结果中
        result.push_back(detections[i]);
        // 将当前检测框的所有其他检测框的IOU计算出来
        for (size_t j = i + 1; j < detections.size(); j++)
        {
            // 跳过已被抑制的检测框
            if (suppressed[j])
            {
                continue;
            }

            //当前保留框 i 与后续候选框 j 的重叠程度IOU
            float iou_value = iou(detections[i], detections[j]);

            // 如果重叠度超过阈值
            if (iou_value > iou_threshold)
            {
                // 将当前检测框抑制起来
                suppressed[j] = true;
            }
        }
    }
        // 返回 NMS 筛选后的检测结果
    return result;
    
}

void scale_boxes(
    vector<Detection> &detections,
    const LetterboxInfo &result,
    int original_w,
    int original_h)
{
    // 检查缩放比和尺寸是否合法
    if (result.scale <= 0.0f ||
        original_w <= 0 || original_h <= 0)
    {
        throw runtime_error("invalid input");
    }

    // 遍历所有检测框
    for (auto &det : detections)
    {
        // 去除 Padding，并还原至原始图像尺寸
        det.x1 = (det.x1 - result.pad_x) / result.scale;
        det.y1 = (det.y1 - result.pad_y) / result.scale;
        det.x2 = (det.x2 - result.pad_x) / result.scale;
        det.y2 = (det.y2 - result.pad_y) / result.scale;

        // 限制检测框坐标范围
        det.x1 = clamp(det.x1, 0.0f, static_cast<float>(original_w));
        det.y1 = clamp(det.y1, 0.0f, static_cast<float>(original_h));
        det.x2 = clamp(det.x2, 0.0f, static_cast<float>(original_w));
        det.y2 = clamp(det.y2, 0.0f, static_cast<float>(original_h));
    }

    // 删除无效检测框
    detections.erase(
        remove_if(
            detections.begin(),
            detections.end(),
            [](const Detection &det)
            {
                return det.x2 <= det.x1 || det.y2 <= det.y1;
            }),
        detections.end());
}

vector<Detection> postprocess(
    const vector<float> &boxes,
    const vector<float> &scores,
    const LetterboxInfo &result,
    int original_w,
    int original_h,
    float score_threshold,
    float iou_threshold)
{
    // 置信度筛选及坐标格式转换
    auto detections = filter_boxes(
        boxes, scores, score_threshold);

    // 非极大值抑制
    detections = nms(detections, iou_threshold);

    // 还原检测框坐标
    scale_boxes(
        detections,
        result,
        original_w,
        original_h);

    return detections;
}