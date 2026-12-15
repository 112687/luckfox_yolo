#include "postprocess.h"

#include <algorithm>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <array>
using namespace std;


// 根据置信度筛选有效候选框的原始索引
// 根据置信度筛选有效候选框的原始索引
vector<size_t> filter_indices(
    const vector<float> &scores,
    float score_threshold)
{
    vector<size_t> indices;

    for (size_t i = 0; i < scores.size(); i++)
    {
        if (scores[i] < score_threshold)
        {
            continue;
        }

        indices.push_back(i);
    }

    return indices;
}
vector<float> dfl_decode(
    const vector<float> &reg_output,
    size_t num_boxes,
    int reg_max)
{
    // 检查输入参数
    if (reg_max <= 0 ||
        reg_output.size() != 4 * reg_max * num_boxes)
    {
        throw runtime_error("Invalid DFL input");
    }

    // 输出形状：[4, K]
    vector<float> distances(4 * num_boxes, 0.0f);

    // 遍历四个方向
    for (int d = 0; d < 4; d++)
    {
        // 遍历筛选后的候选框
        for (size_t j = 0; j < num_boxes; j++)
        {
            size_t base =
                d * reg_max * num_boxes + j;

            // 1. 获取最大值
            float max_value = reg_output[base];

            for (int k = 1; k < reg_max; k++)
            {
                max_value = max(
                    max_value,
                    reg_output[base + k * num_boxes]
                );
            }

            float sum_exp = 0.0f;
            float weighted_sum = 0.0f;

            // 2. Softmax 和加权求和
            for (int k = 0; k < reg_max; k++)
            {
                float value =
                    reg_output[base + k * num_boxes];

                float exp_value =
                    exp(value - max_value);

                sum_exp += exp_value;
                weighted_sum += k * exp_value;
            }

            // 3. 保存距离期望
            distances[d * num_boxes + j] =
                weighted_sum / sum_exp;
        }
    }

    return distances;
}

struct AnchorData
{
    vector<float> x;
    vector<float> y;
    vector<float> strides;
};

static AnchorData make_anchors(int input_size = 320)
{
    AnchorData anchors;

    const array<int, 3> strides = {8, 16, 32};

    for (int stride : strides)
    {
        int h = input_size / stride;
        int w = input_size / stride;

        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                anchors.x.push_back(x + 0.5f);
                anchors.y.push_back(y + 0.5f);

                anchors.strides.push_back(
                    static_cast<float>(stride)
                );
            }
        }
    }

    return anchors;
}

static vector<float> bbox_decode(
    const vector<float> &distances,
    const AnchorData &anchors,
    const vector<size_t> &indices)
{
    // 原始候选框数量
    size_t n = anchors.x.size();

    // 筛选后的候选框数量
    size_t selected_count = indices.size();

    // 检查输入参数
    if (n == 0 ||
        anchors.y.size() != n ||
        anchors.strides.size() != n ||
        distances.size() != 4 * selected_count)
    {
        throw runtime_error("Invalid BBox input");
    }

    // 输出形状：[4, selected_count]
    vector<float> boxes(4 * selected_count);

    for (size_t j = 0; j < selected_count; j++)
    {
        // 获取原始候选框索引
        size_t i = indices[j];

        if (i >= n)
        {
            throw runtime_error("Invalid candidate index");
        }

        // 获取筛选后的 DFL 距离
        float l = distances[j];
        float t = distances[selected_count + j];
        float r = distances[2 * selected_count + j];
        float b = distances[3 * selected_count + j];

        // 根据原始索引获取 Anchor 和 Stride
        float ax = anchors.x[i];
        float ay = anchors.y[i];
        float stride = anchors.strides[i];

        // ltrb 转换为 xyxy
        float x1 = ax - l;
        float y1 = ay - t;
        float x2 = ax + r;
        float y2 = ay + b;

        // xyxy 转换为 xywh
        boxes[j] =
            (x1 + x2) * 0.5f * stride;

        boxes[selected_count + j] =
            (y1 + y2) * 0.5f * stride;

        boxes[2 * selected_count + j] =
            (x2 - x1) * stride;

        boxes[3 * selected_count + j] =
            (y2 - y1) * stride;
    }

    return boxes;
}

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
    float iou_threshold,
    const vector<size_t> *selected_indices)
{
    const size_t num_boxes = scores.size();
    const int reg_max = 16;

    if (num_boxes != 2100)
    {
        throw runtime_error(
            "Invalid number of candidates"
        );
    }

    // 获取原始候选框索引
    vector<size_t> indices =
        selected_indices != nullptr
            ? *selected_indices
            : filter_indices(scores, score_threshold);

    const size_t k = indices.size();

    // 检查候选框索引
    for (size_t i : indices)
    {
        if (i >= num_boxes)
        {
            throw runtime_error("Invalid candidate index");
        }
    }

    // 没有有效候选框
    if (k == 0)
    {
        return {};
    }

    // 获取筛选后的置信度
    vector<float> selected_scores;
    selected_scores.reserve(k);

    for (size_t i : indices)
    {
        selected_scores.push_back(scores[i]);
    }

    vector<Detection> detections;

    // 1. 按需反量化模式
    if (selected_indices != nullptr)
    {
        // 旧模型：[4, K]
        if (boxes.size() == 4 * k)
        {
            detections = filter_boxes(
                boxes,
                selected_scores,
                score_threshold
            );
        }

        // 新模型：[64, K]
        else if (boxes.size() == 4 * reg_max * k)
        {
            auto distances = dfl_decode(
                boxes,
                k,
                reg_max
            );

            static const AnchorData anchors =
                make_anchors(320);

            auto decoded_boxes = bbox_decode(
                distances,
                anchors,
                indices
            );

            detections = filter_boxes(
                decoded_boxes,
                selected_scores,
                score_threshold
            );
        }
        else
        {
            throw runtime_error(
                "Invalid selective regression output"
            );
        }
    }

    // 2. 兼容原来的全量反量化模式
    else
    {
        // 旧模型：[4, 2100]
        if (boxes.size() == 4 * num_boxes)
        {
            detections = filter_boxes(
                boxes,
                scores,
                score_threshold
            );
        }

        // 新模型：[64, 2100]
        else if (boxes.size() ==
                 4 * reg_max * num_boxes)
        {
            // 提取有效候选框的回归数据
            vector<float> selected_boxes(
                4 * reg_max * k
            );

            for (size_t c = 0; c < 4 * reg_max; c++)
            {
                for (size_t j = 0; j < k; j++)
                {
                    selected_boxes[c * k + j] =
                        boxes[c * num_boxes + indices[j]];
                }
            }

            auto distances = dfl_decode(
                selected_boxes,
                k,
                reg_max
            );

            static const AnchorData anchors =
                make_anchors(320);

            auto decoded_boxes = bbox_decode(
                distances,
                anchors,
                indices
            );

            detections = filter_boxes(
                decoded_boxes,
                selected_scores,
                score_threshold
            );
        }
        else
        {
            throw runtime_error(
                "Unsupported regression output size"
            );
        }
    }

    // 3. NMS
    detections = nms(
        detections,
        iou_threshold
    );

    // 4. 坐标还原
    scale_boxes(
        detections,
        result,
        original_w,
        original_h
    );

    return detections;
}