#include <iostream>
#include <exception>
#include <opencv2/opencv.hpp>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iomanip>
#include "face_detector.h"
using namespace std;

double benchmark(FaceDetector& detector, const cv::Mat& image)
{
    const int warmup_count = 50;
    const int test_count = 200;

    // 1. 预热
    cout << "Warming up..." << endl;

    for (int i = 0; i < warmup_count; ++i)
    {
        detector.detect(image);
    }

    // 2. 初始化耗时统计变量
    DetectionTime sum{};
    vector<double> latencies;
    latencies.reserve(test_count);

    cout << "Benchmark starting..." << endl;

    // 3. 正式测试
    for (int i = 0; i < test_count; ++i)
    {
        detector.detect(image);

        const auto& time = detector.get_time();

        // 累加各阶段耗时
        sum.preprocess_ms += time.preprocess_ms;
        sum.copy_ms += time.copy_ms;
        sum.inference_ms += time.inference_ms;
        sum.dequantize_ms += time.dequantize_ms;
        sum.postprocess_ms += time.postprocess_ms;
        sum.total_ms += time.total_ms;

        // 保存每次检测的总延迟
        latencies.push_back(time.total_ms);
    }

    // 4. 计算平均延迟
    double mean = sum.total_ms / test_count;

    // 5. 排序并计算最小、最大、P95延迟
    sort(latencies.begin(), latencies.end());

    double min_latency = latencies.front();
    double max_latency = latencies.back();

    size_t p95_index =
        static_cast<size_t>(ceil(test_count * 0.95)) - 1;

    double p95 = latencies[p95_index];

    // 6. 输出测试结果
    cout << fixed << setprecision(3);

    cout << "\n========== Benchmark ==========\n";
    cout << "Warmup: " << warmup_count << "\n";
    cout << "Iterations: " << test_count << "\n";

    cout << "\n========== Average Time ==========\n";

    cout << "Preprocess: "
              << sum.preprocess_ms / test_count << " ms\n";

    cout << "Input Copy: "
              << sum.copy_ms / test_count << " ms\n";

    cout << "Inference: "
              << sum.inference_ms / test_count << " ms\n";

    cout << "Dequantize: "
              << sum.dequantize_ms / test_count << " ms\n";

    cout << "Postprocess: "
              << sum.postprocess_ms / test_count << " ms\n";

    cout << "\n========== Latency ==========\n";
    cout << "Mean: " << mean << " ms\n";
    cout << "Min: " << min_latency << " ms\n";
    cout << "Max: " << max_latency << " ms\n";
    cout << "P95: " << p95 << " ms\n";
    cout << "FPS: " << 1000.0 / mean << "\n";

    return mean;
}

int main()
{
    try
    {
        // 1. 初始化人脸检测器
        FaceDetector detector(
            "models/yolov5_face_split.rknn",
            0.25f,
            0.45f
        );

        // 2. 读取原始图像
        cv::Mat image = cv::imread("face.jpg");

        // 检查图像是否读取成功
        if (image.empty())
        {
            cerr << "Read image failed!" << endl;
            return -1;
        }

        const int repeat_count = 3;
        vector<double> round_means;

        // 重复测试3轮
        for (int i = 0; i < repeat_count; ++i)
        {
            cout << "\n========== Round "
                    << i + 1 << " ==========\n";

            double mean = benchmark(detector, image);

            round_means.push_back(mean);
        }

        // 计算三轮平均延迟
        double mean = accumulate(
            round_means.begin(),
            round_means.end(),
            0.0
        ) / repeat_count;

        // 计算三轮平均延迟的样本标准差
        double variance = 0.0;

        for (double value : round_means)
        {
            variance += (value - mean) * (value - mean);
        }

        variance /= (repeat_count - 1);

        double stddev = sqrt(variance);

        // 输出最终统计结果
        cout << "\n========== Final Benchmark ==========\n";
        cout << "Rounds: " << repeat_count << "\n";
        cout << "Mean: " << mean << " ms\n";
        cout << "Std: " << stddev << " ms\n";
        cout << "FPS: " << 1000.0 / mean << "\n";


        

        // 3. 执行人脸检测
        auto detections = detector.detect(image);

        
        // 获取本次检测耗时
        const auto& time = detector.get_time();

        cout << "\n========== Performance ==========\n";

        cout << "Preprocess: " << time.preprocess_ms << " ms\n";
        cout << "Input Copy: " << time.copy_ms << " ms\n";
        cout << "Inference: " << time.inference_ms << " ms\n";
        cout << "Dequantize: " << time.dequantize_ms << " ms\n";
        cout << "Postprocess: " << time.postprocess_ms << " ms\n";
        cout << "Total: " << time.total_ms << " ms\n";

        cout << "FPS: " << 1000.0 / time.total_ms << "\n";





        // 4. 输出检测到的人脸数量
        cout << "Face count: "
                  << detections.size() << endl;

        // 5. 输出每个人脸的坐标和置信度
        for (const auto& det : detections)
        {
            cout << "Box: ["
                      << det.x1 << ", "
                      << det.y1 << ", "
                      << det.x2 << ", "
                      << det.y2 << "] "
                      << "Score: " << det.score
                      << endl;
        }

        // 6. 绘制人脸检测框
        detector.draw(image, detections);

        // 7. 保存检测结果
        if (!cv::imwrite("result.jpg", image))
        {
            cerr << "Save image failed!" << endl;
            return -1;
        }

        cout << "Detection completed!" << endl;
    }
    catch (const exception& e)
    {
        // 捕获模型初始化、推理及图像处理异常
        cerr << "Error: " << e.what() << endl;
        return -1;
    }

    return 0;
}