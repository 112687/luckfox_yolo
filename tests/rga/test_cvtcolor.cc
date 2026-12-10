#include <iostream>
#include <cstring>
#include <cstddef>
#include <opencv2/opencv.hpp>

#include "im2d.hpp"
#include "RgaUtils.h"
#include "dma_alloc.h"
#include <chrono>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <string>


template <typename Func>
void benchmark(const std::string &name, Func func)
{
    constexpr int warmup = 50;
    constexpr int iterations = 200;
    constexpr int rounds = 3;

    std::vector<double> round_means;

    std::cout << "\n===== " << name << " =====\n";

    for (int r = 0; r < rounds; ++r)
    {
        // 预热
        for (int i = 0; i < warmup; ++i)
            func();

        std::vector<double> times;
        times.reserve(iterations);

        // 正式测试
        for (int i = 0; i < iterations; ++i)
        {
            auto start = std::chrono::steady_clock::now();

            func();

            auto end = std::chrono::steady_clock::now();

            double ms = std::chrono::duration<
                double, std::milli>(end - start).count();

            times.push_back(ms);
        }

        // 计算平均耗时
        double mean = std::accumulate(
            times.begin(), times.end(), 0.0
        ) / iterations;

        round_means.push_back(mean);

        // 排序，计算最小值、最大值和P95
        std::sort(times.begin(), times.end());

        double min_ms = times.front();
        double max_ms = times.back();
        double p95 = times[
            static_cast<int>(std::ceil(iterations * 0.95)) - 1
        ];

        std::cout << std::fixed << std::setprecision(3)
                  << "Round " << r + 1
                  << " | Mean: " << mean << " ms"
                  << " | Min: " << min_ms << " ms"
                  << " | Max: " << max_ms << " ms"
                  << " | P95: " << p95 << " ms"
                  << std::endl;
    }

    // 三轮平均耗时
    double final_mean = std::accumulate(
        round_means.begin(), round_means.end(), 0.0
    ) / rounds;

    // 计算样本标准差
    double variance = 0.0;

    for (double mean : round_means)
        variance += (mean - final_mean) * (mean - final_mean);

    double stddev = std::sqrt(variance / (rounds - 1));

    std::cout << "Final Mean: " << final_mean << " ms\n"
              << "Std: " << stddev << " ms\n"
              << "FPS: " << 1000.0 / final_mean << std::endl;
}

int main()
{
    // 1. 读取图像
    cv::Mat src = cv::imread("face.jpg");

    if (src.empty())
    {
        std::cerr << "Read image failed!" << std::endl;
        return -1;
    }

    // 模拟YOLO模型输入尺寸
    cv::resize(src, src, cv::Size(320, 320));

    int width = src.cols;
    int height = src.rows;
    int size = width * height * 3;

    // 2. 定义DMA缓冲区
    int src_fd = -1;
    int dst_fd = -1;

    void *src_buf = nullptr;
    void *dst_buf = nullptr;

    rga_buffer_handle_t src_handle = 0;
    rga_buffer_handle_t dst_handle = 0;

    // 统一释放资源
    auto release = [&]()
    {
        if (src_handle)
            releasebuffer_handle(src_handle);

        if (dst_handle)
            releasebuffer_handle(dst_handle);

        if (src_fd >= 0)
            dma_buf_free(size, &src_fd, src_buf);

        if (dst_fd >= 0)
            dma_buf_free(size, &dst_fd, dst_buf);
    };

    // 3. 申请CMA内存
    if (dma_buf_alloc(RV1106_CMA_HEAP_PATH,
                      size, &src_fd, &src_buf) < 0 ||
        dma_buf_alloc(RV1106_CMA_HEAP_PATH,
                      size, &dst_fd, &dst_buf) < 0)
    {
        std::cerr << "Allocate CMA failed!" << std::endl;
        release();
        return -1;
    }

    // 4. 将输入图像复制到CMA内存
    if (dma_sync_device_to_cpu(src_fd) < 0)
    {
        release();
        return -1;
    }

    memcpy(src_buf, src.data, size);

    if (dma_sync_cpu_to_device(src_fd) < 0)
    {
        release();
        return -1;
    }

    // 5. 导入DMA-BUF
    src_handle = importbuffer_fd(src_fd, size);
    dst_handle = importbuffer_fd(dst_fd, size);

    if (!src_handle || !dst_handle)
    {
        std::cerr << "Import buffer failed!" << std::endl;
        release();
        return -1;
    }

    // 6. 封装输入图像：BGR888
    rga_buffer_t src_img = wrapbuffer_handle(
        src_handle,
        width,
        height,
        RK_FORMAT_BGR_888);

    // 封装输出图像：RGB888
    rga_buffer_t dst_img = wrapbuffer_handle(
        dst_handle,
        width,
        height,
        RK_FORMAT_RGB_888);

    // 7. 检查参数
    IM_STATUS status = imcheck(src_img, dst_img, {}, {});

    if (status != IM_STATUS_NOERROR)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        return -1;
    }

    // 8. RGA颜色转换
    status = imcvtcolor(
        src_img,
        dst_img,
        RK_FORMAT_BGR_888,
        RK_FORMAT_RGB_888);

    if (status != IM_STATUS_SUCCESS)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        return -1;
    }

    // 9. OpenCV颜色转换，作为参考结果
    cv::Mat cpu_dst;
    cv::cvtColor(src, cpu_dst, cv::COLOR_BGR2RGB);

    // 10. 开始CPU访问输出缓冲区
    if (dma_sync_device_to_cpu(dst_fd) < 0)
    {
        release();
        return -1;
    }

    cv::Mat rga_dst(height, width, CV_8UC3, dst_buf);

    // 11. 计算像素误差
    cv::Mat diff;
    cv::absdiff(cpu_dst, rga_dst, diff);

    cv::Scalar channel_mae = cv::mean(diff);

    double mae = (channel_mae[0] +
                  channel_mae[1] +
                  channel_mae[2]) /
                 3.0;

    double max_error;
    cv::minMaxLoc(diff.reshape(1), nullptr, &max_error);

    std::cout << "Pixel MAE: " << mae << std::endl;
    std::cout << "Max Error: " << max_error << std::endl;

    // 12. 结束CPU访问
    int ret = dma_sync_cpu_to_device(dst_fd);


    if (ret < 0 || max_error != 0)
    {
        release();
        return -1;

    }

    benchmark("OpenCV CvtColor", [&]()
              { cv::cvtColor(src, cpu_dst, cv::COLOR_BGR2RGB); });
    benchmark("RGA CvtColor", [&]()
              {
    IM_STATUS status = imcvtcolor(
        src_img,
        dst_img,
        RK_FORMAT_BGR_888,
        RK_FORMAT_RGB_888
    );

    if (status != IM_STATUS_SUCCESS)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        std::exit(EXIT_FAILURE);
    } });
    benchmark("RGA CvtColor Full", [&]()
              {
    // 开始CPU访问输入缓冲区
    if (dma_sync_device_to_cpu(src_fd) < 0)
    {
        release();
        std::exit(EXIT_FAILURE);
    }

    // 输入数据拷贝
    memcpy(src_buf, src.data, size);

    // 结束CPU访问
    if (dma_sync_cpu_to_device(src_fd) < 0)
    {
        release();
        std::exit(EXIT_FAILURE);
    }

    // RGA颜色转换
    IM_STATUS status = imcvtcolor(
        src_img,
        dst_img,
        RK_FORMAT_BGR_888,
        RK_FORMAT_RGB_888
    );

    if (status != IM_STATUS_SUCCESS)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        std::exit(EXIT_FAILURE);
    }

    // 输出缓冲区同步
    if (dma_sync_device_to_cpu(dst_fd) < 0 ||
        dma_sync_cpu_to_device(dst_fd) < 0)
    {
        release();
        std::exit(EXIT_FAILURE);
    } });

    std::cout << "RGA CvtColor Success!" << std::endl;

    return 0;
}