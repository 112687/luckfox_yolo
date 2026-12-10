#include <iostream>
#include <cstring>
#include <cstddef>
#include <chrono>
#include <vector>
#include <algorithm>
#include <numeric>
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <string>

#include <opencv2/opencv.hpp>

#include "im2d.hpp"
#include "RgaUtils.h"
#include "dma_alloc.h"

// 性能测试函数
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
                            double, std::milli>(end - start)
                            .count();

            times.push_back(ms);
        }

        // 计算平均耗时
        double mean = std::accumulate(
                          times.begin(), times.end(), 0.0) /
                      iterations;

        round_means.push_back(mean);

        // 计算最小值、最大值和P95
        std::sort(times.begin(), times.end());

        double min_ms = times.front();
        double max_ms = times.back();
        double p95 =
            times[static_cast<int>(
                      std::ceil(iterations * 0.95)) - 1];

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
                            round_means.begin(),
                            round_means.end(), 0.0) /
                        rounds;

    // 计算样本标准差
    double variance = 0.0;

    for (double mean : round_means)
        variance += (mean - final_mean) *
                    (mean - final_mean);

    double stddev = std::sqrt(variance / (rounds - 1));

    std::cout << "Final Mean: " << final_mean << " ms\n"
              << "Std: " << stddev << " ms\n"
              << "FPS: " << 1000.0 / final_mean
              << std::endl;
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

    // 模拟Letterbox缩放后的图像
    cv::resize(src, src, cv::Size(320, 240));

    if (!src.isContinuous())
    {
        std::cerr << "Source image is not continuous!"
                  << std::endl;
        return -1;
    }

    int src_w = src.cols;
    int src_h = src.rows;

    // Padding参数
    int top = 40;
    int bottom = 40;
    int left = 0;
    int right = 0;

    int dst_w = src_w + left + right;
    int dst_h = src_h + top + bottom;

    int src_size = src_w * src_h * 3;
    int dst_size = dst_w * dst_h * 3;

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
        {
            releasebuffer_handle(src_handle);
            src_handle = 0;
        }

        if (dst_handle)
        {
            releasebuffer_handle(dst_handle);
            dst_handle = 0;
        }

        if (src_fd >= 0)
            dma_buf_free(src_size, &src_fd, src_buf);

        if (dst_fd >= 0)
            dma_buf_free(dst_size, &dst_fd, dst_buf);
    };

    // 3. 申请CMA内存
    if (dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            src_size,
            &src_fd,
            &src_buf) < 0 ||
        dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            dst_size,
            &dst_fd,
            &dst_buf) < 0)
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

    memcpy(src_buf, src.data, src_size);

    if (dma_sync_cpu_to_device(src_fd) < 0)
    {
        release();
        return -1;
    }

    // 5. 导入DMA-BUF
    src_handle = importbuffer_fd(src_fd, src_size);
    dst_handle = importbuffer_fd(dst_fd, dst_size);

    if (!src_handle || !dst_handle)
    {
        std::cerr << "Import buffer failed!" << std::endl;
        release();
        return -1;
    }

    // 6. 封装输入图像
    rga_buffer_t src_img = wrapbuffer_handle(
        src_handle,
        src_w,
        src_h,
        RK_FORMAT_BGR_888);

    // 封装输出图像
    rga_buffer_t dst_img = wrapbuffer_handle(
        dst_handle,
        dst_w,
        dst_h,
        RK_FORMAT_BGR_888);

    // 7. 检查RGA参数
    IM_STATUS status = imcheck(src_img, dst_img, {}, {});

    if (status != IM_STATUS_NOERROR)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        return -1;
    }

    // 8. RGA Padding
    status = immakeBorder(
        src_img,
        dst_img,
        top,
        bottom,
        left,
        right,
        IM_BORDER_CONSTANT,
        0x72727272);

    if (status != IM_STATUS_SUCCESS)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        return -1;
    }

    // 9. OpenCV Padding，作为参考结果
    cv::Mat cpu_dst;

    cv::copyMakeBorder(
        src,
        cpu_dst,
        top,
        bottom,
        left,
        right,
        cv::BORDER_CONSTANT,
        cv::Scalar(114, 114, 114));

    // 10. 开始CPU访问输出缓冲区
    if (dma_sync_device_to_cpu(dst_fd) < 0)
    {
        release();
        return -1;
    }

    cv::Mat rga_dst(
        dst_h,
        dst_w,
        CV_8UC3,
        dst_buf);

    // 11. 计算像素误差
    cv::Mat diff;

    cv::absdiff(cpu_dst, rga_dst, diff);

    cv::Scalar channel_mae = cv::mean(diff);

    double mae = (channel_mae[0] +
                  channel_mae[1] +
                  channel_mae[2]) /
                 3.0;

    double max_error;

    cv::minMaxLoc(
        diff.reshape(1),
        nullptr,
        &max_error);

    std::cout << "Pixel MAE: " << mae << std::endl;
    std::cout << "Max Error: " << max_error << std::endl;

    // 保存对比图像
    bool rga_saved = cv::imwrite(
        "rga_padding.jpg", rga_dst);

    bool cpu_saved = cv::imwrite(
        "cpu_padding.jpg", cpu_dst);

    // 12. 结束CPU访问
    int ret = dma_sync_cpu_to_device(dst_fd);

    if (ret < 0 || max_error != 0 ||
        !rga_saved || !cpu_saved)
    {
        std::cerr << "Padding validation failed!"
                  << std::endl;
        release();
        return -1;
    }

    // 13. OpenCV Padding性能测试
    benchmark("OpenCV Padding", [&]()
    {
        cv::copyMakeBorder(
            src,
            cpu_dst,
            top,
            bottom,
            left,
            right,
            cv::BORDER_CONSTANT,
            cv::Scalar(114, 114, 114));
    });

    // 14. RGA Padding性能测试
    // 仅统计RGA接口执行耗时
    benchmark("RGA Padding", [&]()
    {
        IM_STATUS status = immakeBorder(
            src_img,
            dst_img,
            top,
            bottom,
            left,
            right,
            IM_BORDER_CONSTANT,
            0x72727272);

        if (status != IM_STATUS_SUCCESS)
        {
            std::cerr << imStrError(status) << std::endl;
            release();
            std::exit(EXIT_FAILURE);
        }
    });

    // 15. RGA Padding Full性能测试
    // 包含输入拷贝、Cache同步和RGA处理
    benchmark("RGA Padding Full", [&]()
    {
        // 开始CPU访问输入缓冲区
        if (dma_sync_device_to_cpu(src_fd) < 0)
        {
            release();
            std::exit(EXIT_FAILURE);
        }

        // 输入数据拷贝
        memcpy(src_buf, src.data, src_size);

        // 结束CPU访问输入缓冲区
        if (dma_sync_cpu_to_device(src_fd) < 0)
        {
            release();
            std::exit(EXIT_FAILURE);
        }

        // RGA Padding
        IM_STATUS status = immakeBorder(
            src_img,
            dst_img,
            top,
            bottom,
            left,
            right,
            IM_BORDER_CONSTANT,
            0x72727272);

        if (status != IM_STATUS_SUCCESS)
        {
            std::cerr << imStrError(status) << std::endl;
            release();
            std::exit(EXIT_FAILURE);
        }

        // 开始CPU访问输出缓冲区
        if (dma_sync_device_to_cpu(dst_fd) < 0)
        {
            release();
            std::exit(EXIT_FAILURE);
        }

        // 结束CPU访问输出缓冲区
        if (dma_sync_cpu_to_device(dst_fd) < 0)
        {
            release();
            std::exit(EXIT_FAILURE);
        }
    });

    // 16. 所有测试完成后释放资源
    release();

    std::cout << "RGA Padding Success!" << std::endl;

    return 0;
}