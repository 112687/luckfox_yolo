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

            double ms =
                std::chrono::duration<double, std::milli>(
                    end - start).count();

            times.push_back(ms);
        }

        double mean = std::accumulate(
            times.begin(), times.end(), 0.0
        ) / iterations;

        std::sort(times.begin(), times.end());

        double p95 = times[
            static_cast<size_t>(std::ceil(iterations * 0.95)) - 1
        ];

        round_means.push_back(mean);

        std::cout << std::fixed << std::setprecision(3)
                  << "Round " << r + 1
                  << " | Mean: " << mean << " ms"
                  << " | Min: " << times.front() << " ms"
                  << " | Max: " << times.back() << " ms"
                  << " | P95: " << p95 << " ms"
                  << std::endl;
    }

    double mean = std::accumulate(
        round_means.begin(), round_means.end(), 0.0
    ) / rounds;

    double variance = 0.0;

    for (double value : round_means)
        variance += (value - mean) * (value - mean);

    double stddev = std::sqrt(variance / (rounds - 1));

    std::cout << "Final Mean: " << mean << " ms\n"
              << "Std: " << stddev << " ms\n"
              << "FPS: " << 1000.0 / mean << std::endl;
}

int main()
{
    // 1. 读取原始图像
    cv::Mat src = cv::imread("face.jpg");

    if (src.empty() || !src.isContinuous())
    {
        std::cerr << "Invalid source image!" << std::endl;
        return -1;
    }

    // 2. 设置目标图像尺寸
    int dst_w = 320;
    int dst_h = 240;

    int src_size = src.total() * src.elemSize();
    int dst_size = dst_w * dst_h * 3;

    // 3. 定义DMA缓冲区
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
            dma_buf_free(src_size, &src_fd, src_buf);

        if (dst_fd >= 0)
            dma_buf_free(dst_size, &dst_fd, dst_buf);
    };

    // 4. 申请输入CMA内存
    int ret = dma_buf_alloc(
        RV1106_CMA_HEAP_PATH,
        src_size,
        &src_fd,
        &src_buf
    );

    if (ret < 0)
    {
        std::cerr << "Allocate src CMA failed!" << std::endl;
        release();
        return -1;
    }

    // 5. 申请输出CMA内存
    ret = dma_buf_alloc(
        RV1106_CMA_HEAP_PATH,
        dst_size,
        &dst_fd,
        &dst_buf
    );

    if (ret < 0)
    {
        std::cerr << "Allocate dst CMA failed!" << std::endl;
        release();
        return -1;
    }

    // 6. 将原始图像复制到CMA内存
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

    // 7. 通过DMA-BUF文件描述符导入RGA
    src_handle = importbuffer_fd(src_fd, src_size);
    dst_handle = importbuffer_fd(dst_fd, dst_size);

    if (!src_handle || !dst_handle)
    {
        std::cerr << "Import DMA buffer failed!" << std::endl;
        release();
        return -1;
    }

    // 8. 封装RGA图像描述
    rga_buffer_t src_img = wrapbuffer_handle(
        src_handle,
        src.cols,
        src.rows,
        RK_FORMAT_BGR_888
    );

    rga_buffer_t dst_img = wrapbuffer_handle(
        dst_handle,
        dst_w,
        dst_h,
        RK_FORMAT_BGR_888
    );

    // 9. 检查参数
    IM_STATUS status = imcheck(src_img, dst_img, {}, {});

    if (status != IM_STATUS_NOERROR)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        return -1;
    }

    // 10. 执行RGA硬件缩放
    status = imresize(src_img, dst_img);

    if (status != IM_STATUS_SUCCESS)
    {
        std::cerr << imStrError(status) << std::endl;
        release();
        return -1;
    }

    // 11. 开始CPU访问输出缓冲区
    if (dma_sync_device_to_cpu(dst_fd) < 0)
    {
        release();
        return -1;
    }

    // 直接使用CMA内存构建Mat，不复制图像数据
    cv::Mat dst(dst_h, dst_w, CV_8UC3, dst_buf);

    bool saved = cv::imwrite("rga_resize.jpg", dst);
    // OpenCV缩放，作为参考结果
    cv::Mat cpu_dst;

    cv::resize(
        src,
        cpu_dst,
        cv::Size(dst_w, dst_h),
        0,
        0,
        cv::INTER_LINEAR
    );


    cv::imwrite("cpu_resize.jpg", cpu_dst);

    // 计算像素绝对误差
    cv::Mat diff;
    cv::absdiff(cpu_dst, dst, diff);

    // 各通道平均绝对误差
    cv::Scalar channel_mae = cv::mean(diff);

    double mae = (
        channel_mae[0] +
        channel_mae[1] +
        channel_mae[2]
    ) / 3.0;

    // 最大像素误差
    double max_error;
    cv::minMaxLoc(diff.reshape(1), nullptr, &max_error);

    std::cout << "Pixel MAE: " << mae << std::endl;
    std::cout << "Max Error: " << max_error << std::endl;




    // 结束CPU访问
    ret = dma_sync_cpu_to_device(dst_fd);

    benchmark("OpenCV Resize", [&]()
    {
        cv::resize(
            src,
            cpu_dst,
            cv::Size(dst_w, dst_h),
            0,
            0,
            cv::INTER_LINEAR
        );
    });

    benchmark("RGA Resize", [&]()
    {
        IM_STATUS status = imresize(src_img, dst_img);

        if (status != IM_STATUS_SUCCESS)
        {
            std::cerr << imStrError(status) << std::endl;
            release();
            std::exit(EXIT_FAILURE);
        }
    });


    benchmark("RGA Resize Full", [&]()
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

    // RGA硬件缩放
    IM_STATUS status = imresize(src_img, dst_img);

    if (status != IM_STATUS_SUCCESS)
    {
        release();
        std::exit(EXIT_FAILURE);
    }

    // 输出缓冲区同步
    if (dma_sync_device_to_cpu(dst_fd) < 0)
    {
        release();
        std::exit(EXIT_FAILURE);
    }

    if (dma_sync_cpu_to_device(dst_fd) < 0)
    {
        release();
        std::exit(EXIT_FAILURE);
    }
});




    // 12. 释放资源
    release();

    if (!saved || ret < 0)
    {
        std::cerr << "Output failed!" << std::endl;
        return -1;
    }

    std::cout << "RGA Resize Success!" << std::endl;

    return 0;
}