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

        // 平均耗时
        double mean = std::accumulate(
                          times.begin(), times.end(), 0.0) /
                      iterations;

        round_means.push_back(mean);

        // 最小值、最大值和P95
        std::sort(times.begin(), times.end());

        double min_ms = times.front();
        double max_ms = times.back();

        double p95 = times[static_cast<int>(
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

    // 样本标准差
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

// DMA缓冲区结构体
struct DMABuffer
{
    int fd = -1;
    void *data = nullptr;
    int size = 0;

    rga_buffer_handle_t handle = 0;
    rga_buffer_t image{};
};

// 初始化DMA缓冲区
bool init_buffer(DMABuffer &buffer,
                 int width,
                 int height,
                 int format)
{
    buffer.size = width * height * 3;

    // 申请CMA内存
    if (dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            buffer.size,
            &buffer.fd,
            &buffer.data) < 0)
    {
        std::cerr << "Allocate CMA failed!" << std::endl;
        return false;
    }

    // 导入DMA-BUF
    buffer.handle = importbuffer_fd(
        buffer.fd,
        buffer.size);

    if (!buffer.handle)
    {
        std::cerr << "Import DMA buffer failed!" << std::endl;
        return false;
    }

    // 封装RGA图像
    buffer.image = wrapbuffer_handle(
        buffer.handle,
        width,
        height,
        format);

    return true;
}

// 释放DMA缓冲区
void release_buffer(DMABuffer &buffer)
{
    if (buffer.handle)
    {
        releasebuffer_handle(buffer.handle);
        buffer.handle = 0;
    }

    if (buffer.fd >= 0)
    {
        dma_buf_free(
            buffer.size,
            &buffer.fd,
            buffer.data);

        buffer.data = nullptr;
    }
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

    int src_w = src.cols;
    int src_h = src.rows;

    int target_w = 320;
    int target_h = 320;

    // 2. 计算Letterbox参数
    float scale = std::min(
        static_cast<float>(target_w) / src_w,
        static_cast<float>(target_h) / src_h);

    int resize_w = static_cast<int>(
        std::round(src_w * scale));

    int resize_h = static_cast<int>(
        std::round(src_h * scale));

    int left = (target_w - resize_w) / 2;
    int right = target_w - resize_w - left;

    int top = (target_h - resize_h) / 2;
    int bottom = target_h - resize_h - top;

    std::cout << "Source: "
              << src_w << " x " << src_h << std::endl;

    std::cout << "Resize: "
              << resize_w << " x " << resize_h << std::endl;

    std::cout << "Padding: "
              << top << ", "
              << bottom << ", "
              << left << ", "
              << right << std::endl;

    // 3. 定义三块DMA缓冲区
    DMABuffer src_buffer;
    DMABuffer resize_rgb_buffer;
    DMABuffer rgb_buffer;

    // 统一释放资源
    auto release = [&]()
    {
        release_buffer(rgb_buffer);
        release_buffer(resize_rgb_buffer);
        release_buffer(src_buffer);
    };

    // 4. 初始化DMA缓冲区
    if (!init_buffer(
            src_buffer,
            src_w,
            src_h,
            RK_FORMAT_BGR_888) ||

        !init_buffer(
            resize_rgb_buffer,
            resize_w,
            resize_h,
            RK_FORMAT_RGB_888) ||

        !init_buffer(
            rgb_buffer,
            target_w,
            target_h,
            RK_FORMAT_RGB_888))
    {
        release();
        return -1;
    }

    // 输出CMA内存申请量
    int total_size = src_buffer.size +
                     resize_rgb_buffer.size +
                     rgb_buffer.size;

    std::cout << "DMA Buffer Count: 3" << std::endl;

    std::cout << "DMA Memory: "
              << total_size / 1024.0
              << " KiB" << std::endl;

    // 统一处理错误
    auto fail = [&](const char *message)
    {
        std::cerr << message << std::endl;
        release();
        std::exit(EXIT_FAILURE);
    };

    // 检查RGA执行结果
    auto check_status = [&](IM_STATUS status)
    {
        if (status != IM_STATUS_SUCCESS)
            fail(imStrError(status));
    };

    // 5. 输入数据拷贝
    auto copy_input = [&]()
    {
        // 开始CPU访问DMA缓冲区
        if (dma_sync_device_to_cpu(src_buffer.fd) < 0)
            fail("Input sync failed!");

        memcpy(
            src_buffer.data,
            src.data,
            src_buffer.size);

        // 结束CPU访问DMA缓冲区
        if (dma_sync_cpu_to_device(src_buffer.fd) < 0)
            fail("Input sync failed!");
    };

    // 6. OpenCV Letterbox
    cv::Mat cpu_resize;
    cv::Mat cpu_padding;
    cv::Mat cpu_rgb;

    auto opencv_letterbox = [&]()
    {
        // Resize
        cv::resize(
            src,
            cpu_resize,
            cv::Size(resize_w, resize_h),
            0,
            0,
            cv::INTER_LINEAR);

        // Padding
        cv::copyMakeBorder(
            cpu_resize,
            cpu_padding,
            top,
            bottom,
            left,
            right,
            cv::BORDER_CONSTANT,
            cv::Scalar(114, 114, 114));

        // BGR转RGB
        cv::cvtColor(
            cpu_padding,
            cpu_rgb,
            cv::COLOR_BGR2RGB);
    };

    // 7. RGA融合Letterbox
    auto rga_letterbox = [&]()
    {
        // 尝试融合Resize和CvtColor
        // 输入：1024x768 BGR
        // 输出：320x240 RGB
        check_status(
            imresize(
                src_buffer.image,
                resize_rgb_buffer.image));

        // Padding
        // 输入：320x240 RGB
        // 输出：320x320 RGB
        check_status(
            immakeBorder(
                resize_rgb_buffer.image,
                rgb_buffer.image,
                top,
                bottom,
                left,
                right,
                IM_BORDER_CONSTANT,
                0x72727272));
    };

    // 8. 首次执行，验证正确性
    opencv_letterbox();

    copy_input();

    rga_letterbox();

    // 开始CPU访问输出缓冲区
    if (dma_sync_device_to_cpu(rgb_buffer.fd) < 0)
        fail("Output sync failed!");

    cv::Mat rga_rgb(
        target_h,
        target_w,
        CV_8UC3,
        rgb_buffer.data);

    // 9. 计算像素误差
    cv::Mat diff;

    cv::absdiff(cpu_rgb, rga_rgb, diff);

    cv::Scalar channel_mae = cv::mean(diff);

    double mae = (
        channel_mae[0] +
        channel_mae[1] +
        channel_mae[2]) / 3.0;

    double max_error;

    cv::minMaxLoc(
        diff.reshape(1),
        nullptr,
        &max_error);

    std::cout << "Pixel MAE: "
              << mae << std::endl;

    std::cout << "Max Error: "
              << max_error << std::endl;

    // 10. 保存对比图像
    cv::Mat cpu_bgr;
    cv::Mat rga_bgr;

    // imwrite需要BGR格式
    cv::cvtColor(
        cpu_rgb,
        cpu_bgr,
        cv::COLOR_RGB2BGR);

    cv::cvtColor(
        rga_rgb,
        rga_bgr,
        cv::COLOR_RGB2BGR);

    bool cpu_saved = cv::imwrite(
        "cpu_letterbox.jpg", cpu_bgr);

    bool rga_saved = cv::imwrite(
        "rga_letterbox_fused.jpg", rga_bgr);

    // 结束CPU访问输出缓冲区
    if (dma_sync_cpu_to_device(rgb_buffer.fd) < 0)
        fail("Output sync failed!");

    if (!cpu_saved || !rga_saved)
        fail("Save image failed!");

    // 11. OpenCV完整Letterbox性能测试
    benchmark("OpenCV Letterbox", [&]()
    {
        opencv_letterbox();
    });

    // 12. RGA融合Letterbox性能测试
    // 仅统计RGA算子执行耗时
    benchmark("RGA Fused Letterbox", [&]()
    {
        rga_letterbox();
    });

    // 13. RGA融合Letterbox Full性能测试
    // 包含输入拷贝和Cache同步
    benchmark("RGA Fused Letterbox Full", [&]()
    {
        // 输入数据拷贝
        copy_input();

        // RGA融合预处理
        rga_letterbox();

        // 输出缓冲区同步
        if (dma_sync_device_to_cpu(rgb_buffer.fd) < 0)
            fail("Output sync failed!");

        if (dma_sync_cpu_to_device(rgb_buffer.fd) < 0)
            fail("Output sync failed!");
    });

    // 14. 释放资源
    release();

    std::cout << "RGA Fused Letterbox Success!"
              << std::endl;

    return 0;
}