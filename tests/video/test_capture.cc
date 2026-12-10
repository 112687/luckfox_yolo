#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <csignal>
#include <cstdint>

#include "rk_mpi_sys.h"
#include "rk_mpi_vi.h"
#include "rk_mpi_mb.h"
#include "rk_aiq_user_api2_sysctl.h"

using Clock = std::chrono::steady_clock;

constexpr int DEV_ID = 0;
constexpr int PIPE_ID = 0;
constexpr int CHN_ID = 0;

constexpr int WIDTH = 1280;
constexpr int HEIGHT = 720;
constexpr int BUF_COUNT = 2;

constexpr int WARMUP = 50;
constexpr int ITERATIONS = 200;
constexpr int ROUNDS = 3;
constexpr int TIMEOUT_MS = 1000;

constexpr const char *IQ_DIR =
    "/oem/usr/share/iqfiles";

constexpr const char *OUTPUT_PATH =
    "results/video/frame.nv12";

volatile std::sig_atomic_t quit = 0;

void signal_handler(int)
{
    quit = 1;
}

// 检查接口返回值
void check_ret(int ret, const char *name)
{
    if (ret != 0)
    {
        std::cerr << name << " failed: 0x"
                  << std::hex
                  << static_cast<uint32_t>(ret)
                  << std::dec << std::endl;

        throw std::runtime_error(name);
    }
}

// 视频采集测试类
class CaptureTest
{
public:
    CaptureTest() = default;

    ~CaptureTest()
    {
        release();
    }

    CaptureTest(const CaptureTest &) = delete;
    CaptureTest &operator=(const CaptureTest &) = delete;

    // 初始化 ISP、MPI、VI
    void init()
    {
        init_isp();
        init_mpi();
        init_vi_dev();
        init_vi_chn();
    }

    // 获取一帧视频
    VIDEO_FRAME_INFO_S get_frame()
    {
        VIDEO_FRAME_INFO_S frame{};

        check_ret(
            RK_MPI_VI_GetChnFrame(
                PIPE_ID,
                CHN_ID,
                &frame,
                TIMEOUT_MS),
            "RK_MPI_VI_GetChnFrame"
        );

        return frame;
    }

    // 归还视频帧
    void release_frame(VIDEO_FRAME_INFO_S &frame)
    {
        check_ret(
            RK_MPI_VI_ReleaseChnFrame(
                PIPE_ID,
                CHN_ID,
                &frame),
            "RK_MPI_VI_ReleaseChnFrame"
        );
    }

    // 打印视频帧信息
    void print_frame_info(
        const VIDEO_FRAME_INFO_S &frame)
    {
        const auto &vframe = frame.stVFrame;

        void *addr = RK_MPI_MB_Handle2VirAddr(
            vframe.pMbBlk
        );

        int fd = RK_MPI_MB_Handle2Fd(
            vframe.pMbBlk
        );

        auto size = RK_MPI_MB_GetSize(
            vframe.pMbBlk
        );

        std::cout << "\n========== Frame Info ==========\n";

        std::cout
            << "Width          : " << vframe.u32Width << '\n'
            << "Height         : " << vframe.u32Height << '\n'
            << "Virtual Width  : " << vframe.u32VirWidth << '\n'
            << "Virtual Height : " << vframe.u32VirHeight << '\n'
            << "Pixel Format   : " << vframe.enPixelFormat << '\n'
            << "Compress Mode  : " << vframe.enCompressMode << '\n'
            << "Virtual Addr   : " << addr << '\n'
            << "DMA-BUF FD     : " << fd << '\n'
            << "Buffer Size    : " << size << " bytes\n"
            << "Frame Seq      : " << vframe.u32TimeRef << '\n'
            << "PTS            : " << vframe.u64PTS << " us\n";

        std::cout << "DMA-BUF Test   : "
                  << (fd >= 0 ? "PASS" : "FAIL")
                  << std::endl;
    }

    // 保存紧密排列的 NV12 图像
    void save_frame(const VIDEO_FRAME_INFO_S &frame)
    {
        const auto &vframe = frame.stVFrame;

        if (vframe.enPixelFormat != RK_FMT_YUV420SP ||
            vframe.enCompressMode != COMPRESS_MODE_NONE)
        {
            throw std::runtime_error(
                "Unsupported frame format"
            );
        }

        auto *data = static_cast<uint8_t *>(
            RK_MPI_MB_Handle2VirAddr(vframe.pMbBlk)
        );

        if (!data)
        {
            throw std::runtime_error(
                "Invalid frame address"
            );
        }

        const uint32_t width = vframe.u32Width;
        const uint32_t height = vframe.u32Height;

        const uint32_t stride = vframe.u32VirWidth;
        const uint32_t vir_height = vframe.u32VirHeight;

        if (width == 0 || height == 0 ||
            width % 2 != 0 || height % 2 != 0 ||
            stride < width || vir_height < height ||
            stride % 2 != 0 || vir_height % 2 != 0)
        {
            throw std::runtime_error(
                "Invalid NV12 layout"
            );
        }

        const size_t y_size =
            static_cast<size_t>(stride) * vir_height;

        const size_t required_size =
            y_size + y_size / 2;

        const auto buffer_size =
            RK_MPI_MB_GetSize(vframe.pMbBlk);

        if (buffer_size < required_size)
        {
            throw std::runtime_error(
                "Frame buffer too small"
            );
        }

        std::ofstream file(
            OUTPUT_PATH, std::ios::binary
        );

        if (!file)
        {
            throw std::runtime_error(
                "Open output file failed"
            );
        }

        // 硬件写入后，CPU读取前进行缓存同步
        check_ret(
            RK_MPI_SYS_MmzFlushCache(
                vframe.pMbBlk, RK_TRUE),
            "RK_MPI_SYS_MmzFlushCache"
        );

        // Y 平面：逐行保存有效数据
        for (uint32_t y = 0; y < height; ++y)
        {
            file.write(
                reinterpret_cast<const char *>(
                    data + static_cast<size_t>(y) * stride
                ),
                width
            );
        }

        // UV 平面
        const uint8_t *uv = data + y_size;

        for (uint32_t y = 0; y < height / 2; ++y)
        {
            file.write(
                reinterpret_cast<const char *>(
                    uv + static_cast<size_t>(y) * stride
                ),
                width
            );
        }

        file.close();

        if (!file)
        {
            throw std::runtime_error(
                "Write NV12 file failed"
            );
        }

        std::cout << "\n========== Save Frame ==========\n";

        std::cout << "Output: " << OUTPUT_PATH << '\n';

        std::cout << "Size  : "
                  << static_cast<size_t>(width)
                         * height * 3 / 2
                  << " bytes\n";
    }

    // 获取 VI 通道状态
    VI_CHN_STATUS_S query_status()
    {
        VI_CHN_STATUS_S status{};

        check_ret(
            RK_MPI_VI_QueryChnStatus(
                PIPE_ID,
                CHN_ID,
                &status),
            "RK_MPI_VI_QueryChnStatus"
        );

        return status;
    }

    void print_status()
    {
        auto status = query_status();

        std::cout << "\n========== VI Status ==========\n";

        std::cout
            << "Width       : " << status.stSize.u32Width << '\n'
            << "Height      : " << status.stSize.u32Height << '\n'
            << "Enable      : " << status.bEnable << '\n'
            << "Frame ID    : " << status.u32CurFrameID << '\n'
            << "Frame Rate  : " << status.u32FrameRate << '\n'
            << "Input Lost  : " << status.u32InputLostFrame << '\n'
            << "Output Lost : " << status.u32OutputLostFrame << '\n'
            << "VB Fail     : " << status.u32VbFail << '\n';
    }

private:
    rk_aiq_sys_ctx_t *aiq_ctx_ = nullptr;

    bool isp_started_ = false;
    bool mpi_initialized_ = false;
    bool dev_enabled_ = false;
    bool chn_enabled_ = false;

    void init_isp()
    {
        rk_aiq_static_info_t info{};

        check_ret(
            rk_aiq_uapi2_sysctl_enumStaticMetas(
                0, &info),
            "enumStaticMetas"
        );

        std::cout << "Sensor: "
                  << info.sensor_info.sensor_name
                  << std::endl;

        aiq_ctx_ = rk_aiq_uapi2_sysctl_init(
            info.sensor_info.sensor_name,
            IQ_DIR,
            nullptr,
            nullptr
        );

        if (!aiq_ctx_)
        {
            throw std::runtime_error(
                "ISP init failed"
            );
        }

        check_ret(
            rk_aiq_uapi2_sysctl_prepare(
                aiq_ctx_,
                0,
                0,
                RK_AIQ_WORKING_MODE_NORMAL),
            "ISP prepare"
        );

        check_ret(
            rk_aiq_uapi2_sysctl_start(aiq_ctx_),
            "ISP start"
        );

        isp_started_ = true;

        std::cout << "[PASS] ISP init\n";
    }

    void init_mpi()
    {
        check_ret(
            RK_MPI_SYS_Init(),
            "RK_MPI_SYS_Init"
        );

        mpi_initialized_ = true;

        std::cout << "[PASS] MPI init\n";
    }

    void init_vi_dev()
    {
        VI_DEV_ATTR_S dev_attr{};

        int ret = RK_MPI_VI_GetDevAttr(
            DEV_ID, &dev_attr
        );

        if (ret == RK_ERR_VI_NOT_CONFIG)
        {
            check_ret(
                RK_MPI_VI_SetDevAttr(
                    DEV_ID, &dev_attr),
                "RK_MPI_VI_SetDevAttr"
            );
        }
        else
        {
            check_ret(ret, "RK_MPI_VI_GetDevAttr");
        }

        // 独立测试不接管已经启用的设备
        if (RK_MPI_VI_GetDevIsEnable(DEV_ID)
            == RK_SUCCESS)
        {
            throw std::runtime_error(
                "VI device already enabled"
            );
        }

        check_ret(
            RK_MPI_VI_EnableDev(DEV_ID),
            "RK_MPI_VI_EnableDev"
        );

        dev_enabled_ = true;

        VI_DEV_BIND_PIPE_S bind_pipe{};

        bind_pipe.u32Num = 1;
        bind_pipe.PipeId[0] = PIPE_ID;

        check_ret(
            RK_MPI_VI_SetDevBindPipe(
                DEV_ID, &bind_pipe),
            "RK_MPI_VI_SetDevBindPipe"
        );

        std::cout << "[PASS] VI device init\n";
    }

    void init_vi_chn()
    {
        VI_CHN_ATTR_S attr{};

        attr.stIspOpt.u32BufCount = BUF_COUNT;

        attr.stIspOpt.enMemoryType =
            VI_V4L2_MEMORY_TYPE_DMABUF;

        attr.stSize.u32Width = WIDTH;
        attr.stSize.u32Height = HEIGHT;

        attr.enPixelFormat = RK_FMT_YUV420SP;
        attr.enCompressMode = COMPRESS_MODE_NONE;

        attr.u32Depth = BUF_COUNT;

        // 不主动限制输入和输出帧率
        attr.stFrameRate.s32SrcFrameRate = -1;
        attr.stFrameRate.s32DstFrameRate = -1;

        check_ret(
            RK_MPI_VI_SetChnAttr(
                PIPE_ID, CHN_ID, &attr),
            "RK_MPI_VI_SetChnAttr"
        );

        check_ret(
            RK_MPI_VI_EnableChn(
                PIPE_ID, CHN_ID),
            "RK_MPI_VI_EnableChn"
        );

        chn_enabled_ = true;

        std::cout << "[PASS] VI channel init\n";
    }

    // 按初始化的反向顺序释放资源
    void release()
    {
        std::cout << "\n========== Release ==========\n";

        if (chn_enabled_)
        {
            int ret = RK_MPI_VI_DisableChn(
                PIPE_ID, CHN_ID
            );

            std::cout << "Disable VI channel: "
                      << ret << '\n';

            chn_enabled_ = false;
        }

        if (dev_enabled_)
        {
            int ret = RK_MPI_VI_DisableDev(DEV_ID);

            std::cout << "Disable VI device: "
                      << ret << '\n';

            dev_enabled_ = false;
        }

        if (aiq_ctx_)
        {
            if (isp_started_)
            {
                rk_aiq_uapi2_sysctl_stop(
                    aiq_ctx_, false
                );
            }

            rk_aiq_uapi2_sysctl_deinit(aiq_ctx_);

            aiq_ctx_ = nullptr;
            isp_started_ = false;

            std::cout << "ISP released\n";
        }

        if (mpi_initialized_)
        {
            RK_MPI_SYS_Exit();

            mpi_initialized_ = false;

            std::cout << "MPI released\n";
        }
    }
};

// 保证异常发生时也能归还视频帧
class FrameGuard
{
public:
    explicit FrameGuard(CaptureTest &capture)
        : capture_(capture),
          frame_(capture.get_frame())
    {
    }

    ~FrameGuard()
    {
        if (active_)
        {
            try
            {
                capture_.release_frame(frame_);
            }
            catch (...)
            {
                std::cerr << "Release frame failed\n";
            }
        }
    }

    FrameGuard(const FrameGuard &) = delete;
    FrameGuard &operator=(const FrameGuard &) = delete;

    const VIDEO_FRAME_INFO_S &get() const
    {
        return frame_;
    }

    void release()
    {
        capture_.release_frame(frame_);
        active_ = false;
    }

private:
    CaptureTest &capture_;
    VIDEO_FRAME_INFO_S frame_{};
    bool active_ = true;
};

double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(
        end - start
    ).count();
}

double mean(const std::vector<double> &values)
{
    return std::accumulate(
        values.begin(), values.end(), 0.0
    ) / values.size();
}

// 计算样本标准差
double stddev(const std::vector<double> &values)
{
    if (values.size() < 2)
        return 0.0;

    double avg = mean(values);
    double sum = 0.0;

    for (double value : values)
    {
        sum += (value - avg) * (value - avg);
    }

    return std::sqrt(sum / (values.size() - 1));
}

double percentile95(std::vector<double> values)
{
    std::sort(values.begin(), values.end());

    size_t index = static_cast<size_t>(
        std::ceil(values.size() * 0.95)
    ) - 1;

    return values[index];
}

// 连续采集性能测试
void benchmark(CaptureTest &capture)
{
    std::vector<double> round_means;
    std::vector<double> round_fps;

    auto status_before = capture.query_status();

    std::cout << "\n========== Capture Benchmark ==========\n";

    for (int round = 0; round < ROUNDS && !quit; ++round)
    {
        std::vector<double> times;
        times.reserve(ITERATIONS);

        int invalid_fd_count = 0;

        uint64_t first_pts = 0;
        uint64_t last_pts = 0;

        auto round_start = Clock::now();

        for (int i = 0; i < ITERATIONS && !quit; ++i)
        {
            auto start = Clock::now();

            FrameGuard guard(capture);

            const auto &frame = guard.get();

            int fd = RK_MPI_MB_Handle2Fd(
                frame.stVFrame.pMbBlk
            );

            if (fd < 0)
                ++invalid_fd_count;

            uint64_t pts = frame.stVFrame.u64PTS;

            if (i == 0)
                first_pts = pts;

            last_pts = pts;

            guard.release();

            auto end = Clock::now();

            times.push_back(elapsed_ms(start, end));
        }

        auto round_end = Clock::now();

        if (times.empty())
            break;

        double avg = mean(times);

        double total_ms = elapsed_ms(
            round_start, round_end
        );

        double fps =
            times.size() * 1000.0 / total_ms;

        double pts_fps = 0.0;

        if (last_pts > first_pts && times.size() > 1)
        {
            pts_fps =
                (times.size() - 1) * 1000000.0
                / (last_pts - first_pts);
        }

        if (times.size() == ITERATIONS)
        {
            round_means.push_back(avg);
            round_fps.push_back(fps);
        }

        std::cout << "\nRound " << round + 1 << '\n';

        std::cout
            << "Frames       : " << times.size() << '\n'
            << "Mean         : " << avg << " ms\n"
            << "Min          : "
            << *std::min_element(times.begin(), times.end())
            << " ms\n"
            << "Max          : "
            << *std::max_element(times.begin(), times.end())
            << " ms\n"
            << "P95          : " << percentile95(times)
            << " ms\n"
            << "FPS          : " << fps << '\n'
            << "PTS FPS      : " << pts_fps << '\n'
            << "Invalid FD   : " << invalid_fd_count << '\n';
    }

    if (!round_means.empty())
    {
        std::cout << "\n========== Benchmark Summary ==========\n";

        std::cout
            << "Mean Capture Time : "
            << mean(round_means) << " ms\n"
            << "Std Capture Time  : "
            << stddev(round_means) << " ms\n"
            << "Mean FPS          : "
            << mean(round_fps) << '\n'
            << "Std FPS           : "
            << stddev(round_fps) << '\n';
    }

    auto status_after = capture.query_status();

    std::cout << "\n========== Lost Frame Statistics ==========\n";

    std::cout
        << "Input Lost  : "
        << status_after.u32InputLostFrame
             - status_before.u32InputLostFrame
        << '\n'
        << "Output Lost : "
        << status_after.u32OutputLostFrame
             - status_before.u32OutputLostFrame
        << '\n'
        << "VB Fail     : "
        << status_after.u32VbFail
             - status_before.u32VbFail
        << '\n';
}

int main()
{
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::cout << std::fixed << std::setprecision(3);

    try
    {
        CaptureTest capture;

        // 1. 初始化
        capture.init();

        // 2. 预热
        std::cout << "\n========== Warmup ==========\n";

        for (int i = 0; i < WARMUP && !quit; ++i)
        {
            FrameGuard guard(capture);
            guard.release();
        }

        if (quit)
            return 0;

        std::cout << "[PASS] Warmup completed\n";

        // 3. 检查内存布局和 DMA-BUF
        // 4. 保存单帧 NV12
        {
            FrameGuard guard(capture);

            capture.print_frame_info(guard.get());
            capture.save_frame(guard.get());

            guard.release();
        }

        // 5. 查看 VI 通道状态
        capture.print_status();

        // 6. 性能测试
        benchmark(capture);

        // 7. 查看最终状态
        capture.print_status();

        std::cout << "\nCapture test completed\n";
    }
    catch (const std::exception &e)
    {
        std::cerr << "\nTest failed: "
                  << e.what() << std::endl;

        return 1;
    }

    return 0;
}