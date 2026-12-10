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
#include <cstring>

#include <opencv2/opencv.hpp>

#include "im2d.h"
#include "RgaUtils.h"
#include "dma_alloc.h"

#include "rknn_engine.h"
#include "preprocess.h"
#include "postprocess.h"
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
        if (!active_) return;
        active_ = false;
        capture_.release_frame(frame_);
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

class VideoPreprocessor
{
public:
    explicit VideoPreprocessor(
        const rknn_tensor_mem *input_mem)
    {
        try
        {
            if (!input_mem ||
                input_mem->fd < 0 ||
                input_mem->offset != 0 ||
                input_mem->size < 320 * 320 * 3)
            {
                throw std::runtime_error(
                    "Invalid RKNN input memory");
            }

            // 320x180 RGB 中间缓冲区
            init_buffer(
                resize_buffer_,
                320, 180,
                RK_FORMAT_RGB_888,
                320 * 180 * 3
            );

            // 普通复制路径的对照缓冲区
            init_buffer(
                copy_buffer_,
                320, 320,
                RK_FORMAT_RGB_888,
                320 * 320 * 3
            );

            // 导入 RKNN 输入缓冲区
            rknn_handle_ = importbuffer_fd(
                input_mem->fd,
                input_mem->size
            );

            if (!rknn_handle_)
            {
                throw std::runtime_error(
                    "Import RKNN buffer failed");
            }

            rknn_image_ = wrapbuffer_handle(
                rknn_handle_,
                320, 320,
                RK_FORMAT_RGB_888
            );
        }
        catch (...)
        {
            release();
            throw;
        }
    }

    ~VideoPreprocessor()
    {
        release();
    }

    VideoPreprocessor(
        const VideoPreprocessor &) = delete;

    VideoPreprocessor &operator=(
        const VideoPreprocessor &) = delete;

    // zero_copy=true：直接写入 RKNN 输入缓冲区
    // zero_copy=false：写入普通 CMA 缓冲区
    LetterboxInfo process(
        const VIDEO_FRAME_INFO_S &frame,
        bool zero_copy = true)
    {
        const auto &vf = frame.stVFrame;

        if (vf.u32Width != 1280 ||
            vf.u32Height != 720 ||
            vf.u32VirWidth != 1280 ||
            vf.u32VirHeight != 720 ||
            vf.enPixelFormat != RK_FMT_YUV420SP ||
            vf.enCompressMode != COMPRESS_MODE_NONE)
        {
            throw std::runtime_error(
                "Unsupported VI frame layout");
        }

        int fd = RK_MPI_MB_Handle2Fd(vf.pMbBlk);

        auto size = RK_MPI_MB_GetSize(vf.pMbBlk);

        if (fd < 0 || size < 1280 * 720 * 3 / 2)
        {
            throw std::runtime_error(
                "Invalid VI buffer");
        }

        // 直接导入摄像头 DMA-BUF
        rga_buffer_handle_t src_handle =
            importbuffer_fd(fd, static_cast<int>(size));

        if (!src_handle)
        {
            throw std::runtime_error(
                "Import VI DMA-BUF failed");
        }

        try
        {
            rga_buffer_t src = wrapbuffer_handle(
                src_handle,
                vf.u32Width,
                vf.u32Height,
                RK_FORMAT_YCbCr_420_SP,
                vf.u32VirWidth,
                vf.u32VirHeight
            );

            // NV12 -> RGB888 + Resize
            IM_STATUS ret = imresize(
                src,
                resize_buffer_.image
            );

            check_rga(ret, "NV12 resize + CSC");

            // 选择普通缓冲区或 RKNN 输入缓冲区
            rga_buffer_t dst = zero_copy
                ? rknn_image_
                : copy_buffer_.image;

            // 上下各填充70像素
            ret = immakeBorder(
                resize_buffer_.image,
                dst,
                70, 70, 0, 0,
                IM_BORDER_CONSTANT,
                0x72727272
            );

            check_rga(ret, "Letterbox padding");
        }
        catch (...)
        {
            releasebuffer_handle(src_handle);
            throw;
        }

        releasebuffer_handle(src_handle);

        return {0.25f, 0, 70};
    }

    // 获取普通复制路径的 RGB 图像
    // 仅用于正确性对照，不参与零拷贝性能测试
    cv::Mat get_copy_image()
    {
        dma_sync_device_to_cpu(copy_buffer_.fd);

        cv::Mat result;

        try
        {
            cv::Mat image(
                320, 320,
                CV_8UC3,
                copy_buffer_.data
            );

            result = image.clone();
        }
        catch (...)
        {
            dma_sync_cpu_to_device(copy_buffer_.fd);
            throw;
        }

        dma_sync_cpu_to_device(copy_buffer_.fd);

        return result;
    }

private:
    struct DMABuffer
    {
        int fd = -1;
        void *data = nullptr;
        int size = 0;

        rga_buffer_handle_t handle = 0;
        rga_buffer_t image{};
    };

    DMABuffer resize_buffer_;
    DMABuffer copy_buffer_;

    rga_buffer_handle_t rknn_handle_ = 0;
    rga_buffer_t rknn_image_{};

    void check_rga(
        IM_STATUS ret,
        const char *name)
    {
        if (ret != IM_STATUS_SUCCESS)
        {
            std::cerr << name << ": "
                      << imStrError(ret)
                      << std::endl;

            throw std::runtime_error(name);
        }
    }

    void init_buffer(
        DMABuffer &buffer,
        int width,
        int height,
        int format,
        int size)
    {
        buffer.size = size;

        int ret = dma_buf_alloc(
            RV1106_CMA_HEAP_PATH,
            size,
            &buffer.fd,
            &buffer.data
        );

        if (ret != 0)
        {
            throw std::runtime_error(
                "DMA allocation failed");
        }

        buffer.handle = importbuffer_fd(
            buffer.fd,
            buffer.size
        );

        if (!buffer.handle)
        {
            throw std::runtime_error(
                "Import DMA buffer failed");
        }

        buffer.image = wrapbuffer_handle(
            buffer.handle,
            width,
            height,
            format
        );
    }

    void release_buffer(DMABuffer &buffer)
    {
        if (buffer.handle)
        {
            releasebuffer_handle(buffer.handle);
        }

        if (buffer.fd >= 0 && buffer.data)
        {
            dma_buf_free(
                buffer.size,
                &buffer.fd,
                buffer.data
            );
        }

        buffer = DMABuffer{};
    }

    void release()
    {
        // 只释放 RGA handle
        // RKNN 内存由 RKNNEngine 管理
        if (rknn_handle_)
        {
            releasebuffer_handle(rknn_handle_);
            rknn_handle_ = 0;
        }

        release_buffer(copy_buffer_);
        release_buffer(resize_buffer_);
    }
};

void compare_output(
    const std::vector<float> &a,
    const std::vector<float> &b,
    const char *name)
{
    if (a.size() != b.size() || a.empty())
    {
        throw std::runtime_error(
            "Output size mismatch");
    }

    double sum = 0.0;
    double max_error = 0.0;
    size_t diff_count = 0;

    for (size_t i = 0; i < a.size(); ++i)
    {
        double error = std::abs(
            static_cast<double>(a[i]) - b[i]
        );

        sum += error;

        max_error = std::max(max_error, error);

        if (error != 0)
            ++diff_count;
    }

    std::cout
        << name << '\n'
        << "Size       : " << a.size() << '\n'
        << "MAE        : " << sum / a.size() << '\n'
        << "Max Error  : " << max_error << '\n'
        << "Diff Count : " << diff_count << '\n'
        << "Result     : "
        << (diff_count == 0 ? "PASS" : "FAIL")
        << '\n';

    if (diff_count != 0)
    {
        throw std::runtime_error(
            "Zero-copy output mismatch");
    }
}

void verify_zero_copy(
    CaptureTest &capture,
    VideoPreprocessor &preprocessor,
    RKNNEngine &engine)
{
    std::cout
        << "\n========== Zero Copy Verification ==========\n";

    FrameGuard guard(capture);

    // 普通复制路径
    preprocessor.process(guard.get(), false);

    cv::Mat rgb = preprocessor.get_copy_image();

    engine.infer(rgb);

    auto copy_boxes = engine.get_output(0);
    auto copy_scores = engine.get_output(1);

    // 使用不同输入干扰，避免旧输入残留导致误判
    cv::Mat black = cv::Mat::zeros(320, 320, CV_8UC3);
    engine.infer(black);
    auto black_boxes = engine.get_output(0);
    auto black_scores = engine.get_output(1);
    if (black_boxes == copy_boxes && black_scores == copy_scores)
        throw std::runtime_error("Black input did not change outputs");

    // 零拷贝路径
    auto info = preprocessor.process(
        guard.get(), true
    );

    engine.infer_zero_copy();

    auto zero_boxes = engine.get_output(0);
    auto zero_scores = engine.get_output(1);

    // 比较推理输出
    compare_output(
        copy_boxes, zero_boxes, "Boxes"
    );

    compare_output(
        copy_scores, zero_scores, "Scores"
    );

    // 后处理
    auto detections = postprocess(
        zero_boxes,
        zero_scores,
        info,
        1280, 720,
        0.25f,
        0.45f
    );

    std::cout << "Face Count: "
              << detections.size()
              << std::endl;

    // 保存原始视频帧，仅用于图像验证
    capture.save_frame(guard.get());

    guard.release();

    // 读取刚刚保存的 NV12 图像
    cv::Mat nv12(720 * 3 / 2, 1280, CV_8UC1);

    std::ifstream file(
        OUTPUT_PATH, std::ios::binary
    );

    file.read(
        reinterpret_cast<char *>(nv12.data),
        nv12.total()
    );

    if (!file)
    {
        throw std::runtime_error(
            "Read NV12 failed");
    }

    cv::Mat bgr;

    cv::cvtColor(
        nv12, bgr,
        cv::COLOR_YUV2BGR_NV12
    );

    // 绘制检测框
    for (const auto &det : detections)
    {
        cv::rectangle(
            bgr,
            cv::Point(det.x1, det.y1),
            cv::Point(det.x2, det.y2),
            cv::Scalar(0, 255, 0),
            2
        );

        cv::putText(
            bgr,
            std::to_string(det.score).substr(0, 4),
            cv::Point(det.x1, det.y1 - 5),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(0, 255, 0),
            1
        );
    }

    if (!cv::imwrite(
        "results/video/detection.jpg", bgr))
    {
        throw std::runtime_error(
            "Save detection image failed");
    }

    std::cout
        << "[PASS] Zero-copy verification\n"
        << "Saved: results/video/detection.jpg\n";
}
struct VideoTime
{
    double capture_ms = 0;
    double preprocess_ms = 0;
    double inference_ms = 0;
    double dequantize_ms = 0;
    double postprocess_ms = 0;
    double total_ms = 0;
};

VideoTime detect_frame(
    CaptureTest &capture,
    VideoPreprocessor &preprocessor,
    RKNNEngine &engine)
{
    VideoTime time;

    auto t0 = Clock::now();

    // 获取视频帧
    FrameGuard guard(capture);

    auto t1 = Clock::now();

    // RGA 直接写入 RKNN 输入内存
    auto info = preprocessor.process(
        guard.get(), true
    );

    // RGA 已同步完成，提前归还摄像头缓冲区
    guard.release();

    auto t2 = Clock::now();

    // NPU 推理
    auto inference = engine.infer_zero_copy();

    auto t3 = Clock::now();

    // 输出反量化
    auto boxes = engine.get_output(0);
    auto scores = engine.get_output(1);

    auto t4 = Clock::now();

    // YOLO 后处理
    auto detections = postprocess(
        boxes,
        scores,
        info,
        1280, 720,
        0.25f,
        0.45f
    );

    auto t5 = Clock::now();

    time.capture_ms = elapsed_ms(t0, t1);
    time.preprocess_ms = elapsed_ms(t1, t2);
    time.inference_ms = inference.inference_ms;
    time.dequantize_ms = elapsed_ms(t3, t4);
    time.postprocess_ms = elapsed_ms(t4, t5);
    time.total_ms = elapsed_ms(t0, t5);

    return time;
}

void benchmark_video(
    CaptureTest &capture,
    VideoPreprocessor &preprocessor,
    RKNNEngine &engine)
{
    std::cout
        << "\n========== Video Benchmark ==========\n";

    // 完整检测链路预热
    for (int i = 0; i < WARMUP && !quit; ++i)
    {
        detect_frame(
            capture, preprocessor, engine
        );
    }

    if (quit)
        return;

    std::vector<double> round_means;
    std::vector<double> round_fps;

    auto before = capture.query_status();

    for (int round = 0;
         round < ROUNDS && !quit;
         ++round)
    {
        VideoTime sum;

        std::vector<double> times;
        times.reserve(ITERATIONS);

        auto start = Clock::now();

        for (int i = 0;
             i < ITERATIONS && !quit;
             ++i)
        {
            auto time = detect_frame(
                capture,
                preprocessor,
                engine
            );

            sum.capture_ms += time.capture_ms;
            sum.preprocess_ms += time.preprocess_ms;
            sum.inference_ms += time.inference_ms;
            sum.dequantize_ms += time.dequantize_ms;
            sum.postprocess_ms += time.postprocess_ms;
            sum.total_ms += time.total_ms;

            times.push_back(time.total_ms);
        }

        auto end = Clock::now();

        if (times.empty())
            break;

        double n = times.size();

        double avg = sum.total_ms / n;

        double fps =
            n * 1000.0 / elapsed_ms(start, end);

        if (times.size() == ITERATIONS)
        {
            round_means.push_back(avg);
            round_fps.push_back(fps);
        }

        std::cout
            << "\nRound " << round + 1 << '\n'
            << "Frames       : " << times.size() << '\n'
            << "Capture      : " << sum.capture_ms / n << " ms\n"
            << "Preprocess   : " << sum.preprocess_ms / n << " ms\n"
            << "Input Copy   : 0.000 ms\n"
            << "Inference    : " << sum.inference_ms / n << " ms\n"
            << "Dequantize   : " << sum.dequantize_ms / n << " ms\n"
            << "Postprocess  : " << sum.postprocess_ms / n << " ms\n"
            << "Mean         : " << avg << " ms\n"
            << "Min          : "
            << *std::min_element(times.begin(), times.end())
            << " ms\n"
            << "Max          : "
            << *std::max_element(times.begin(), times.end())
            << " ms\n"
            << "P95          : "
            << percentile95(times) << " ms\n"
            << "FPS          : " << fps << '\n';
    }

    if (!round_means.empty())
    {
        std::cout
            << "\n========== Benchmark Summary ==========\n"
            << "Mean Time : " << mean(round_means) << " ms\n"
            << "Std Time  : " << stddev(round_means) << " ms\n"
            << "Mean FPS  : " << mean(round_fps) << '\n'
            << "Std FPS   : " << stddev(round_fps) << '\n';
    }

    auto after = capture.query_status();

    std::cout
        << "\n========== VI Statistics ==========\n"
        << "Input Lost  : "
        << after.u32InputLostFrame
             - before.u32InputLostFrame << '\n'
        << "Output Lost : "
        << after.u32OutputLostFrame
             - before.u32OutputLostFrame << '\n'
        << "VB Fail     : "
        << after.u32VbFail
             - before.u32VbFail << '\n';
}
int main()
{
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::cout << std::fixed
              << std::setprecision(3);

    try
    {
        // 初始化摄像头
        CaptureTest capture;
        capture.init();

        // 初始化 RKNN
        RKNNEngine engine(
            "models/yolov5_face_split.rknn"
        );

        // 将 RKNN 输入内存绑定到 RGA
        VideoPreprocessor preprocessor(
            engine.get_input_mem()
        );

        // 摄像头预热，等待自动曝光稳定
        for (int i = 0;
             i < WARMUP && !quit;
             ++i)
        {
            FrameGuard guard(capture);
            guard.release();
        }

        if (quit)
            return 0;

        // 验证同一帧的两种推理路径
        verify_zero_copy(
            capture,
            preprocessor,
            engine
        );

        // 完整视频检测性能测试
        benchmark_video(
            capture,
            preprocessor,
            engine
        );

        capture.print_status();

        std::cout << (quit ? "\nTest interrupted\n" : "\nVideo zero-copy test completed\n");
    }
    catch (const std::exception &e)
    {
        std::cerr << "Test failed: "
                  << e.what()
                  << std::endl;

        return 1;
    }

    return 0;
}