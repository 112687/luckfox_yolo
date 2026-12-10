#include "video_capture.h"

#include <iostream>
#include <stdexcept>
#include <cstdint>

namespace
{
    // 检查硬件接口返回值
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
}

VICapture::VICapture(
    int width,
    int height,
    const std::string &iq_dir,
    int buf_count,
    int depth)
    : width_(width),
      height_(height),
      iq_dir_(iq_dir),
      buf_count_(buf_count),
      depth_(depth)
{
    if (width_ <= 0 || height_ <= 0 ||
        width_ % 2 != 0 || height_ % 2 != 0)
    {
        throw std::invalid_argument(
            "Invalid video resolution"
        );
    }

    if (buf_count_ <= 0 ||
        depth_ < 0 ||
        depth_ > buf_count_)
    {
        throw std::invalid_argument(
            "Invalid VI buffer parameters"
        );
    }

    try
    {
        init_isp();
        init_mpi();
        init_vi_dev();
        init_vi_chn();

        std::cout << "VideoCapture initialized: "
                  << width_ << "x" << height_
                  << " | Buffers: " << buf_count_
                  << " | Depth: " << depth_
                  << std::endl;
    }
    catch (...)
    {
        release();
        throw;
    }
}

// 析构函数
VICapture::~VICapture()
{
    release();
}

// 初始化 ISP
void VICapture::init_isp()
{
    rk_aiq_static_info_t info{};

    check_ret(
        rk_aiq_uapi2_sysctl_enumStaticMetas(
            0, &info
        ),
        "enumStaticMetas"
    );

    aiq_ctx_ = rk_aiq_uapi2_sysctl_init(
        info.sensor_info.sensor_name,
        iq_dir_.c_str(),
        nullptr,
        nullptr
    );

    if (!aiq_ctx_)
    {
        throw std::runtime_error(
            "ISP initialization failed"
        );
    }

    check_ret(
        rk_aiq_uapi2_sysctl_prepare(
            aiq_ctx_,
            0,
            0,
            RK_AIQ_WORKING_MODE_NORMAL
        ),
        "ISP prepare"
    );

    check_ret(
        rk_aiq_uapi2_sysctl_start(aiq_ctx_),
        "ISP start"
    );

    isp_started_ = true;
}

// 初始化 MPI
void VICapture::init_mpi()
{
    check_ret(
        RK_MPI_SYS_Init(),
        "RK_MPI_SYS_Init"
    );

    mpi_initialized_ = true;
}

// 初始化 VI Device
void VICapture::init_vi_dev()
{
    VI_DEV_ATTR_S attr{};

    int ret = RK_MPI_VI_GetDevAttr(
        dev_id_,
        &attr
    );

    if (ret == RK_ERR_VI_NOT_CONFIG)
    {
        check_ret(
            RK_MPI_VI_SetDevAttr(
                dev_id_,
                &attr
            ),
            "RK_MPI_VI_SetDevAttr"
        );
    }
    else
    {
        check_ret(
            ret,
            "RK_MPI_VI_GetDevAttr"
        );
    }

    // 避免接管其他程序已经启用的设备
    if (RK_MPI_VI_GetDevIsEnable(dev_id_)
        == RK_SUCCESS)
    {
        throw std::runtime_error(
            "VI device already enabled"
        );
    }

    check_ret(
        RK_MPI_VI_EnableDev(dev_id_),
        "RK_MPI_VI_EnableDev"
    );

    dev_enabled_ = true;

    // 绑定 Device 和 Pipe
    VI_DEV_BIND_PIPE_S bind_pipe{};

    bind_pipe.u32Num = 1;
    bind_pipe.PipeId[0] = pipe_id_;

    check_ret(
        RK_MPI_VI_SetDevBindPipe(
            dev_id_,
            &bind_pipe
        ),
        "RK_MPI_VI_SetDevBindPipe"
    );
}

// 初始化 VI Channel
void VICapture::init_vi_chn()
{
    VI_CHN_ATTR_S attr{};

    // 使用 DMA-BUF 缓冲区
    attr.stIspOpt.u32BufCount = buf_count_;

    attr.stIspOpt.enMemoryType =
        VI_V4L2_MEMORY_TYPE_DMABUF;

    // 视频分辨率
    attr.stSize.u32Width = width_;
    attr.stSize.u32Height = height_;

    // NV12 格式，不使用压缩
    attr.enPixelFormat = RK_FMT_YUV420SP;
    attr.enCompressMode = COMPRESS_MODE_NONE;

    // 用户获取视频帧的队列深度
    attr.u32Depth = depth_;

    // 不主动限制帧率
    attr.stFrameRate.s32SrcFrameRate = -1;
    attr.stFrameRate.s32DstFrameRate = -1;

    check_ret(
        RK_MPI_VI_SetChnAttr(
            pipe_id_,
            chn_id_,
            &attr
        ),
        "RK_MPI_VI_SetChnAttr"
    );

    check_ret(
        RK_MPI_VI_EnableChn(
            pipe_id_,
            chn_id_
        ),
        "RK_MPI_VI_EnableChn"
    );

    chn_enabled_ = true;
}

// 获取视频帧
VIDEO_FRAME_INFO_S VICapture::get_frame(
    int timeout_ms)
{
    VIDEO_FRAME_INFO_S frame{};

    check_ret(
        RK_MPI_VI_GetChnFrame(
            pipe_id_,
            chn_id_,
            &frame,
            timeout_ms
        ),
        "RK_MPI_VI_GetChnFrame"
    );

    return frame;
}

// 归还视频帧
void VICapture::release_frame(
    VIDEO_FRAME_INFO_S &frame)
{
    check_ret(
        RK_MPI_VI_ReleaseChnFrame(
            pipe_id_,
            chn_id_,
            &frame
        ),
        "RK_MPI_VI_ReleaseChnFrame"
    );

    frame = VIDEO_FRAME_INFO_S{};
}

// 获取 VI 通道状态
VI_CHN_STATUS_S VICapture::get_status() const
{
    VI_CHN_STATUS_S status{};

    check_ret(
        RK_MPI_VI_QueryChnStatus(
            pipe_id_,
            chn_id_,
            &status
        ),
        "RK_MPI_VI_QueryChnStatus"
    );

    return status;
}

// 获取配置的视频宽度
int VICapture::get_width() const
{
    return width_;
}

// 获取配置的视频高度
int VICapture::get_height() const
{
    return height_;
}

// 释放硬件资源
void VICapture::release() noexcept
{
    if (chn_enabled_)
    {
        int ret = RK_MPI_VI_DisableChn(
            pipe_id_,
            chn_id_
        );

        if (ret != RK_SUCCESS)
        {
            std::cerr << "Disable VI channel failed: "
                      << ret << std::endl;
        }

        chn_enabled_ = false;
    }

    if (dev_enabled_)
    {
        int ret = RK_MPI_VI_DisableDev(dev_id_);

        if (ret != RK_SUCCESS)
        {
            std::cerr << "Disable VI device failed: "
                      << ret << std::endl;
        }

        dev_enabled_ = false;
    }

    if (aiq_ctx_)
    {
        if (isp_started_)
        {
            rk_aiq_uapi2_sysctl_stop(
                aiq_ctx_,
                false
            );
        }

        rk_aiq_uapi2_sysctl_deinit(aiq_ctx_);

        aiq_ctx_ = nullptr;
        isp_started_ = false;
    }

    if (mpi_initialized_)
    {
        RK_MPI_SYS_Exit();
        mpi_initialized_ = false;
    }
}