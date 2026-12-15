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
        // 初始化 ISP、MPI、VI Device、VI Channel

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
    // 摄像头静态信息结构体，用于接收枚举结果
    rk_aiq_static_info_t info{};

    // 枚举系统中可用的摄像头并获取其静态元信息
    // 包括传感器名称、分辨率、曝光特性等硬件参数
    check_ret(
        rk_aiq_uapi2_sysctl_enumStaticMetas(
            0,      // index: 摄像头索引，0 表示第一个摄像头
            &info   // static_info: 输出参数，返回的摄像头静态信息
        ),
        "enumStaticMetas"
    );

    // 初始化 AIQ（Auto Image Quality）上下文
    // AIQ 上下文是后续所有 ISP 操作的句柄，必须在其他 API 之前调用
    aiq_ctx_ = rk_aiq_uapi2_sysctl_init(
        info.sensor_info.sensor_name,  // sns_ent_name: 活跃的传感器媒体实体名称，唯一标识摄像头模组
        iq_dir_.c_str(),               // iq_file_dir: IQ 文件搜索目录，包含 .xml 和 .json 格式的图像质量校准文件
        nullptr,                       // err_cb: 系统错误回调，可选；传 nullptr 表示不注册错误通知
        nullptr                        // metas_cb: 元数据回调，可选；传 nullptr 表示不获取每帧的传感器/ISP 设置元数据
    );

    if (!aiq_ctx_)
    {
        throw std::runtime_error(
            "ISP initialization failed"
        );
    }

    // 准备 AIQ 运行环境，设置 ISP 管线工作模式
    // 必须在 start 之前调用；若需重新 prepare，需先 stop
    check_ret(
        rk_aiq_uapi2_sysctl_prepare(
            aiq_ctx_,                 // ctx: rk_aiq_uapi2_sysctl_init 返回的 AIQ 上下文
            0,                        // width: 传感器有效输出宽度，仅用于内部校验；传 0 由系统自动获取
            0,                        // height: 传感器有效输出高度，仅用于内部校验；传 0 由系统自动获取
            RK_AIQ_WORKING_MODE_NORMAL  // mode: 管线工作模式，NORMAL 为普通实时预览模式（非 HDR/离线等特殊模式）
        ),
        "ISP prepare"
    );

    // 启动 AIQ 控制系统  	图像质量控制
    // 启动后 AIQ 会循环获取 ISP 驱动的 3A 统计信息，运行 AE/AWB/AF 等算法并下发新参数
    check_ret(
        rk_aiq_uapi2_sysctl_start(
            aiq_ctx_  // ctx: rk_aiq_uapi2_sysctl_init 返回的 AIQ 上下文
        ),
        "ISP start"
    );

    isp_started_ = true;
}

// 初始化 Rockchip MPP（Media Process Platform）系统
// MPI 是 Rockchip 多媒体子系统的整体入口，所有 VI/VENC/VDEC 等模块的 API
// 都依赖 MPI 系统先完成初始化
void VICapture::init_mpi()
{
    // 初始化 RK MPI 多媒体系统 多媒体系统管理
// 为 VI、VENC、VPSS、RGN 等多媒体模块提供基础运行环境
// 在使用各多媒体业务模块之前调用
// 无输入参数，成功返回 RK_SUCCESS（0），失败返回错误码
// 使用结束后调用 RK_MPI_SYS_Exit() 释放系统资源
    check_ret(
        RK_MPI_SYS_Init(),  // void 参数，返回值为 0 表示成功
        "RK_MPI_SYS_Init"
    );

    mpi_initialized_ = true;
}

// 初始化 VI Device
void VICapture::init_vi_dev()
{
    VI_DEV_ATTR_S attr{};
    // 获取 VI Device 属性 
    // dev_id_ 是设备 ID，用于指定要操作的 VI Device
    // attr 是输出参数，用于接收设备属性
    int ret = RK_MPI_VI_GetDevAttr(
        dev_id_,
        &attr
    );

    if (ret == RK_ERR_VI_NOT_CONFIG)
    {
        // 设备未配置，需要设置属性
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

    // 启用 VI Device
    check_ret(
        RK_MPI_VI_EnableDev(dev_id_),
        "RK_MPI_VI_EnableDev"
    );

    dev_enabled_ = true;

    VI_DEV_BIND_PIPE_S bind_pipe{};

    // 1表示只绑定一个 Pipe
    bind_pipe.u32Num = 1;

    // pipe_id_ 是要绑定的 Pipe ID
    bind_pipe.PipeId[0] = pipe_id_;

    // 绑定 Device 和 Pipe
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
    attr.stIspOpt.u32BufCount = buf_count_;  // 缓冲区数量

    attr.stIspOpt.enMemoryType =
        VI_V4L2_MEMORY_TYPE_DMABUF;  // 内存类型，使用 DMA-BUF 缓冲区

    // 视频分辨率
    attr.stSize.u32Width = width_;
    attr.stSize.u32Height = height_;

    // NV12 格式，不使用压缩
    attr.enPixelFormat = RK_FMT_YUV420SP;  // 视频像素格式，使用 NV12 格式
    attr.enCompressMode = COMPRESS_MODE_NONE;  // 压缩模式，不使用压缩

    // 用户获取视频帧的队列深度
    attr.u32Depth = depth_;

    // 不主动限制帧率
    attr.stFrameRate.s32SrcFrameRate = -1;
    attr.stFrameRate.s32DstFrameRate = -1;

    check_ret(
        // 设置 VI Channel 属性
        RK_MPI_VI_SetChnAttr(
            pipe_id_,
            chn_id_,
            &attr
        ),
        "RK_MPI_VI_SetChnAttr"
    );

    check_ret(
        // 启用 VI Channel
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
        // 获取视频帧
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