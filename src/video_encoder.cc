#include "video_encoder.h"

#include <iostream>
#include <stdexcept>
#include <cstdint>

using namespace std;

#include "video_encoder.h"

#include <iostream>
#include <stdexcept>
#include <cstdint>

using namespace std;

namespace mpi_utils
{
    void check_ret(int ret, const char *name)
    {
        if (ret != RK_SUCCESS)
        {
            cerr << name << " failed: 0x"
                 << hex
                 << static_cast<uint32_t>(ret)
                 << dec << endl;

            throw runtime_error(name);
        }
    }
}

// 构造函数
VideoEncoder::VideoEncoder(
    int width,
    int height,
    int bitrate,
    int gop,
    int chn_id)
    : width_(width),
      height_(height),
      bitrate_(bitrate), // 比特率，单位 Kbps
      gop_(gop), // GOP 长度
      chn_id_(chn_id) // VENC 通道编号
{
    if (width_ <= 0 || height_ <= 0 ||
        width_ % 2 != 0 || height_ % 2 != 0 ||
        bitrate_ <= 0 || gop_ <= 0 ||
        chn_id_ < 0)
    {
        throw invalid_argument(
            "Invalid VENC parameters"
        );
    }

    try
    {
        init();

        cout << "VideoEncoder initialized: "
             << width_ << "x" << height_
             << " | H264"
             << " | Bitrate: " << bitrate_ << " Kbps"
             << " | GOP: " << gop_
             << endl;
    }
    catch (...)
    {
        release();
        throw;
    }
}

// 析构函数
VideoEncoder::~VideoEncoder()
{
    release();
}

// 初始化 VENC
void VideoEncoder::init()
{
    VENC_CHN_ATTR_S attr{};
    // 编码基础属性
    // H.264 编码
    attr.stVencAttr.enType = RK_VIDEO_ID_AVC;

    // NV12 输入格式
    attr.stVencAttr.enPixelFormat = RK_FMT_YUV420SP;

    // H.264 High Profile
    attr.stVencAttr.u32Profile = H264E_PROFILE_HIGH;

    // 实际分辨率
    attr.stVencAttr.u32PicWidth = width_;
    attr.stVencAttr.u32PicHeight = height_;

    // 虚拟分辨率
    attr.stVencAttr.u32VirWidth = width_;
    attr.stVencAttr.u32VirHeight = height_;

    // 编码缓冲区
    attr.stVencAttr.u32StreamBufCnt = 2;

    // 编码缓冲区大小
    attr.stVencAttr.u32BufSize =
        width_ * height_ * 3 / 2;
    //镜像不翻转
    attr.stVencAttr.enMirror = MIRROR_NONE;

    // CBR 恒定码率
    attr.stRcAttr.enRcMode = VENC_RC_MODE_H264CBR;

    //比特率
    attr.stRcAttr.stH264Cbr.u32BitRate = bitrate_;

    // GOP 长度
       attr.stRcAttr.stH264Cbr.u32Gop = gop_;

    // 创建编码通道 创建 VENC 通道，分配编码器硬件资源、缓冲区等。chn_id_ 是通道编号，通常从 0 开始。
    mpi_utils::check_ret(
        RK_MPI_VENC_CreateChn(
            chn_id_,
            &attr
        ),
        "RK_MPI_VENC_CreateChn"
    );

    created_ = true;

    // 持续接收视频帧
    VENC_RECV_PIC_PARAM_S recv_param{};

    recv_param.s32RecvPicNum = -1; // 接收帧的数量，-1 表示接收所有视频帧

    mpi_utils::check_ret(
        // 启动接收视频帧
        RK_MPI_VENC_StartRecvFrame(
            chn_id_,
            &recv_param
        ),
        "RK_MPI_VENC_StartRecvFrame"
    );

    started_ = true;
}

// VI 与 VENC 自动绑定
void VideoEncoder::bind_vi(
    int dev_id,
    int chn_id)
{
    if (bound_)
    {
        throw runtime_error(
            "VENC already bound"
        );
    }

    src_chn_.enModId = RK_ID_VI;
    src_chn_.s32DevId = dev_id;
    src_chn_.s32ChnId = chn_id;

    dst_chn_.enModId = RK_ID_VENC;
    dst_chn_.s32DevId = 0;
    dst_chn_.s32ChnId = chn_id_;

    mpi_utils::check_ret(
        RK_MPI_SYS_Bind(
            &src_chn_,
            &dst_chn_
        ),
        "RK_MPI_SYS_Bind"
    );

    bound_ = true;

    cout << "VI -> VENC bind successfully"
         << endl;
}

// 解除绑定
void VideoEncoder::unbind_vi()
{
    if (!bound_)
    {
        return;
    }

    mpi_utils::check_ret(
        RK_MPI_SYS_UnBind(
            &src_chn_,
            &dst_chn_
        ),
        "RK_MPI_SYS_UnBind"
    );

    bound_ = false;
}

// 获取编码码流
bool VideoEncoder::get_stream(
    VENC_STREAM_S &stream,
    int timeout_ms)
{
    if (!stream.pstPack)
    {
        throw invalid_argument(
            "VENC stream pack is null"
        );
    }

    int ret = RK_MPI_VENC_GetStream(
        chn_id_,
        &stream,
        timeout_ms
    );

    return ret == RK_SUCCESS;
}

// 释放编码码流
void VideoEncoder::release_stream(
    VENC_STREAM_S &stream)
{
    mpi_utils::check_ret(
        RK_MPI_VENC_ReleaseStream(
            chn_id_,
            &stream
        ),
        "RK_MPI_VENC_ReleaseStream"
    );
}

// 获取编码通道 ID
int VideoEncoder::get_chn_id() const
{
    return chn_id_;
}

// 释放硬件资源
void VideoEncoder::release() noexcept
{
    // 解除 VI 与 VENC 的绑定
    if (bound_)
    {
        int ret = RK_MPI_SYS_UnBind(
            &src_chn_,
            &dst_chn_
        );

        if (ret != RK_SUCCESS)
        {
            cerr << "Unbind VI failed: "
                 << ret << endl;
        }

        bound_ = false;
    }

    // 停止接收视频帧
    if (started_)
    {
        int ret = RK_MPI_VENC_StopRecvFrame(
            chn_id_
        );

        if (ret != RK_SUCCESS)
        {
            cerr << "Stop VENC failed: "
                 << ret << endl;
        }

        started_ = false;
    }

    // 销毁编码通道
    if (created_)
    {
        int ret = RK_MPI_VENC_DestroyChn(
            chn_id_
        );

        if (ret != RK_SUCCESS)
        {
            cerr << "Destroy VENC failed: "
                 << ret << endl;
        }

        created_ = false;
    }
}