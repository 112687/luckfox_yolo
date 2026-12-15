#pragma once

#include "rk_mpi_sys.h"
#include "rk_mpi_venc.h"
#include "rk_mpi_mb.h"

class VideoEncoder
{
public:
    explicit VideoEncoder(
        int width = 1280,
        int height = 720,
        int bitrate = 2048,
        int gop = 30,
        int chn_id = 0 // VENC 通道编号
    );

    ~VideoEncoder();

    // 禁止拷贝
    VideoEncoder(const VideoEncoder &) = delete;
    VideoEncoder &operator=(const VideoEncoder &) = delete;

    // VI 与 VENC 自动绑定
    void bind_vi(int dev_id = 0, int chn_id = 0);

    // 解除绑定
    void unbind_vi();

    // 获取编码码流
    bool get_stream(
        VENC_STREAM_S &stream,
        int timeout_ms = 200
    );

    // 释放编码码流
    void release_stream(VENC_STREAM_S &stream);

    // 获取编码通道 ID
    int get_chn_id() const;

private:
    // 初始化编码器
    void init();

    // 释放硬件资源
    void release() noexcept;

private:
    int width_;
    int height_;
    int bitrate_;
    int gop_;
    int chn_id_;

    bool created_ = false;
    bool started_ = false;
    bool bound_ = false;

    MPP_CHN_S src_chn_{};
    MPP_CHN_S dst_chn_{};
};