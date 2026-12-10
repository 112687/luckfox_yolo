#include "rtsp_server.h"

#include <iostream>
#include <stdexcept>

using namespace std;

// 构造函数
RTSPServer::RTSPServer(
    int port,
    const string &path)
    : port_(port),
      path_(path)
{
    if (port_ <= 0 || port_ > 65535 ||
        path_.empty() || path_.front() != '/')
    {
        throw invalid_argument(
            "Invalid RTSP parameters"
        );
    }

    try
    {
        init();

        cout << "RTSP server initialized"
             << " | Port: " << port_
             << " | Path: " << path_
             << endl;
    }
    catch (...)
    {
        release();
        throw;
    }
}

// 析构函数
RTSPServer::~RTSPServer()
{
    release();
}

// 初始化 RTSP 服务
void RTSPServer::init()
{
    // 创建 RTSP 服务
    rtsp_ = create_rtsp_demo(port_);

    if (!rtsp_)
    {
        throw runtime_error(
            "Create RTSP server failed"
        );
    }

    // 创建视频会话
    session_ = rtsp_new_session(
        rtsp_,
        path_.c_str()
    );

    if (!session_)
    {
        throw runtime_error(
            "Create RTSP session failed"
        );
    }

    // 设置 H.264 编码格式
    int ret = rtsp_set_video(
        session_,
        RTSP_CODEC_ID_VIDEO_H264,
        nullptr,
        0
    );

    if (ret != 0)
    {
        throw runtime_error(
            "Set RTSP video codec failed"
        );
    }

    // 同步视频时间戳
    ret = rtsp_sync_video_ts(
        session_,
        rtsp_get_reltime(),
        rtsp_get_ntptime()
    );

    if (ret != 0)
    {
        throw runtime_error(
            "Sync RTSP timestamp failed"
        );
    }
}

// 发送视频码流
void RTSPServer::send_video(
    const uint8_t *data,
    int length,
    uint64_t pts)
{
    if (!data || length <= 0)
    {
        throw invalid_argument(
            "Invalid video stream"
        );
    }

    int ret = rtsp_tx_video(
        session_,
        data,
        length,
        pts
    );

    if (ret < 0)
    {
        cerr << "RTSP send video failed: "
             << ret << endl;
    }
}

// 处理客户端事件
void RTSPServer::process_event()
{
    rtsp_do_event(rtsp_);
}

// 释放资源
void RTSPServer::release() noexcept
{
    if (rtsp_)
    {
        rtsp_del_demo(rtsp_);

        rtsp_ = nullptr;
        session_ = nullptr;
    }
}