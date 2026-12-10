#pragma once

#include <string>
#include <cstdint>

#include "rtsp_demo.h"

class RTSPServer
{
public:
    explicit RTSPServer(
        int port = 554,
        const std::string &path = "/live/0"
    );

    ~RTSPServer();

    // 禁止拷贝
    RTSPServer(const RTSPServer &) = delete;
    RTSPServer &operator=(const RTSPServer &) = delete;

    // 发送 H.264 视频码流
    void send_video(
        const uint8_t *data,
        int length,
        uint64_t pts
    );

    // 处理 RTSP 客户端事件
    void process_event();

private:
    // 初始化 RTSP 服务
    void init();

    // 释放 RTSP 资源
    void release() noexcept;

private:
    int port_;
    std::string path_;

    rtsp_demo_handle rtsp_ = nullptr;
    rtsp_session_handle session_ = nullptr;
};