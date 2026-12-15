#pragma once

#include <string>

#include "rk_mpi_sys.h"
#include "rk_mpi_vi.h"
#include "rk_mpi_mb.h"
#include "rk_aiq_user_api2_sysctl.h"

class VICapture
{
public:
    explicit VICapture(
        int width = 1280,
        int height = 720,
        const std::string &iq_dir = "/oem/usr/share/iqfiles",
        int buf_count = 2,
        int depth = 2
    );

    ~VICapture();

    // 禁止拷贝构造函数和赋值运算符，避免硬件资源重复释放
    VICapture(const VICapture &) = delete;
    VICapture &operator=(const VICapture &) = delete;




    // 获取视频帧
    VIDEO_FRAME_INFO_S get_frame(int timeout_ms = 1000);

    // 归还视频帧
    void release_frame(VIDEO_FRAME_INFO_S &frame);

    // 查询 VI 通道状态
    VI_CHN_STATUS_S get_status() const;

    int get_width() const;
    int get_height() const;

private:
    void init_isp();
    void init_mpi();
    void init_vi_dev();
    void init_vi_chn();

    void release() noexcept;

private:
    int width_;
    int height_;

    std::string iq_dir_;

    int dev_id_ = 0;
    int pipe_id_ = 0;
    int chn_id_ = 0;

    int buf_count_;
    int depth_;

    rk_aiq_sys_ctx_t *aiq_ctx_ = nullptr;

    bool isp_started_ = false;
    bool mpi_initialized_ = false;
    bool dev_enabled_ = false;
    bool chn_enabled_ = false;
};