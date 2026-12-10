#include <iostream>
#include <stdexcept>
#include <csignal>
#include <cstdint>
#include <chrono>

#include "video_capture.h"

#include "rk_mpi_sys.h"
#include "rk_mpi_venc.h"
#include "rk_mpi_mb.h"
#include "rtsp_demo.h"

using namespace std;

static volatile sig_atomic_t running = 1;

static constexpr int WIDTH = 1280;
static constexpr int HEIGHT = 720;
static constexpr int VENC_CHN_ID = 0;
static constexpr int RTSP_PORT = 554;

// 退出信号
static void signal_handler(int)
{
    running = 0;
}

// 检查 MPI 接口返回值
static void check_ret(RK_S32 ret, const char *name)
{
    if (ret != RK_SUCCESS)
    {
        cerr << name << " failed: 0x"
             << hex << static_cast<uint32_t>(ret)
             << dec << endl;

        throw runtime_error(name);
    }
}

int main()
{
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    try
    {
        // 1. 初始化 ISP、MPI 和 VI
        VICapture capture(WIDTH, HEIGHT);

        // 资源状态
        bool venc_created = false;
        bool venc_started = false;
        bool bound = false;

        rtsp_demo_handle rtsp = nullptr;
        rtsp_session_handle session = nullptr;

        // VI 通道
        MPP_CHN_S src_chn{};
        src_chn.enModId = RK_ID_VI;
        src_chn.s32DevId = 0;
        src_chn.s32ChnId = 0;

        // VENC 通道
        MPP_CHN_S dst_chn{};
        dst_chn.enModId = RK_ID_VENC;
        dst_chn.s32DevId = 0;
        dst_chn.s32ChnId = VENC_CHN_ID;

        // 资源释放
        auto cleanup = [&]()
        {
            if (bound)
            {
                RK_MPI_SYS_UnBind(&src_chn, &dst_chn);
                bound = false;
            }

            if (venc_started)
            {
                RK_MPI_VENC_StopRecvFrame(VENC_CHN_ID);
                venc_started = false;
            }

            if (venc_created)
            {
                RK_MPI_VENC_DestroyChn(VENC_CHN_ID);
                venc_created = false;
            }

            if (rtsp)
            {
                rtsp_del_demo(rtsp);
                rtsp = nullptr;
                session = nullptr;
            }
        };

        try
        {
            // 2. 初始化 VENC
            VENC_CHN_ATTR_S attr{};

            // H.264 编码
            attr.stVencAttr.enType = RK_VIDEO_ID_AVC;

            // NV12 输入格式
            attr.stVencAttr.enPixelFormat = RK_FMT_YUV420SP;

            attr.stVencAttr.u32Profile = H264E_PROFILE_HIGH;

            // 实际分辨率
            attr.stVencAttr.u32PicWidth = WIDTH;
            attr.stVencAttr.u32PicHeight = HEIGHT;

            // 虚拟分辨率
            attr.stVencAttr.u32VirWidth = WIDTH;
            attr.stVencAttr.u32VirHeight = HEIGHT;

            // 编码码流缓冲区
            attr.stVencAttr.u32StreamBufCnt = 2;
            attr.stVencAttr.u32BufSize =
                WIDTH * HEIGHT * 3 / 2;

            attr.stVencAttr.enMirror = MIRROR_NONE;

            // CBR 恒定码率
            attr.stRcAttr.enRcMode = VENC_RC_MODE_H264CBR;

            // 2048 Kbps
            attr.stRcAttr.stH264Cbr.u32BitRate = 2048;

            // GOP
            attr.stRcAttr.stH264Cbr.u32Gop = 30;

            check_ret(
                RK_MPI_VENC_CreateChn(VENC_CHN_ID, &attr),
                "RK_MPI_VENC_CreateChn"
            );

            venc_created = true;

            cout << "VENC created successfully" << endl;

            // 3. 启动编码
            VENC_RECV_PIC_PARAM_S recv_param{};

            // 持续接收视频帧
            recv_param.s32RecvPicNum = -1;

            check_ret(
                RK_MPI_VENC_StartRecvFrame(
                    VENC_CHN_ID,
                    &recv_param
                ),
                "RK_MPI_VENC_StartRecvFrame"
            );

            venc_started = true;

            // 4. 初始化 RTSP Server
            rtsp = create_rtsp_demo(RTSP_PORT);

            if (!rtsp)
            {
                throw runtime_error(
                    "Failed to create RTSP server"
                );
            }

            session = rtsp_new_session(rtsp, "/live/0");

            if (!session)
            {
                throw runtime_error(
                    "Failed to create RTSP session"
                );
            }

            if (rtsp_set_video(
                    session,
                    RTSP_CODEC_ID_VIDEO_H264,
                    nullptr,
                    0) != 0)
            {
                throw runtime_error(
                    "rtsp_set_video failed"
                );
            }

            if (rtsp_sync_video_ts(
                    session,
                    rtsp_get_reltime(),
                    rtsp_get_ntptime()) != 0)
            {
                throw runtime_error(
                    "rtsp_sync_video_ts failed"
                );
            }

            // 5. VI 自动绑定 VENC
            check_ret(
                RK_MPI_SYS_Bind(&src_chn, &dst_chn),
                "RK_MPI_SYS_Bind"
            );

            bound = true;

            cout << "VI -> VENC bind successfully" << endl;

            cout << "RTSP server started" << endl;
            cout << "rtsp://172.32.0.93:554/live/0"
                 << endl;

            // 6. 准备编码码流结构
            VENC_PACK_S pack{};
            VENC_STREAM_S stream{};

            stream.pstPack = &pack;

            using Clock = chrono::steady_clock;

            auto stat_start = Clock::now();

            int frame_count = 0;
            uint64_t total_frames = 0;
            uint64_t total_bytes = 0;

            // 7. 获取编码码流并推流
            while (running)
            {
                rtsp_do_event(rtsp);

                RK_S32 ret = RK_MPI_VENC_GetStream(
					VENC_CHN_ID,
					&stream,
					200
				);

				if (ret != RK_SUCCESS)
				{
					cerr << "GetStream failed: 0x"
						<< hex << static_cast<uint32_t>(ret)
						<< dec << endl;

					continue;
				}

				cout << "GetStream success"
					<< " | Length: " << stream.pstPack->u32Len
					<< " | PTS: " << stream.pstPack->u64PTS
					<< endl;

                // 获取编码后的 H.264 数据
                auto *data = static_cast<uint8_t *>(
                    RK_MPI_MB_Handle2VirAddr(
                        stream.pstPack->pMbBlk
                    )
                );

                uint32_t length =
                    stream.pstPack->u32Len;

                uint64_t pts =
                    stream.pstPack->u64PTS;

                int tx_ret = 0;

                if (data && length > 0)
                {
                    // 发送 H.264 码流
                    tx_ret = rtsp_tx_video(
                        session,
                        data,
                        length,
                        pts
                    );
                }

                // 释放编码码流缓冲区
                check_ret(
                    RK_MPI_VENC_ReleaseStream(
                        VENC_CHN_ID,
                        &stream
                    ),
                    "RK_MPI_VENC_ReleaseStream"
                );

                if (tx_ret < 0)
                {
                    cerr << "RTSP send failed" << endl;
                }

                rtsp_do_event(rtsp);

                frame_count++;
                total_frames++;
                total_bytes += length;

                // 每秒统计一次编码性能
                auto now = Clock::now();

                double elapsed =
                    chrono::duration<double>(
                        now - stat_start
                    ).count();

                if (elapsed >= 1.0)
                {
                    double fps = frame_count / elapsed;

                    double bitrate =
                        total_bytes * 8.0 /
                        elapsed / 1000.0;

                    cout << "FPS: " << fps
                         << " | Bitrate: "
                         << bitrate << " Kbps"
                         << " | Total frames: "
                         << total_frames
                         << endl;

                    frame_count = 0;
                    total_bytes = 0;
                    stat_start = now;
                }
            }

            cout << "Stopping RTSP server..." << endl;

            cleanup();

            cout << "Total encoded frames: "
                 << total_frames << endl;

            cout << "RTSP test finished" << endl;
        }
        catch (...)
        {
            cleanup();
            throw;
        }
    }
    catch (const exception &e)
    {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }

    return 0;
}