#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "video_capture.h"
#include "video_encoder.h"
#include "rtsp_server.h"
#include "rk_mpi_rgn.h"
#include "rk_mpi_mb.h"

using namespace std;
using Clock = chrono::steady_clock;

static volatile sig_atomic_t running = 1;

constexpr RGN_HANDLE REGION_HANDLE = 0;

constexpr int REGION_WIDTH = 128;
constexpr int REGION_HEIGHT = 128;

constexpr int REGION_X = 64;
constexpr int REGION_Y = 64;

void signal_handler(int)
{
    running = 0;
}

void check_ret(int ret, const char *name)
{
    if (ret != RK_SUCCESS)
    {
        cerr << name << " failed: 0x"
             << hex << static_cast<uint32_t>(ret)
             << dec << endl;

        throw runtime_error(name);
    }
}

int main(int argc, char *argv[])
{
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    try
    {
        int mode = 0;

        if (argc > 1)
        {
            mode = stoi(argv[1]);
        }

        if (mode < 0 || mode > 2)
        {
            cerr << "Usage: " << argv[0]
                 << " [0|1|2]" << endl;

            return 1;
        }

        // 1. 初始化视频采集及 ISP
        VICapture capture(
            1280,
            720,
            "/oem/usr/share/iqfiles",
            2,
            0);

        // 2. 初始化 VENC
        VideoEncoder encoder(
            1280,
            720,
            2048,
            30);

        // 3. 初始化 RTSP
        RTSPServer server(554, "/live/0");

        // 4. 按照官方顺序绑定 VI 与 VENC
        encoder.bind_vi(0, 0);

        cout << "VI bound to VENC successfully"
             << endl;

        MPP_CHN_S venc_chn{};

        venc_chn.enModId = RK_ID_VENC;
        venc_chn.s32DevId = 0;
        venc_chn.s32ChnId = 0;

        bool region_created = false;
        bool region_attached = false;

        // 位图内存保持到 RGN 销毁
        vector<uint32_t> pixels(
            REGION_WIDTH * REGION_HEIGHT,
            0);

        // RGN 资源释放
        auto release_region = [&]()
        {
            if (region_attached)
            {
                int ret = RK_MPI_RGN_DetachFromChn(
                    REGION_HANDLE,
                    &venc_chn);

                if (ret != RK_SUCCESS)
                {
                    cerr << "RGN detach failed: 0x"
                         << hex
                         << static_cast<uint32_t>(ret)
                         << dec << endl;
                }

                region_attached = false;
            }

            if (region_created)
            {
                int ret = RK_MPI_RGN_Destroy(
                    REGION_HANDLE);

                if (ret != RK_SUCCESS)
                {
                    cerr << "RGN destroy failed: 0x"
                         << hex
                         << static_cast<uint32_t>(ret)
                         << dec << endl;
                }

                region_created = false;
            }
        };

        try
        {
            // 5. 创建 RGN
            RGN_ATTR_S attr{};

            attr.enType = OVERLAY_RGN;

            auto &overlay = attr.unAttr.stOverlay;

            overlay.enPixelFmt = RK_FMT_ARGB8888;

            overlay.stSize.u32Width =
                REGION_WIDTH;

            overlay.stSize.u32Height =
                REGION_HEIGHT;

            overlay.u32ClutNum = 0;

            // 不显式设置 CanvasNum，使用默认配置

            check_ret(
                RK_MPI_RGN_Create(
                    REGION_HANDLE,
                    &attr),
                "RK_MPI_RGN_Create");

            region_created = true;

            cout << "RGN created successfully"
                 << endl;

            // 6. 完整复现官方显示参数
            RGN_CHN_ATTR_S chn_attr{};

            chn_attr.bShow = RK_TRUE;
            chn_attr.enType = OVERLAY_RGN;

            auto &display =
                chn_attr.unChnAttr.stOverlayChn;

            display.stPoint.s32X = REGION_X;
            display.stPoint.s32Y = REGION_Y;

            display.u32BgAlpha = 0;
            display.u32FgAlpha = 0;
            display.u32Layer = 0;

            display.stQpInfo.bEnable = RK_FALSE;
            display.stQpInfo.bForceIntra = RK_TRUE;
            display.stQpInfo.bAbsQp = RK_FALSE;
            display.stQpInfo.s32Qp = 0;

            display.u32ColorLUT[0] = 0x00;
            display.u32ColorLUT[1] = 0xFFFFFF;

            display.stInvertColor.bInvColEn =
                RK_FALSE;

            display.stInvertColor
                .stInvColArea.u32Width = 16;

            display.stInvertColor
                .stInvColArea.u32Height = 16;

            display.stInvertColor.enChgMod =
                LESSTHAN_LUM_THRESH;

            display.stInvertColor.u32LumThresh =
                100;

            // 7. 将 RGN 绑定到 VENC
            check_ret(
                RK_MPI_RGN_AttachToChn(
                    REGION_HANDLE,
                    &venc_chn,
                    &chn_attr),
                "RK_MPI_RGN_AttachToChn");

            region_attached = true;

            cout << "RGN attached successfully"
                 << endl;

            // 8. 填充测试位图
            if (mode == 0 || mode == 1)
            {
                uint32_t colors[4];

                if (mode == 0)
                {
                    // 官方颜色宏的原始数值
                    colors[0] = 0xFF0000FF;
                    colors[1] = 0x00FF00FF;
                    colors[2] = 0x0000FFFF;
                    colors[3] = 0x000000FF;

                    cout << "Mode 0: SDK color values"
                         << endl;
                }
                else
                {
                    // 常规 ARGB8888 整数编码
                    colors[0] = 0xFFFF0000;
                    colors[1] = 0xFF00FF00;
                    colors[2] = 0xFF0000FF;
                    colors[3] = 0xFF000000;

                    cout << "Mode 1: ARGB color values"
                         << endl;
                }

                // 四个水平色块
                for (int y = 0;
                     y < REGION_HEIGHT;
                     ++y)
                {
                    int index =
                        y * 4 / REGION_HEIGHT;

                    for (int x = 0;
                         x < REGION_WIDTH;
                         ++x)
                    {
                        pixels[y * REGION_WIDTH + x] =
                            colors[index];
                    }
                }
            }
            else
            {
                // 空心绿色矩形
                constexpr uint32_t GREEN = 0x00FF00FF;

                constexpr int BORDER_WIDTH = 4;

                cout << "Mode 2: Green rectangle"
                     << endl;

                for (int y = 0;
                     y < REGION_HEIGHT;
                     ++y)
                {
                    for (int x = 0;
                         x < REGION_WIDTH;
                         ++x)
                    {
                        bool border =
                            x < BORDER_WIDTH ||
                            y < BORDER_WIDTH ||
                            x >= REGION_WIDTH -
                                     BORDER_WIDTH ||
                            y >= REGION_HEIGHT -
                                     BORDER_WIDTH;

                        pixels[y * REGION_WIDTH + x] =
                            border ? GREEN : 0;
                    }
                }
            }

            // 9. 使用官方 SetBitMap 更新方式
            BITMAP_S bitmap{};

            bitmap.enPixelFormat =
                RK_FMT_ARGB8888;

            bitmap.u32Width = REGION_WIDTH;
            bitmap.u32Height = REGION_HEIGHT;
            bitmap.pData = pixels.data();

            check_ret(
                RK_MPI_RGN_SetBitMap(
                    REGION_HANDLE,
                    &bitmap),
                "RK_MPI_RGN_SetBitMap");

            cout << "RGN bitmap updated successfully"
                 << endl;

            // 10. 读取实际显示属性
            RGN_CHN_ATTR_S actual{};

            check_ret(
                RK_MPI_RGN_GetDisplayAttr(
                    REGION_HANDLE,
                    &venc_chn,
                    &actual),
                "RK_MPI_RGN_GetDisplayAttr");

            const auto &actual_overlay =
                actual.unChnAttr.stOverlayChn;

            cout << "\n========== RGN Display ==========\n"
                 << "Show: " << actual.bShow << "\n"
                 << "X: "
                 << actual_overlay.stPoint.s32X << "\n"
                 << "Y: "
                 << actual_overlay.stPoint.s32Y << "\n"
                 << "FgAlpha: "
                 << actual_overlay.u32FgAlpha << "\n"
                 << "BgAlpha: "
                 << actual_overlay.u32BgAlpha << "\n"
                 << "Layer: "
                 << actual_overlay.u32Layer << "\n"
                 << "================================="
                 << endl;

            cout << "RTSP URL: "
                 << "rtsp://172.32.0.93:554/live/0"
                 << endl;

            // 11. RTSP 视频推流
            VENC_PACK_S pack{};
            VENC_STREAM_S stream{};

            stream.pstPack = &pack;

            uint64_t total_frames = 0;
            uint64_t total_failures = 0;

            int frames = 0;
            uint64_t bytes = 0;

            auto start = Clock::now();

            auto move_start = Clock::now();

            int region_x = REGION_X;
            int region_y = REGION_Y;

            int dx = 16;
            int dy = 16;

            while (running)
            {
                server.process_event();

                if (!encoder.get_stream(stream, 200))
                {
                    ++total_failures;
                    continue;
                }

                auto *data = static_cast<uint8_t *>(
                    RK_MPI_MB_Handle2VirAddr(
                        stream.pstPack->pMbBlk));

                uint32_t length =
                    stream.pstPack->u32Len;

                uint64_t pts =
                    stream.pstPack->u64PTS;

                try
                {
                    server.send_video(
                        data,
                        length,
                        pts);
                }
                catch (...)
                {
                    encoder.release_stream(stream);
                    throw;
                }

                encoder.release_stream(stream);

                server.process_event();

                auto move_now = Clock::now();

                double move_elapsed =
                    chrono::duration<double>(
                        move_now - move_start)
                        .count();

                if (move_elapsed >= 0.1)
                {
                    region_x += dx;
                    region_y += dy;

                    // 水平方向边界
                    if (region_x + REGION_WIDTH > 1280 ||
                        region_x < 0)
                    {
                        dx = -dx;
                        region_x += dx;
                    }

                    // 垂直方向边界
                    if (region_y + REGION_HEIGHT > 720 ||
                        region_y < 0)
                    {
                        dy = -dy;
                        region_y += dy;
                    }

                    RGN_CHN_ATTR_S dynamic_attr{};

                    check_ret(
                        RK_MPI_RGN_GetDisplayAttr(
                            REGION_HANDLE,
                            &venc_chn,
                            &dynamic_attr),
                        "RK_MPI_RGN_GetDisplayAttr");

                    auto &point =
                        dynamic_attr.unChnAttr
                            .stOverlayChn.stPoint;

                    point.s32X = region_x;
                    point.s32Y = region_y;

                    check_ret(
                        RK_MPI_RGN_SetDisplayAttr(
                            REGION_HANDLE,
                            &venc_chn,
                            &dynamic_attr),
                        "RK_MPI_RGN_SetDisplayAttr");

                    move_start = move_now;
                }

                ++frames;
                ++total_frames;
                bytes += length;

                auto now = Clock::now();

                double elapsed =
                    chrono::duration<double>(
                        now - start)
                        .count();

                if (elapsed >= 1.0)
                {
                    cout << fixed << setprecision(3);

                    cout << "\n========== RGN Test ==========\n"
                         << "Mode: " << mode << "\n"
                         << "Video FPS: "
                         << frames / elapsed << "\n"
                         << "Bitrate: "
                         << bytes * 8.0 / elapsed / 1000.0
                         << " Kbps\n"
                         << "Total frames: "
                         << total_frames << "\n"
                         << "GetStream failures: "
                         << total_failures << "\n"
                         << "=============================="
                         << endl;

                    frames = 0;
                    bytes = 0;
                    start = now;
                }
            }

            release_region();

            cout << "RGN test finished" << endl;
        }
        catch (...)
        {
            release_region();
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