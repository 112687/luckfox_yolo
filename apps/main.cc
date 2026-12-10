#include <iostream>
#include <iomanip>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <exception>
#include <thread>
#include <mutex>
#include <atomic>
#include <string>
#include <vector>

#include "video_capture.h"
#include "video_encoder.h"
#include "rtsp_server.h"
#include "face_detector.h"

using namespace std;
using Clock = chrono::steady_clock;

// 信号退出标志
static volatile sig_atomic_t signal_stop = 0;

// 线程运行标志
static atomic<bool> running{true};

// 保护终端输出
static mutex print_mutex;

void signal_handler(int)
{
    signal_stop = 1;
}

// AI 检测线程
void detection_loop(
    VICapture &capture,
    FaceDetector &detector)
{
    try
    {
        uint64_t total_frames = 0;
        uint64_t frame_count = 0;

        double capture_sum = 0;
        double preprocess_sum = 0;
        double copy_sum = 0;
        double inference_sum = 0;
        double dequantize_sum = 0;
        double postprocess_sum = 0;
        double detect_sum = 0;

        auto stat_start = Clock::now();

        while (running.load())
        {
            auto t0 = Clock::now();

            // 获取 VI 视频帧
            auto frame = capture.get_frame(1000);

            auto t1 = Clock::now();

            vector<Detection> detections;

            // 执行人脸检测
            try
            {
                detections = detector.detect(frame);
            }
            catch (...)
            {
                capture.release_frame(frame);
                throw;
            }

            // 归还 VI 视频帧
            capture.release_frame(frame);

            const auto &time = detector.get_time();

            capture_sum +=
                chrono::duration<double, milli>(
                    t1 - t0
                ).count();

            preprocess_sum += time.preprocess_ms;
            copy_sum += time.copy_ms;
            inference_sum += time.inference_ms;
            dequantize_sum += time.dequantize_ms;
            postprocess_sum += time.postprocess_ms;
            detect_sum += time.total_ms;

            frame_count++;
            total_frames++;

            auto now = Clock::now();

            double elapsed =
                chrono::duration<double>(
                    now - stat_start
                ).count();

            // 每秒输出一次 AI 性能
            if (elapsed >= 1.0)
            {
                lock_guard<mutex> lock(print_mutex);

                cout << fixed << setprecision(3);

                cout << "\n========== AI Detection =========="
                     << endl;

                cout << "AI FPS:      "
                     << frame_count / elapsed << endl;

                cout << "Faces:       "
                     << detections.size() << endl;

                cout << "Capture:     "
                     << capture_sum / frame_count
                     << " ms" << endl;

                cout << "Preprocess:  "
                     << preprocess_sum / frame_count
                     << " ms" << endl;

                cout << "Copy:        "
                     << copy_sum / frame_count
                     << " ms" << endl;

                cout << "Inference:   "
                     << inference_sum / frame_count
                     << " ms" << endl;

                cout << "Dequantize:  "
                     << dequantize_sum / frame_count
                     << " ms" << endl;

                cout << "Postprocess: "
                     << postprocess_sum / frame_count
                     << " ms" << endl;

                cout << "Detect:      "
                     << detect_sum / frame_count
                     << " ms" << endl;

                cout << "Total frames: "
                     << total_frames << endl;

                cout << "=================================="
                     << endl;

                frame_count = 0;

                capture_sum = 0;
                preprocess_sum = 0;
                copy_sum = 0;
                inference_sum = 0;
                dequantize_sum = 0;
                postprocess_sum = 0;
                detect_sum = 0;

                stat_start = now;
            }
        }
    }
    catch (const exception &e)
    {
        running.store(false);

        lock_guard<mutex> lock(print_mutex);

        cerr << "Detection thread error: "
             << e.what() << endl;
    }
    catch (...)
    {
        running.store(false);

        lock_guard<mutex> lock(print_mutex);

        cerr << "Unknown detection thread error"
             << endl;
    }
}

// 视频推流循环
void streaming_loop(
    VideoEncoder &encoder,
    RTSPServer &server)
{
    VENC_PACK_S pack{};
    VENC_STREAM_S stream{};

    stream.pstPack = &pack;

    uint64_t frame_count = 0;
    uint64_t total_frames = 0;
    uint64_t total_bytes = 0;
    uint64_t failed_count = 0;

    auto stat_start = Clock::now();

    while (running.load() && !signal_stop)
    {
        server.process_event();

        // 获取 H.264 编码码流
        if (!encoder.get_stream(stream, 200))
        {
            failed_count++;

            if (failed_count % 10 == 0)
            {
                lock_guard<mutex> lock(print_mutex);

                cerr << "GetStream failures: "
                     << failed_count << endl;
            }

            continue;
        }

        auto *data = static_cast<uint8_t *>(
            RK_MPI_MB_Handle2VirAddr(
                stream.pstPack->pMbBlk
            )
        );

        uint32_t length =
            stream.pstPack->u32Len;

        uint64_t pts =
            stream.pstPack->u64PTS;

        // 发送 RTSP 视频
        try
        {
            server.send_video(data, length, pts);
        }
        catch (...)
        {
            encoder.release_stream(stream);
            throw;
        }

        encoder.release_stream(stream);

        server.process_event();

        frame_count++;
        total_frames++;
        total_bytes += length;

        auto now = Clock::now();

        double elapsed =
            chrono::duration<double>(
                now - stat_start
            ).count();

        // 每秒输出一次推流性能
        if (elapsed >= 1.0)
        {
            double fps = frame_count / elapsed;

            double bitrate =
                total_bytes * 8.0 /
                elapsed / 1000.0;

            lock_guard<mutex> lock(print_mutex);

            cout << fixed << setprecision(3);

            cout << "\n========== Streaming =========="
                 << endl;

            cout << "Video FPS:   "
                 << fps << endl;

            cout << "Bitrate:     "
                 << bitrate << " Kbps" << endl;

            cout << "Total frames: "
                 << total_frames << endl;

            cout << "GetStream failures: "
                 << failed_count << endl;

            cout << "==============================="
                 << endl;

            frame_count = 0;
            total_bytes = 0;

            stat_start = now;
        }
    }
}

int main(int argc, char **argv)
{
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    string model_path =
        "models/yolov5_face_split.rknn";

    if (argc > 1)
    {
        model_path = argv[1];
    }

    try
    {
        // 1. 初始化 AI 检测器
        FaceDetector detector(model_path);

        // 2. 初始化 VI
        VICapture capture(
            1280,
            720,
            "/oem/usr/share/iqfiles",
            3,
            1
        );

        // 3. 初始化 VENC
        VideoEncoder encoder(
            1280,
            720,
            2048,
            30
        );

        // 4. 初始化 RTSP
        RTSPServer server(554, "/live/0");

        // 5. 自动绑定 VI 与 VENC
        encoder.bind_vi(0, 0);

        cout << "================================="
             << endl;

        cout << "AI detection and streaming started"
             << endl;

        cout << "RTSP: rtsp://172.32.0.93:554/live/0"
             << endl;

        cout << "Press Ctrl+C to exit"
             << endl;

        cout << "================================="
             << endl;

        // 6. 创建 AI 检测子线程
        thread detection_thread(
            detection_loop,
            ref(capture),
            ref(detector)
        );

        // 7. 主线程负责视频推流
        try
        {
            streaming_loop(encoder, server);
        }
        catch (...)
        {
            running.store(false);

            if (detection_thread.joinable())
            {
                detection_thread.join();
            }

            throw;
        }

        // 区分主动退出与检测线程异常
        bool detection_failed = !running.load();

        // 8. 通知检测线程退出
        running.store(false);

        // 9. 等待检测线程结束
        if (detection_thread.joinable())
        {
            detection_thread.join();
        }

        // 10. 获取 VI 状态
        auto status = capture.get_status();

        cout << "\n========== VI Status =========="
             << endl;

        cout << "Input lost:  "
             << status.u32InputLostFrame << endl;

        cout << "Output lost: "
             << status.u32OutputLostFrame << endl;

        cout << "VB failures: "
             << status.u32VbFail << endl;

        cout << "==============================="
             << endl;

        cout << "Application stopped" << endl;

        return detection_failed ? 1 : 0;
    }
    catch (const exception &e)
    {
        running.store(false);

        cerr << "Error: " << e.what() << endl;

        return 1;
    }
}