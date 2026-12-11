#ifndef RESOURCE_MONITOR_H
#define RESOURCE_MONITOR_H

#include <cstdint>
#include <string>
#include <chrono>

// 资源监控数据
struct ResourceStats
{
    double cpu_usage = -1.0;
    double npu_usage = -1.0;
    double rss_mb = -1.0;
    double peak_rss_mb = -1.0;
};

class ResourceMonitor
{
public:
    explicit ResourceMonitor(
        const std::string &npu_path =
            "/proc/rknpu/load"
    );

    ResourceStats sample();

private:
    bool read_process_ticks(
        uint64_t &ticks
    ) const;

    double read_cpu_usage();

    double read_npu_usage() const;

    void read_memory(
        ResourceStats &stats
    ) const;

private:
    using Clock = std::chrono::steady_clock;

    std::string npu_path_;

    long clock_ticks_;

    uint64_t previous_ticks_ = 0;

    Clock::time_point previous_time_{};

    bool cpu_initialized_ = false;
};

#endif