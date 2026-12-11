#include "resource_monitor.h"

#include <fstream>
#include <sstream>
#include <string>
#include <cstdlib>
#include <cmath>
#include <unistd.h>

using namespace std;

// 构造函数
ResourceMonitor::ResourceMonitor(
    const string &npu_path
)
    : npu_path_(npu_path),
      clock_ticks_(sysconf(_SC_CLK_TCK))
{
    // 初始化 CPU 采样基准
    read_cpu_usage();
}

// 读取进程 CPU 累计运行时间
bool ResourceMonitor::read_process_ticks(
    uint64_t &ticks
) const
{
    ifstream file("/proc/self/stat");

    if (!file.is_open())
    {
        return false;
    }

    string line;

    if (!getline(file, line))
    {
        return false;
    }

    // 进程名称可能包含空格
    // 从最后一个右括号之后开始解析
    size_t pos = line.rfind(')');

    if (pos == string::npos)
    {
        return false;
    }

    istringstream iss(
        line.substr(pos + 1)
    );

    string value;

    uint64_t utime = 0;
    uint64_t stime = 0;

    // 括号之后从第3个字段开始
    for (int field = 3; field <= 15; ++field)
    {
        if (!(iss >> value))
        {
            return false;
        }

        try
        {
            // 第14个字段：用户态 CPU 时间
            if (field == 14)
            {
                utime = stoull(value);
            }

            // 第15个字段：内核态 CPU 时间
            if (field == 15)
            {
                stime = stoull(value);
            }
        }
        catch (...)
        {
            return false;
        }
    }

    ticks = utime + stime;

    return true;
}

// 计算进程 CPU 占用率
double ResourceMonitor::read_cpu_usage()
{
    if (clock_ticks_ <= 0)
    {
        return -1.0;
    }

    uint64_t current_ticks = 0;

    if (!read_process_ticks(current_ticks))
    {
        return -1.0;
    }

    auto now = Clock::now();

    // 第一次采样仅保存基准
    if (!cpu_initialized_)
    {
        previous_ticks_ = current_ticks;
        previous_time_ = now;

        cpu_initialized_ = true;

        return -1.0;
    }

    double elapsed =
        chrono::duration<double>(
            now - previous_time_
        ).count();

    if (elapsed <= 0.0 ||
        current_ticks < previous_ticks_)
    {
        previous_ticks_ = current_ticks;
        previous_time_ = now;

        return -1.0;
    }

    uint64_t delta_ticks =
        current_ticks - previous_ticks_;

    // CPU 实际运行时间，单位为秒
    double cpu_time =
        static_cast<double>(delta_ticks) /
        clock_ticks_;

    // 进程 CPU 占用率
    double usage =
        cpu_time / elapsed * 100.0;

    previous_ticks_ = current_ticks;
    previous_time_ = now;

    return usage;
}

// 读取 NPU 硬件利用率
double ResourceMonitor::read_npu_usage() const
{
    ifstream file(npu_path_);

    if (!file.is_open())
    {
        return -1.0;
    }

    string line;

    double total = 0.0;
    int count = 0;

    while (getline(file, line))
    {
        // 支持类似以下格式：
        // NPU load: 80%
        // Core0: 80%, Core1: 70%

        size_t pos = 0;

        while ((pos = line.find('%', pos))
               != string::npos)
        {
            size_t end = pos;

            // 跳过百分号前面的空格
            while (end > 0 &&
                   (line[end - 1] == ' ' ||
                    line[end - 1] == '\t'))
            {
                --end;
            }

            size_t begin = end;

            // 向前查找数字
            while (begin > 0)
            {
                char c = line[begin - 1];

                if ((c >= '0' && c <= '9') ||
                    c == '.')
                {
                    --begin;
                }
                else
                {
                    break;
                }
            }

            if (begin < end)
            {
                try
                {
                    double value = stod(
                        line.substr(
                            begin,
                            end - begin
                        )
                    );

                    if (isfinite(value) &&
                        value >= 0.0 &&
                        value <= 100.0)
                    {
                        total += value;
                        count++;
                    }
                }
                catch (...)
                {
                    // 忽略无法解析的数据
                }
            }

            ++pos;
        }
    }

    if (count == 0)
    {
        return -1.0;
    }

    // 单核 NPU 直接返回利用率
    // 多核 NPU 返回各项利用率的平均值
    return total / count;
}

// 读取进程内存使用情况
void ResourceMonitor::read_memory(
    ResourceStats &stats
) const
{
    ifstream file("/proc/self/status");

    if (!file.is_open())
    {
        return;
    }

    string line;

    while (getline(file, line))
    {
        istringstream iss(line);

        string key;

        iss >> key;

        if (key == "VmRSS:")
        {
            double value = 0.0;

            if (iss >> value)
            {
                stats.rss_mb =
                    value / 1024.0;
            }
        }
        else if (key == "VmHWM:")
        {
            double value = 0.0;

            if (iss >> value)
            {
                stats.peak_rss_mb =
                    value / 1024.0;
            }
        }
    }
}

// 统一采集资源使用情况
ResourceStats ResourceMonitor::sample()
{
    ResourceStats stats{};

    stats.cpu_usage = read_cpu_usage();

    stats.npu_usage = read_npu_usage();

    read_memory(stats);

    return stats;
}