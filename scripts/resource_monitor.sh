
#!/bin/sh

# 
# 在后台运行 C++ 人脸检测程序，同时每秒采集一次 CPU、内存和 NPU 使用率，并保存到 CSV 文件中。
# 
#后台自动benchmark

# ./luckfox_yolo > benchmark.log  2>&1 &
./tests/video/test_video_zero_copy &

PID=$!

echo "Monitoring PID $PID"

#初始化csv

echo "Time,CPU_Ticks,RSS_kB,HWM_kB,NPU_Load" > results/profiling/resource_video_zero_copy.csv

#程序运行期间每秒一次采样
while [ -r /proc/$PID/status ]

do 
    #cpu累计运行时间
    CPU=$(awk '{print $14+$15}' /proc/$PID/stat)

    # 当前物理内存占用
    RSS=$(awk '/^VmRSS:/ {print $2}' /proc/$PID/status)

     # 历史峰值物理内存占用
    HWM=$(awk '/^VmHWM:/ {print $2}' /proc/$PID/status)

    # NPU 使用率
    NPU=$(awk '{print $3}' /proc/rknpu/load | tr -d '%')

    # 保存采样数据
    if [ -n "$CPU" ] && [ -n "$RSS" ] && [ -n "$HWM" ]; then
        echo "$(date +%s),$CPU,$RSS,$HWM,$NPU" >> results/profiling/resource_video_zero_copy.csv
    fi
sleep 1
done

wait $PID

echo "Resource monitoring completed!"