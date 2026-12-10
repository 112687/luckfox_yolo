# RV1106 交叉编译工具链
message(STATUS "RV1106 toolchain loaded")

# 目标操作系统和处理器架构


set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR arm)

# 交叉编译工具链路径
set(TOOLCHAIN_DIR
    /home/wfh/Luckfox-pico-max/luckfox-pico/tools/linux/toolchain/arm-rockchip830-linux-uclibcgnueabihf
)

# 指定 C 和 C++ 编译器
set(CMAKE_C_COMPILER
    ${TOOLCHAIN_DIR}/bin/arm-rockchip830-linux-uclibcgnueabihf-gcc
)

set(CMAKE_CXX_COMPILER
    ${TOOLCHAIN_DIR}/bin/arm-rockchip830-linux-uclibcgnueabihf-g++
)

# 搜索策略
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# 打印编译器信息

message(STATUS "CXX compiler: ${CMAKE_CXX_COMPILER}")