# 最小化依赖
cmake_minimum_required(VERSION 3.15)


# 项目名称
project(luckfox_yolo  C CXX) 

# 设置标准化C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 第三方库
set(THIRD_PARTY_DIR ${PROJECT_SOURCE_DIR}/third_party)

#opencv

set(OpenCV_DIR ${THIRD_PARTY_DIR}/opencv-linux-armhf/lib/cmake/opencv5)

# media
set(MEDIA_DIR ${THIRD_PARTY_DIR}/media)



find_package(OpenCV REQUIRED COMPONENTS NO_CMAKE_FIND_ROOT_PATH )


# RKNN Runtime
set(RKNN_DIR ${THIRD_PARTY_DIR}/rknpu2)

# RGA
set(RGA_DIR ${THIRD_PARTY_DIR}/rga)

# 创建可执行文件
add_executable(luckfox_yolo
    apps/main.cc
    src/rknn_engine.cc
    src/preprocess.cc
    src/postprocess.cc
    src/face_detector.cc
    ${RGA_DIR}/src/dma_alloc.cpp
    src/video_capture.cc
    src/video_encoder.cc
    src/rtsp_server.cc
    src/video_overlay.cc
    src/resource_monitor.cc
)
# 关闭 GCC ABI 参数传递兼容性提示
target_compile_options(luckfox_yolo PRIVATE
    -Wno-psabi
)

# 头文件路径
target_include_directories(luckfox_yolo PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_DIR}/include
    ${RGA_DIR}/include
    ${MEDIA_DIR}/include
    ${MEDIA_DIR}/include/rkaiq
    ${MEDIA_DIR}/include/rkaiq/uAPI2
    ${MEDIA_DIR}/include/rkaiq/common
    ${MEDIA_DIR}/include/rkaiq/algos
    ${MEDIA_DIR}/include/rkaiq/xcore
    ${MEDIA_DIR}/include/rkaiq/iq_parser
    ${MEDIA_DIR}/include/rkaiq/iq_parser_v2
)

# 链接第三方库
target_link_libraries(luckfox_yolo PRIVATE
    ${OpenCV_LIBS}
    ${RKNN_DIR}/lib/librknnmrt.so
    ${RGA_DIR}/lib/librga.so
    ${MEDIA_DIR}/lib/librockit.so
    ${MEDIA_DIR}/lib/librkaiq.so
    ${MEDIA_DIR}/lib/librtsp.a
    pthread
    dl
    m
)

target_link_options(luckfox_yolo PRIVATE
    "-Wl,-rpath-link,${MEDIA_DIR}/lib"
)
# 添加RGA测试模块
add_subdirectory(tests/rga)

# 添加零拷贝测试模块
add_subdirectory(tests/zero_copy)

# 添加视频测试模块
add_subdirectory(tests/video)