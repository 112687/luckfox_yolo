# Media SDK 头文件路径
set(MEDIA_INCLUDE_DIRS
    ${MEDIA_DIR}/include
    ${MEDIA_DIR}/include/rkaiq
    ${MEDIA_DIR}/include/rkaiq/uAPI2
    ${MEDIA_DIR}/include/rkaiq/common
    ${MEDIA_DIR}/include/rkaiq/algos
    ${MEDIA_DIR}/include/rkaiq/xcore
    ${MEDIA_DIR}/include/rkaiq/iq_parser
    ${MEDIA_DIR}/include/rkaiq/iq_parser_v2
)

# 视频采集测试
add_executable(test_capture
    test_capture.cc
)

target_include_directories(test_capture PRIVATE
    ${MEDIA_INCLUDE_DIRS}
)

target_link_options(test_capture PRIVATE
    "-Wl,-rpath-link,${MEDIA_DIR}/lib"
)

target_link_libraries(test_capture PRIVATE
    ${MEDIA_DIR}/lib/librockit.so
    ${MEDIA_DIR}/lib/librkaiq.so
    pthread
    dl
    m
)

# 视频零拷贝推理测试
add_executable(test_video_zero_copy
    test_video_zero_copy.cc
    ${PROJECT_SOURCE_DIR}/src/rknn_engine.cc
    ${PROJECT_SOURCE_DIR}/src/postprocess.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)

target_include_directories(test_video_zero_copy PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_DIR}/include
    ${RGA_DIR}/include
    ${MEDIA_INCLUDE_DIRS}
)

target_link_options(test_video_zero_copy PRIVATE
    "-Wl,-rpath-link,${MEDIA_DIR}/lib"
)

target_link_libraries(test_video_zero_copy PRIVATE
    ${OpenCV_LIBS}
    ${RKNN_DIR}/lib/librknnmrt.so
    ${RGA_DIR}/lib/librga.so
    ${MEDIA_DIR}/lib/librockit.so
    ${MEDIA_DIR}/lib/librkaiq.so
    pthread
    dl
    m
)


# VI + VENC + RTSP 联合测试
add_executable(test_rtsp
    test_rtsp.cc
    ${PROJECT_SOURCE_DIR}/src/video_capture.cc
)

target_include_directories(test_rtsp PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${MEDIA_INCLUDE_DIRS}
)

target_link_options(test_rtsp PRIVATE
    "-Wl,-rpath-link,${MEDIA_DIR}/lib"
)

target_link_libraries(test_rtsp PRIVATE
    ${MEDIA_DIR}/lib/librockit.so
    ${MEDIA_DIR}/lib/librkaiq.so
    ${MEDIA_DIR}/lib/librtsp.a
    pthread
    dl
    m
)

add_executable(test_rgn
    test_rgn.cc
    ${PROJECT_SOURCE_DIR}/src/video_capture.cc
    ${PROJECT_SOURCE_DIR}/src/video_encoder.cc
    ${PROJECT_SOURCE_DIR}/src/rtsp_server.cc
)

target_include_directories(test_rgn PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${MEDIA_INCLUDE_DIRS}
)

target_link_options(test_rgn PRIVATE
    "-Wl,-rpath-link,${MEDIA_DIR}/lib"
)

target_link_libraries(test_rgn PRIVATE
    ${MEDIA_DIR}/lib/librockit.so
    ${MEDIA_DIR}/lib/librkaiq.so
    ${MEDIA_DIR}/lib/librtsp.a
    pthread
    dl
    m
)