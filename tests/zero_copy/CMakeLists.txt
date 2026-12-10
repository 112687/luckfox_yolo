add_executable(test_rga_rknn_import
    test_import.cc
)

target_include_directories(test_rga_rknn_import PRIVATE
    ${RKNN_DIR}/include
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_rknn_import PRIVATE
    ${RKNN_DIR}/lib/librknnmrt.so
    ${RGA_DIR}/lib/librga.so
    pthread
    dl
    m
)



add_executable(test_rga_rknn_write
    test_write.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)

target_include_directories(test_rga_rknn_write PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_DIR}/include
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_rknn_write PRIVATE
    ${OpenCV_LIBS}
    ${RKNN_DIR}/lib/librknnmrt.so
    ${RGA_DIR}/lib/librga.so
    pthread
    dl
    m
)


add_executable(test_rga_rknn_inference
    test_inference.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)

target_include_directories(test_rga_rknn_inference PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_DIR}/include
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_rknn_inference PRIVATE
    ${OpenCV_LIBS}
    ${RKNN_DIR}/lib/librknnmrt.so
    ${RGA_DIR}/lib/librga.so
    pthread
    dl
    m
)

add_executable(test_rga_rknn_letterbox
    test_letterbox.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)

target_include_directories(test_rga_rknn_letterbox PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_DIR}/include
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_rknn_letterbox PRIVATE
    ${OpenCV_LIBS}
    ${RKNN_DIR}/lib/librknnmrt.so
    ${RGA_DIR}/lib/librga.so
    pthread
    dl
    m
)