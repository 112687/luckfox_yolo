add_executable(test_rga_resize
    test_resize.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)


target_compile_options(test_rga_resize PRIVATE
    -Wno-psabi
)

target_include_directories( test_rga_resize PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_resize PRIVATE
    ${OpenCV_LIBS}
    ${RGA_DIR}/lib/librga.so
    pthread
    dl
    m
)



add_executable(test_rga_cvtcolor
    test_cvtcolor.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)
target_compile_options(test_rga_resize PRIVATE
    -Wno-psabi
)
target_include_directories(test_rga_cvtcolor PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_cvtcolor PRIVATE
    ${OpenCV_LIBS}
    ${RGA_DIR}/lib/librga.so
    pthread
    dl
    m
)


add_executable(test_rga_padding
    test_padding.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)
target_compile_options(test_rga_resize PRIVATE
    -Wno-psabi
)
target_include_directories(test_rga_padding PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_padding PRIVATE
    ${OpenCV_LIBS}
    ${RGA_DIR}/lib/librga.so
    pthread dl m
)


add_executable(test_rga_letterbox
    test_letterbox.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)
target_compile_options(test_rga_resize PRIVATE
    -Wno-psabi
)
target_include_directories(test_rga_letterbox PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_letterbox PRIVATE
    ${OpenCV_LIBS}
    ${RGA_DIR}/lib/librga.so
    pthread dl m
)



add_executable(test_rga_letterbox_fused
    test_letterbox_fused.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)
target_compile_options(test_rga_resize PRIVATE
    -Wno-psabi
)
target_include_directories(test_rga_letterbox_fused PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_letterbox_fused PRIVATE
    ${OpenCV_LIBS}
    ${RGA_DIR}/lib/librga.so
    pthread dl m
)

add_executable(test_rga_letterbox_hybrid
    test_letterbox_hybrid.cc
    ${RGA_DIR}/src/dma_alloc.cpp
)
target_compile_options(test_rga_letterbox_hybrid PRIVATE
    -Wno-psabi
)

target_include_directories(test_rga_letterbox_hybrid PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${RGA_DIR}/include
)

target_link_libraries(test_rga_letterbox_hybrid PRIVATE
    ${OpenCV_LIBS}
    ${RGA_DIR}/lib/librga.so
    pthread dl m
)