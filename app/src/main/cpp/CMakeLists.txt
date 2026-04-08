cmake_minimum_required(VERSION 3.22.1)
project("camdepth")

# --- 1. OPENCV-MOBILE ---
set(OPENCV_MOBILE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/opencv-mobile-4.13.0-android/sdk/native")
set(OpenCV_INCLUDE_DIRS "${OPENCV_MOBILE_DIR}/jni/include")

file(GLOB OpenCV_LIBS "${OPENCV_MOBILE_DIR}/staticlibs/${ANDROID_ABI}/*.a")
file(GLOB OpenCV_3RDPARTY_LIBS "${OPENCV_MOBILE_DIR}/3rdparty/libs/${ANDROID_ABI}/*.a")

# --- 2. NCNN CONFIGURATION ---
set(NCNN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/ncnn-20260113-android-vulkan/${ANDROID_ABI}")

# Include ncnn headers
include_directories(${NCNN_DIR}/include)

# Dynamically find all available ncnn static libraries (.a files)
# This prevents errors if files like libOGLCompiler.a are missing
file(GLOB NCNN_LIBS "${NCNN_DIR}/lib/*.a")

# --- 3. CREATE YOUR LIBRARY ---
add_library(${CMAKE_PROJECT_NAME} SHARED native-lib.cpp)

# --- 4. SUBDIRECTORIES ---
add_subdirectory(libyuv)

# --- 5. INCLUDE PATHS ---
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        ${OpenCV_INCLUDE_DIRS}
        "libyuv/include"
        "C:/Program Files/Qualcomm/qairt/2.43.0.260128/include/QNN"
)
# Force CMake to find the exact location of the NDK's OpenMP
set(OPENMP_LIBRARIES_ABS "${ANDROID_NDK}/toolchains/llvm/prebuilt/${ANDROID_HOST_TAG}/lib/clang/19/lib/linux/aarch64/libomp.a")

target_link_libraries(${CMAKE_PROJECT_NAME}
        # Place the libraries that NEED OpenMP first
        ${NCNN_LIBS}
        ${OpenCV_LIBS}
        ${OpenCV_3RDPARTY_LIBS}
        yuv

        # The Fix: Link OpenMP TWICE or use --start-group
        # This forces the linker to resolve circular dependencies between
        # OpenCV's calls and the OpenMP implementation
        -Wl,--start-group
        "${OPENMP_LIBRARIES_ABS}"
        -fopenmp
        -static-openmp
        -Wl,--end-group

        # Qualcomm and System libs
        "C:/Program Files/Qualcomm/qairt/2.43.0.260128/lib/aarch64-android/libQnnSystem.so"
        "C:/Program Files/Qualcomm/qairt/2.43.0.260128/lib/aarch64-android/libQnnHtp.so"
        log android EGL GLESv3 vulkan nativewindow camera2ndk mediandk atomic m
)