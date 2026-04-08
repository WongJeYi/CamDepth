#include <jni.h>
#include <android/log.h>
#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <dlfcn.h>
#include <vector>
#include <string>
#include <stdlib.h>
#include <fstream>

// --- OpenGL / EGL ---
#define EGL_EGLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#include <GLES3/gl3.h>
#include <GLES3/gl3ext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>

// --- QNN SDK Headers ---
#include "QnnInterface.h"
#include "QnnCommon.h"
#include "System/QnnSystemInterface.h"

// --- NCNN Header ---
#include "ncnn/net.h"
#include "ncnn/gpu.h"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <arm_neon.h>
#include <chrono>
// Helper Macro for logging latency
#define TICK(name) auto start_##name = std::chrono::high_resolution_clock::now();

#define TOCK(name, label) \
    auto end_##name = std::chrono::high_resolution_clock::now(); \
    std::chrono::duration<float, std::milli> elapsed_##name = end_##name - start_##name; \
    LOGI("%s Latency: %.2f ms", label, elapsed_##name.count());
#define LOG_TAG "CamDepth_Native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// --- UDP Streaming State ---
std::thread udp_thread;
std::mutex stream_mutex;
std::condition_variable stream_cv;

std::atomic<bool> is_streaming{false};
std::atomic<bool> has_new_frame{false};

// Shared buffers to pass data between QNN and the UDP Thread
std::vector<float> shared_depth(518 * 518);
std::vector<uint8_t> shared_rgb(518 * 518 * 3);
float shared_intrinsics[9];

// Hardcode your PC's local Wi-Fi IP address here for now
const char* TARGET_PC_IP = "10.182.15.246";
const int TARGET_PORT = 9997;

// Manually defining the Native Handle structure for the Android Linker
typedef struct native_handle {
    int version;
    int numFds;
    int numInts;
    int data[0];
} native_handle_t;
#ifdef __cplusplus
extern "C" {
#endif
const native_handle_t* AHardwareBuffer_getNativeHandle(const AHardwareBuffer* buffer);

#ifdef __cplusplus
}
#endif


// Typedefs for dynamic loading
typedef Qnn_ErrorHandle_t (*QnnInterfaceGetProvidersFn_t)(const QnnInterface_t***, uint32_t*);
typedef Qnn_ErrorHandle_t (*QnnSystemInterfaceGetProvidersFn_t)(const QnnSystemInterface_t***, uint32_t*);

// EGL Android Extension Function Pointers
typedef EGLClientBuffer (EGLAPIENTRYP PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC) (const struct AHardwareBuffer *buffer);
typedef EGLImageKHR (EGLAPIENTRYP PFNEGLCREATEIMAGEKHRPROC) (EGLDisplay dpy, EGLContext ctx, EGLenum target, EGLClientBuffer buffer, const EGLint *attrib_list);
typedef EGLBoolean (EGLAPIENTRYP PFNEGLDESTROYIMAGEKHRPROC) (EGLDisplay dpy, EGLImageKHR image);

PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC eglGetNativeClientBufferANDROID_ptr = nullptr;
PFNEGLCREATEIMAGEKHRPROC eglCreateImageKHR_ptr = nullptr;
PFNEGLDESTROYIMAGEKHRPROC eglDestroyImageKHR_ptr = nullptr;
// ==========================================
// GLOBALS & STATE
// ==========================================

// QNN State
static QnnInterface_t qnnApi;
static QnnSystemInterface_t qnnSysApi;
static Qnn_ContextHandle_t contextHandle = nullptr;
static Qnn_GraphHandle_t graphHandle = nullptr;
static Qnn_MemHandle_t sharedInputHandle = nullptr;
static Qnn_BackendHandle_t backendHandle = nullptr;
static Qnn_DeviceHandle_t deviceHandle = nullptr;
uint8_t* modelBuffer = nullptr;
AHardwareBuffer* processedBuffer = nullptr;

// Standard EGL/GL objects for the scaling
EGLDisplay eglDisplay = EGL_NO_DISPLAY;
EGLContext eglContext = EGL_NO_CONTEXT;
EGLSurface eglSurface = EGL_NO_SURFACE;

// NCNN State
static ncnn::Net depthNet;

// ==========================================
// NCNN IMPLEMENTATION
// ==========================================

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_camdepth_MainActivity_initNcnnFallback(JNIEnv *env, jobject thiz, jstring param_path, jstring bin_path) {
    const char* nativeParamPath = env->GetStringUTFChars(param_path, nullptr);
    const char* nativeBinPath = env->GetStringUTFChars(bin_path, nullptr);

    // 1. Enable Vulkan Compute for Adreno GPU
    ncnn::create_gpu_instance();
    depthNet.opt.use_vulkan_compute = ncnn::get_gpu_count() > 0;
    depthNet.opt.use_fp16_packed = true;
    depthNet.opt.use_fp16_storage = true;
    depthNet.opt.use_fp16_arithmetic = true;

    // 2. Load Model
    // CRITICAL: Ensure your ncnn.param file has "LayerNormalization" renamed to "LayerNorm"
    int ret1 = depthNet.load_param(nativeParamPath);
    int ret2 = depthNet.load_model(nativeBinPath);

    env->ReleaseStringUTFChars(param_path, nativeParamPath);
    env->ReleaseStringUTFChars(bin_path, nativeBinPath);

    if (ret1 != 0 || ret2 != 0) {
        LOGE("NCNN load failed: %d, %d", ret1, ret2);
        return JNI_FALSE;
    }

    LOGI("NCNN Model Loaded Successfully with Vulkan Compute!");
    return JNI_TRUE;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_example_camdepth_MainActivity_executeNcnn(JNIEnv *env, jobject thiz, jobject buffer_obj) {
    AHardwareBuffer* cameraAhb = AHardwareBuffer_fromHardwareBuffer(env, buffer_obj);
    if (!cameraAhb) return nullptr;

    AHardwareBuffer_Desc desc;
    AHardwareBuffer_describe(cameraAhb, &desc);

    void* readPtr = nullptr;
    AHardwareBuffer_lock(cameraAhb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &readPtr);

    // Convert RGBA pixels to NCNN Mat (518x518)
    ncnn::Mat in = ncnn::Mat::from_pixels_resize((const unsigned char*)readPtr, ncnn::Mat::PIXEL_RGBA2RGB, desc.width, desc.height, 518, 518);
    AHardwareBuffer_unlock(cameraAhb, nullptr);

    // Normalize to 0.0 - 1.0 (mean = 0, norm = 1/255.0)
    const float norm_vals[3] = {1 / 255.f, 1 / 255.f, 1 / 255.f};
    in.substract_mean_normalize(0, norm_vals);

    // Extract
    ncnn::Extractor ex = depthNet.create_extractor();
    ex.input("in0", in); // Use the input name from your param file

    ncnn::Mat out;
    ex.extract("934", out); // Use the output name from your param file

    // Return to Java
    size_t outSize = out.w * out.h;
    jfloatArray result = env->NewFloatArray(outSize);
    env->SetFloatArrayRegion(result, 0, outSize, (jfloat*)out.data);

    return result;
}

// ==========================================
// QNN IMPLEMENTATION
// ==========================================

// Helper to get FD from AHardwareBuffer
int getFdFromHardwareBuffer(AHardwareBuffer* buffer) {
    const native_handle_t* nativeHandle = AHardwareBuffer_getNativeHandle(buffer);
    return (nativeHandle && nativeHandle->numFds > 0) ? nativeHandle->data[0] : -1;
}

void initHeadlessEGL() {
    eglDisplay = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(eglDisplay, nullptr, nullptr);

    EGLConfig config;
    EGLint numConfigs;
    EGLint configAttribs[] = {
            EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_NONE
    };
    eglChooseConfig(eglDisplay, configAttribs, &config, 1, &numConfigs);

    EGLint contextAttribs[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    eglContext = eglCreateContext(eglDisplay, config, EGL_NO_CONTEXT, contextAttribs);

    EGLint pbufferAttribs[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
    eglSurface = eglCreatePbufferSurface(eglDisplay, config, pbufferAttribs);

    eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext);

    // Load Extension Pointers
    eglGetNativeClientBufferANDROID_ptr = (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC) eglGetProcAddress("eglGetNativeClientBufferANDROID");
    eglCreateImageKHR_ptr = (PFNEGLCREATEIMAGEKHRPROC) eglGetProcAddress("eglCreateImageKHR");
    eglDestroyImageKHR_ptr = (PFNEGLDESTROYIMAGEKHRPROC) eglGetProcAddress("eglDestroyImageKHR");
}

void gpuScaleBuffer(AHardwareBuffer* src, AHardwareBuffer* dst) {
    if (!eglGetNativeClientBufferANDROID_ptr) return; // Failsafe

    // 1. Wrap Source (Camera Buffer)
    EGLClientBuffer clientSrc = eglGetNativeClientBufferANDROID_ptr(src);
    EGLImageKHR imgSrc = eglCreateImageKHR_ptr(eglDisplay, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, clientSrc, nullptr);

    GLuint texSrc;
    glGenTextures(1, &texSrc);
    glBindTexture(GL_TEXTURE_2D, texSrc);
    glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, imgSrc);

    GLuint fboSrc;
    glGenFramebuffers(1, &fboSrc);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fboSrc);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texSrc, 0);

    // 2. Wrap Destination (NPU 518x518 Buffer)
    EGLClientBuffer clientDst = eglGetNativeClientBufferANDROID_ptr(dst);
    EGLImageKHR imgDst = eglCreateImageKHR_ptr(eglDisplay, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, clientDst, nullptr);

    GLuint texDst;
    glGenTextures(1, &texDst);
    glBindTexture(GL_TEXTURE_2D, texDst);
    glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, imgDst);

    GLuint fboDst;
    glGenFramebuffers(1, &fboDst);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fboDst);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texDst, 0);

    // 3. Hardware Scale
    AHardwareBuffer_Desc srcDesc, dstDesc;
    AHardwareBuffer_describe(src, &srcDesc);
    AHardwareBuffer_describe(dst, &dstDesc);

    glBlitFramebuffer(0, 0, srcDesc.width, srcDesc.height,
                      0, 0, dstDesc.width, dstDesc.height,
                      GL_COLOR_BUFFER_BIT, GL_LINEAR);

    // 4. Cleanup
    glDeleteFramebuffers(1, &fboSrc);
    glDeleteFramebuffers(1, &fboDst);
    glDeleteTextures(1, &texSrc);
    glDeleteTextures(1, &texDst);
    eglDestroyImageKHR_ptr(eglDisplay, imgSrc);
    eglDestroyImageKHR_ptr(eglDisplay, imgDst);
}

void enableUnsignedPD() {
    void* libCdspHandle = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
    if (libCdspHandle) {
        typedef int (*remote_handle_control_fn)(int req, void* data, size_t len);
        auto control_fn = (remote_handle_control_fn)dlsym(libCdspHandle, "remote_handle_control");
        if (control_fn) {
            struct { int domain; int unsigned_pd; } config = { 3, 1 };
            control_fn(0x01, &config, sizeof(config));
            LOGI("Unsigned PD Enabled: Hardware Check Bypassed");
        }
    }
}
void udp_streaming_worker() {
    int sock = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in dest_addr;
    dest_addr.sin_family = AF_INET;
    dest_addr.sin_port = htons(TARGET_PORT);
    inet_pton(AF_INET, TARGET_PC_IP, &dest_addr.sin_addr);

    // A simple struct to pack our 3D point (X, Y, Z, R, G, B)
    struct __attribute__((packed)) Point3D {
        float x, y, z;
        uint8_t r, g, b;
    };

    while (is_streaming.load()) {
        std::unique_lock<std::mutex> lock(stream_mutex);

        // Sleep until a new frame arrives OR the app closes
        stream_cv.wait(lock, [] { return has_new_frame.load() || !is_streaming.load(); });

        if (!is_streaming.load()) break;

        // 1. FAST COPY: Grab the data and unlock instantly so QNN can keep running
        std::vector<float> local_depth = shared_depth;
        std::vector<uint8_t> local_rgb = shared_rgb;
        float local_intrinsics[9];
        memcpy(local_intrinsics, shared_intrinsics, 9 * sizeof(float));

        has_new_frame = false;
        lock.unlock(); // QNN is now free to process the next camera frame!

        // 2. Do the 3D Math in the background
        float fx = local_intrinsics[0], cx = local_intrinsics[2];
        float fy = local_intrinsics[4], cy = local_intrinsics[5];

        std::vector<Point3D> valid_points;
        valid_points.reserve(518 * 518); // Prevent reallocation

        for (int y = 0; y < 518; ++y) {
            for (int x = 0; x < 518; ++x) {
                int idx = y * 518 + x;
                float z = local_depth[idx];

                if (z > 0.1f && z < 20.0f) { // Valid depth filter
                    Point3D pt;
                    pt.x = (x - cx) * z / fx;
                    pt.y = (y - cy) * z / fy;
                    pt.z = z;
                    pt.r = local_rgb[idx * 3];
                    pt.g = local_rgb[idx * 3 + 1];
                    pt.b = local_rgb[idx * 3 + 2];
                    valid_points.push_back(pt);
                }
            }
        }

        // 3. UDP Fragmentation and Transmission
        // Max safe UDP payload is ~60,000 bytes. Each Point3D is 15 bytes.
        // So we can safely send 4,000 points per packet.
        const int POINTS_PER_PACKET = 4000;
        int total_points = valid_points.size();
        int total_chunks = (total_points + POINTS_PER_PACKET - 1) / POINTS_PER_PACKET;

        for (int chunk_idx = 0; chunk_idx < total_chunks; ++chunk_idx) {
            int start_idx = chunk_idx * POINTS_PER_PACKET;
            int points_in_this_chunk = std::min(POINTS_PER_PACKET, total_points - start_idx);

            // Payload: [Chunk Index (4 bytes)] [Total Chunks (4 bytes)] [Points Data...]
            int header_size = 8;
            int payload_size = header_size + (points_in_this_chunk * sizeof(Point3D));

            std::vector<uint8_t> packet(payload_size);

            // Pack Header
            memcpy(packet.data(), &chunk_idx, sizeof(int));
            memcpy(packet.data() + 4, &total_chunks, sizeof(int));

            // Pack 3D Points
            memcpy(packet.data() + 8, &valid_points[start_idx], points_in_this_chunk * sizeof(Point3D));

            // Blast over Wi-Fi
            // Blast over Wi-Fi and check for errors
            ssize_t sent_bytes = sendto(sock, packet.data(), payload_size, 0, (struct sockaddr*)&dest_addr, sizeof(dest_addr));
            if (sent_bytes < 0) {
                LOGE("UDP Send failed! Error code: %d, Message: %s", errno, strerror(errno));
            }
        }

        LOGI("Sent Frame over UDP: %d points in %d chunks", total_points, total_chunks);
    }

    close(sock);
}
extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_camdepth_MainActivity_initNpuModel(JNIEnv *env, jobject thiz, jstring model_path) {
    enableUnsignedPD();
    // Start UDP Background Thread
    is_streaming = true;
    has_new_frame = false;
    udp_thread = std::thread(udp_streaming_worker);
    const char* nativeModelPath = env->GetStringUTFChars(model_path, nullptr);
    if (!nativeModelPath) return JNI_FALSE;

    LOGI("Attempting to load QNN Model from: %s", nativeModelPath);

    void* systemLibHandle = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_GLOBAL);
    if (!systemLibHandle) {
        // Log error: dlerror()
    }

    // 2. Load the HTP Backend (The Logic)
    void* htpLibHandle = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_GLOBAL);
    if (!htpLibHandle) {
        // Log error: dlerror()
    }
    if (!htpLibHandle || !systemLibHandle) {
        LOGE("Failed to load QNN HTP or System .so libraries");
        env->ReleaseStringUTFChars(model_path, nativeModelPath);
        return JNI_FALSE;
    }

    // 2. Map the API Function Pointers
    auto getProviders = (QnnInterfaceGetProvidersFn_t)dlsym(htpLibHandle, "QnnInterface_getProviders");
    const QnnInterface_t** interfaceList;
    uint32_t numProviders;
    getProviders(&interfaceList, &numProviders);
    qnnApi = *(interfaceList[0]);

    auto getSysProviders = (QnnSystemInterfaceGetProvidersFn_t)dlsym(systemLibHandle, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t** sysInterfaceList;
    uint32_t numSysProviders;
    getSysProviders(&sysInterfaceList, &numSysProviders);
    qnnSysApi = *(sysInterfaceList[0]);

    // 3. Read the .dlc / .bin model file into an ALIGNED RAM buffer
    FILE* file = fopen(nativeModelPath, "rb");
    if (!file) {
        LOGE("Failed to open model file: %s", nativeModelPath);
        env->ReleaseStringUTFChars(model_path, nativeModelPath);
        return JNI_FALSE;
    }

    fseek(file, 0, SEEK_END);
    size_t bufferSize = ftell(file);
    fseek(file, 0, SEEK_SET);

    // CRITICAL: HTP requires 4096-byte alignment
    void* alignedBuffer = nullptr;
    if (posix_memalign(&alignedBuffer, 4096, bufferSize) != 0) {
        LOGE("Failed to allocate aligned memory for model");
        fclose(file);
        return JNI_FALSE;
    }

    modelBuffer = (uint8_t*)alignedBuffer;
    fread(modelBuffer, 1, bufferSize, file);
    fclose(file);

    LOGI("Model loaded into aligned buffer. Size: %zu bytes", bufferSize);
    // 4. Initialize QNN Backend & Device
    if (qnnApi.v2_32.backendCreate(nullptr, nullptr, &backendHandle) != QNN_SUCCESS) {
        LOGE("Failed to create QNN Backend");
        free(modelBuffer);
        return JNI_FALSE;
    }

    if (qnnApi.v2_32.deviceCreate(nullptr, nullptr, &deviceHandle) != QNN_SUCCESS) {
        LOGE("Failed to create QNN Device");
        free(modelBuffer);
        return JNI_FALSE;
    }

    // 5. Use System API to extract the Graph Name from the binary
    QnnSystemContext_Handle_t sysCtxHandle = nullptr;
    qnnSysApi.v1_7.systemContextCreate(&sysCtxHandle);

    const QnnSystemContext_BinaryInfo_t* binaryInfo = nullptr;
    Qnn_ContextBinarySize_t binaryInfoSize = 0;
    qnnSysApi.v1_7.systemContextGetBinaryInfo(sysCtxHandle, modelBuffer, bufferSize, &binaryInfo, &binaryInfoSize);

    if (!binaryInfo) {
        LOGE("Failed to extract binary info from the model buffer.");
        qnnSysApi.v1_7.systemContextFree(sysCtxHandle);
        free(modelBuffer);
        return JNI_FALSE;
    }

    const QnnSystemContext_GraphInfo_t* graphInfoPtr = nullptr;
    const char* graphName = nullptr;

    if (binaryInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 && binaryInfo->contextBinaryInfoV1.numGraphs > 0) {
        graphInfoPtr = &binaryInfo->contextBinaryInfoV1.graphs[0];
    } else if (binaryInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2 && binaryInfo->contextBinaryInfoV2.numGraphs > 0) {
        graphInfoPtr = &binaryInfo->contextBinaryInfoV2.graphs[0];
    } else if (binaryInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3 && binaryInfo->contextBinaryInfoV3.numGraphs > 0) {
        graphInfoPtr = &binaryInfo->contextBinaryInfoV3.graphs[0];
    }

    if (graphInfoPtr) {
        if (graphInfoPtr->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
            graphName = graphInfoPtr->graphInfoV1.graphName;
        } else if (graphInfoPtr->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
            graphName = graphInfoPtr->graphInfoV2.graphName;
        } else if (graphInfoPtr->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
            graphName = graphInfoPtr->graphInfoV3.graphName;
        }
    }
    LOGE("Hello");

    if (!graphName) {
        LOGE("Failed to parse nested graph name from DLC! Binary Ver: %d", binaryInfo->version);
        qnnSysApi.v1_7.systemContextFree(sysCtxHandle);
        free(modelBuffer);
        return JNI_FALSE;
    }

    LOGI("Breadcrumb 1: Copying graph name to safe string");
    std::string safeGraphName(graphName);

    LOGI("Breadcrumb 2: Freeing System Context");
    qnnSysApi.v1_7.systemContextFree(sysCtxHandle);
    sysCtxHandle = nullptr;

    LOGI("Breadcrumb 3: Creating Executable Context from Binary");
    auto ctxStatus = qnnApi.v2_32.contextCreateFromBinary(
            backendHandle,
            deviceHandle,
            nullptr,      // contextConfigs
            modelBuffer,  // Must be the memalign-ed buffer!
            bufferSize,
            &contextHandle,
            nullptr       // profileHandle
    );

    LOGI("Breadcrumb 4: Context creation finished! Status: %d", ctxStatus);
    if (ctxStatus != QNN_SUCCESS) {
        LOGE("Failed to create Context from Binary!");
        return JNI_FALSE;
    }

    LOGI("Breadcrumb 5: Retrieving Graph from Context");
    auto graphStatus = qnnApi.v2_32.graphRetrieve(
            contextHandle,
            safeGraphName.c_str(),
            &graphHandle
    );

    LOGI("Breadcrumb 6: Graph retrieved! Status: %d", graphStatus);
    if (graphStatus != QNN_SUCCESS) {
        LOGE("Failed to get graph using name: %s", safeGraphName.c_str());
        return JNI_FALSE;
    }

    LOGI("Breadcrumb 7: Initialization Complete!");
    // Cleanup initialization resources
    qnnSysApi.v1_7.systemContextFree(sysCtxHandle);
    env->ReleaseStringUTFChars(model_path, nativeModelPath);

    return JNI_TRUE;
}
#include <android/hardware_buffer_jni.h>
#include <android/log.h>
#include <stdlib.h>

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "CamDepth_QNN", __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "CamDepth_QNN", __VA_ARGS__)

void generate_point_cloud(const uint8_t* rgb, const float* depth, const float* intrinsics, int width, int height, const std::string& filename) {
    std::ofstream out(filename);
    if (!out.is_open()) {
        LOGE("Failed to open file for writing: %s", filename.c_str());
        return;
    }

    // Extract intrinsics from the 3x3 array [fx, 0, cx, 0, fy, cy, 0, 0, 1]
    float fx = intrinsics[0];
    float cx = intrinsics[2];
    float fy = intrinsics[4];
    float cy = intrinsics[5];

    // 1. Count valid points (ignore extreme outliers or zero depth)
    int valid_points = 0;
    for (int i = 0; i < width * height; ++i) {
        if (depth[i] > 0.01f && depth[i] < 20.0f) { // Arbitrary near/far clipping
            valid_points++;
        }
    }

    // 2. Write PLY Header
    out << "ply\n";
    out << "format ascii 1.0\n";
    out << "element vertex " << valid_points << "\n";
    out << "property float x\n";
    out << "property float y\n";
    out << "property float z\n";
    out << "property uchar red\n";
    out << "property uchar green\n";
    out << "property uchar blue\n";
    out << "end_header\n";

    // 3. Project 2D pixels to 3D Space
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            float z = depth[idx];

            if (z > 0.01f && z < 20.0f) {
                // The 3D Projection Math
                float pt_x = (x - cx) * z / fx;
                float pt_y = (y - cy) * z / fy;

                int c_idx = idx * 3;
                int r = rgb[c_idx];
                int g = rgb[c_idx + 1];
                int b = rgb[c_idx + 2];

                // Write X, Y, Z, R, G, B
                out << pt_x << " " << pt_y << " " << z << " " << r << " " << g << " " << b << "\n";
            }
        }
    }
    out.close();
    LOGI("Successfully saved 3D Point Cloud with %d vertices to %s", valid_points, filename.c_str());
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_example_camdepth_MainActivity_executeZeroCopy(JNIEnv *env, jobject thiz, jobject buffer_obj, jfloatArray intrinsics_array) {
    if (!graphHandle) {
        LOGE("NPU Graph Handle is null!");
        return nullptr;
    }
    TICK(pre);

    AHardwareBuffer* cameraAhb = AHardwareBuffer_fromHardwareBuffer(env, buffer_obj);
    if (!cameraAhb) {
        LOGE("Failed to get AHardwareBuffer from Java object");
        return nullptr;
    }

    AHardwareBuffer_Desc desc;
    AHardwareBuffer_describe(cameraAhb, &desc);

    // 1. Lock the HardwareBuffer to read the raw pixels
    void* readPtr = nullptr;
    int lockStatus = AHardwareBuffer_lock(cameraAhb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &readPtr);
    if (lockStatus != 0 || readPtr == nullptr) {
        LOGE("Failed to lock HardwareBuffer");
        return nullptr;
    }

    // 2. Allocate 128-byte ALIGNED CPU memory for the 518x518 Float32 input
    size_t modelWidth = 518;
    size_t modelHeight = 518;
    size_t floatBufferSize = modelWidth * modelHeight * 3 * sizeof(float);

    void* alignedInput = nullptr;
    posix_memalign(&alignedInput, 4096, floatBufferSize); // Hardware requirement
    float* floatInputData = (float*)alignedInput;

    uint8_t* pixelData = (uint8_t*)readPtr;

    // Step 3: Bilinear-style Stretch (RGBA -> RGB Float32)
    float scaleX = (float)desc.width / 518.0f;
    float scaleY = (float)desc.height / 518.0f;

    for (int y = 0; y < 518; y++) {
        for (int x = 0; x < 518; x++) {
            // Find the corresponding pixel in the original rectangular camera frame
            int srcX = (int)(x * scaleX);
            int srcY = (int)(y * scaleY);

            int srcIndex = (srcY * desc.stride + srcX) * 4;
            int dstIndex = (y * 518 + x) * 3;

            // Normalize 0-255 to 0.0-1.0
            floatInputData[dstIndex + 0] = (float)pixelData[srcIndex + 0] / 255.0f;
            floatInputData[dstIndex + 1] = (float)pixelData[srcIndex + 1] / 255.0f;
            floatInputData[dstIndex + 2] = (float)pixelData[srcIndex + 2] / 255.0f;
        }
    }

    AHardwareBuffer_unlock(cameraAhb, nullptr);
    TOCK(pre, "Preprocessing");
    TICK(npu);
    // 4. Setup QNN Input Tensor
    uint32_t dimensions[] = {1, 518, 518, 3};
    Qnn_Tensor_t inputTensor = QNN_TENSOR_INIT;
    inputTensor.version = QNN_TENSOR_VERSION_1;
    inputTensor.v1.id = 1;
    inputTensor.v1.name = "image";
    inputTensor.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
    inputTensor.v1.dataType = QNN_DATATYPE_FLOAT_32;
    inputTensor.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    inputTensor.v1.rank = 4;
    inputTensor.v1.dimensions = dimensions;
    inputTensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    inputTensor.v1.clientBuf.data = floatInputData;
    inputTensor.v1.clientBuf.dataSize = floatBufferSize;

    // 5. Setup QNN Output Tensor
    uint32_t outDimensions[] = {1, 518, 518, 1};
    size_t outBufferSize = modelWidth * modelHeight * sizeof(float);

    void* alignedOutput = nullptr;
    posix_memalign(&alignedOutput, 4096, outBufferSize);

    Qnn_Tensor_t outputTensor = QNN_TENSOR_INIT;
    outputTensor.version = QNN_TENSOR_VERSION_1;
    outputTensor.v1.id = 1411;
    outputTensor.v1.name = "depth_estimates";
    outputTensor.v1.type = QNN_TENSOR_TYPE_APP_READ;
    outputTensor.v1.dataType = QNN_DATATYPE_FLOAT_32;
    outputTensor.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    outputTensor.v1.rank = 4;
    outputTensor.v1.dimensions = outDimensions;
    outputTensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    outputTensor.v1.clientBuf.dataSize = outBufferSize;
    outputTensor.v1.clientBuf.data = alignedOutput;

    // 6. Execute Graph!
    jfloatArray result = nullptr;
    auto execStatus = qnnApi.v2_32.graphExecute(graphHandle, &inputTensor, 1, &outputTensor, 1, nullptr, nullptr);
    TOCK(npu, "NPU Inference");
    TICK(post);
    if (execStatus == QNN_SUCCESS) {
        LOGI("Pipeline Step 5 SUCCESS: Graph executed seamlessly!");
        result = env->NewFloatArray(modelWidth * modelHeight);
        env->SetFloatArrayRegion(result, 0, modelWidth * modelHeight, (jfloat*)outputTensor.v1.clientBuf.data);

        // Extract Intrinsics
        jfloat* intrinsics_elements = env->GetFloatArrayElements(intrinsics_array, nullptr);
        float real_intrinsics[9];
        for (int i = 0; i < 9; i++) {
            real_intrinsics[i] = intrinsics_elements[i];
        }
        env->ReleaseFloatArrayElements(intrinsics_array, intrinsics_elements, JNI_ABORT);

        // ==========================================
        // THREAD HAND-OFF: Pass data to the UDP Worker
        // ==========================================
        {
            std::lock_guard<std::mutex> lock(stream_mutex);

            // Copy Depth
            memcpy(shared_depth.data(), outputTensor.v1.clientBuf.data, modelWidth * modelHeight * sizeof(float));

            // Reconstruct and Copy RGB
            for (int i = 0; i < modelWidth * modelHeight * 3; ++i) {
                shared_rgb[i] = static_cast<uint8_t>(floatInputData[i] * 255.0f);
            }

            // Copy Intrinsics
            memcpy(shared_intrinsics, real_intrinsics, 9 * sizeof(float));

            has_new_frame = true;
        }
        // Wake up the background thread to do the work!
        stream_cv.notify_one();

    } else {
        LOGE("QNN Graph Execution FAILED! Error Code: %d", execStatus);
    }

    // 9. Prevent Memory Leaks
    free(alignedInput);
    free(alignedOutput);
    TOCK(post, "Post-processing");
    return result;
}
// ==========================================
// CLEANUP
// ==========================================

extern "C" JNIEXPORT void JNICALL
Java_com_example_camdepth_MainActivity_cleanupNcnn(JNIEnv *env, jobject thiz) {
// --- QNN Cleanup (With Handle fixes) ---
// Shut down UDP Thread safely
if (is_streaming.load()) {
    is_streaming = false;
    stream_cv.notify_one(); // Wake it up so it can exit the loop
    if (udp_thread.joinable()) {
        udp_thread.join();
    }
}
if (graphHandle) { graphHandle = nullptr; }
if (contextHandle) { qnnApi.v2_32.contextFree(contextHandle, nullptr); contextHandle = nullptr; }
if (deviceHandle) { qnnApi.v2_32.deviceFree(deviceHandle); deviceHandle = nullptr; }
if (backendHandle) { qnnApi.v2_32.backendFree(backendHandle); backendHandle = nullptr; }

if (sharedInputHandle) { qnnApi.v2_32.memDeRegister(&sharedInputHandle, 1); sharedInputHandle = nullptr; }
if (processedBuffer) { AHardwareBuffer_release(processedBuffer); processedBuffer = nullptr; }
if (modelBuffer) { free(modelBuffer); modelBuffer = nullptr; }

// --- NCNN Cleanup ---
depthNet.clear();
ncnn::destroy_gpu_instance();
}