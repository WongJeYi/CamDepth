package com.example.camdepth

import android.Manifest
import android.content.pm.PackageManager
import android.hardware.HardwareBuffer
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.example.camdepth.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    // Dedicated background thread for NPU/GPU to keep UI at 60fps
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private lateinit var binding: ActivityMainBinding
    private val TAG = "CamDepth_Unified"
    private val CAMERA_PERMISSION_CODE = 10
    // Store scaled camera intrinsics for the C++ Point Cloud generator
    private var scaledIntrinsics = floatArrayOf(
        500.0f, 0.0f, 259.0f,
        0.0f, 500.0f, 259.0f,
        0.0f, 0.0f, 1.0f
    )

    // --- AI ENGINE TOGGLE ---
    // @Volatile ensures the background camera thread instantly sees changes made by the UI toggle
    @Volatile
    private var isUsingQnn = false

    companion object {
        init {
            try {
                System.loadLibrary("QnnSystem")
                System.loadLibrary("QnnHtp")
                System.loadLibrary("camdepth")
                Log.i("CamDepth", "Native Libraries Loaded Successfully")
            } catch (e: UnsatisfiedLinkError) {
                Log.e("CamDepth", "Failed to load libs: ${e.message}")
            }
        }
    }

    // --- QNN JNI Declarations ---
    private external fun initNpuModel(modelPath: String): Boolean
    // Add the FloatArray parameter for intrinsics
    private external fun executeZeroCopy(buffer: HardwareBuffer, intrinsics: FloatArray): FloatArray?

    // --- NCNN JNI Declarations ---
    private external fun initNcnnFallback(paramPath: String, binPath: String): Boolean
    private external fun executeNcnn(buffer: HardwareBuffer): FloatArray?
    private external fun cleanupNcnn()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // FIX 1: Bring switch to the absolute front so you can actually touch it!
        binding.engineToggle.bringToFront()

        // Wire the toggle switch to the variable
        binding.engineToggle.setOnCheckedChangeListener { _, isChecked ->
            isUsingQnn = isChecked
            val engineName = if (isChecked) "QNN Hardware" else "NCNN Vulkan"
            Toast.makeText(this, "Switched to $engineName", Toast.LENGTH_SHORT).show()
        }

        if (allPermissionsGranted()) {
            setupAiLifecycle()
        } else {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_CODE) {
            if (allPermissionsGranted()) {
                setupAiLifecycle()
            } else {
                Toast.makeText(this, "Camera permission is required.", Toast.LENGTH_LONG).show()
                finish()
            }
        }
    }

    private fun setupAiLifecycle() {
        val nativeLibDir = applicationInfo.nativeLibraryDir

        // 1. Setup QNN ADSP Paths
        try {
            val adspPath = "$nativeLibDir;/vendor/lib/rfsa/adsp;/vendor/dsp"
            android.system.Os.setenv("ADSP_LIBRARY_PATH", adspPath, true)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to set ADSP_LIBRARY_PATH", e)
        }

        // 2. Prepare QNN Skel File
        val skelName = "libQnnHtpV81Skel.so"
        val skelDir = File(filesDir, "qnn_skel").apply { if (!exists()) mkdirs() }
        val publicSkel = File(skelDir, skelName)

        File(nativeLibDir, skelName).let { internal ->
            if (internal.exists()) {
                internal.inputStream().use { input ->
                    FileOutputStream(publicSkel).use { output -> input.copyTo(output) }
                }
            }
        }

        // 3. Copy Models from Assets to Internal Storage
        val qnnModelPath = copyAssetToInternal("models/depth_anything_v3.bin") // Or .dlc

        // FIX 2: Load the new _sim files, NOT the old ncnn.param!
        val ncnnParamPath = copyAssetToInternal("models/depth_anything_v3_sim.ncnn.param")
        val ncnnBinPath = copyAssetToInternal("models/depth_anything_v3_sim.ncnn.bin")

        // 4. Initialize Both Engines in Background
        lifecycleScope.launch(Dispatchers.IO) {
            val qnnSuccess = initNpuModel(qnnModelPath)
            val ncnnSuccess = initNcnnFallback(ncnnParamPath, ncnnBinPath)

            // Switch back to Main Thread to update UI and start Camera
            withContext(Dispatchers.Main) {
                if (qnnSuccess || ncnnSuccess) {
                    binding.sampleText.text = "AI Ready! QNN: $qnnSuccess | NCNN: $ncnnSuccess"
                    startCamera()
                } else {
                    binding.sampleText.text = "All AI Engines Failed to Init - Check Logcat"
                }
            }
        }
    }
    @androidx.camera.core.ExperimentalGetImage
    @androidx.annotation.OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        var widestCameraId = "0" // Fallback default
        var shortestFocalLength = Float.MAX_VALUE

        // ==========================================
        // 1. Find the Wide-Angle Camera & Intrinsics
        // ==========================================
        try {
            val cameraManager = getSystemService(android.content.Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager

            // Loop through all cameras to find the widest back-facing lens
            for (id in cameraManager.cameraIdList) {
                val chars = cameraManager.getCameraCharacteristics(id)
                val facing = chars.get(android.hardware.camera2.CameraCharacteristics.LENS_FACING)

                if (facing == android.hardware.camera2.CameraCharacteristics.LENS_FACING_BACK) {
                    val focalLengths = chars.get(android.hardware.camera2.CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                    if (focalLengths != null && focalLengths.isNotEmpty()) {
                        // The smallest focal length is the widest lens
                        if (focalLengths[0] < shortestFocalLength) {
                            shortestFocalLength = focalLengths[0]
                            widestCameraId = id
                        }
                    }
                }
            }

            Log.i(TAG, "Selected Widest Camera ID: $widestCameraId (Focal Length: $shortestFocalLength mm)")

            // Extract intrinsics for this specific wide camera
            val chars = cameraManager.getCameraCharacteristics(widestCameraId)
            val rawIntrinsics = chars.get(android.hardware.camera2.CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            val activeArraySize = chars.get(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)

            if (rawIntrinsics != null && activeArraySize != null) {
                val sensorWidth = activeArraySize.width().toFloat()
                val sensorHeight = activeArraySize.height().toFloat()

                // Scale down to our 518x518 model resolution
                val scaleX = 518.0f / sensorWidth
                val scaleY = 518.0f / sensorHeight

                scaledIntrinsics = floatArrayOf(
                    rawIntrinsics[0] * scaleX, 0.0f, rawIntrinsics[2] * scaleX,
                    0.0f, rawIntrinsics[1] * scaleY, rawIntrinsics[3] * scaleY,
                    0.0f, 0.0f, 1.0f
                )
                Log.i(TAG, "Successfully extracted and scaled Wide Camera Intrinsics")
            } else {
                Log.w(TAG, "Wide Camera does not report intrinsics. Using fallback dummy values.")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to retrieve Camera Intrinsics", e)
        }

        // ==========================================
        // 2. Bind CameraX to that specific Camera ID
        // ==========================================
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(binding.viewFinder.surfaceProvider)
            }

            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(518, 518),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER
                    )
                )
                .build()

            val imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setResolutionSelector(resolutionSelector)
                .setImageQueueDepth(1)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            imageAnalyzer.setAnalyzer(inferenceExecutor) { imageProxy ->
                val mediaImage = imageProxy.image
                if (mediaImage == null) {
                    imageProxy.close()
                    return@setAnalyzer
                }

                val hBuffer = mediaImage.hardwareBuffer
                if (hBuffer == null) {
                    imageProxy.close()
                    return@setAnalyzer
                }

                // Route to QNN or NCNN
                val depthMap = if (isUsingQnn) {
                    executeZeroCopy(hBuffer, scaledIntrinsics)
                } else {
                    executeNcnn(hBuffer)
                }

                if (depthMap != null) {
                    runOnUiThread { binding.heatmapOverlay.updateData(depthMap) }
                }

                hBuffer.close()
                imageProxy.close()
            }

            // Create a custom CameraSelector targeting our specific Wide-Angle Camera ID
            val wideCameraSelector = CameraSelector.Builder()
                .requireLensFacing(CameraSelector.LENS_FACING_BACK)
                .addCameraFilter { cameraInfos ->
                    cameraInfos.filter {
                        androidx.camera.camera2.interop.Camera2CameraInfo.from(it).cameraId == widestCameraId
                    }
                }
                .build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, wideCameraSelector, preview, imageAnalyzer)
            } catch (e: Exception) {
                Log.e(TAG, "Camera Binding Failed (Are you sure ID $widestCameraId is accessible?)", e)
            }

        }, ContextCompat.getMainExecutor(this))
    }
    // FIX 3: Force overwrite cached files so Android doesn't get stuck on broken models
    private fun copyAssetToInternal(fileName: String): String {
        val destFile = File(filesDir, fileName)
        destFile.parentFile?.mkdirs()

        // Force delete old file
        if (destFile.exists()) {
            destFile.delete()
        }

        assets.open(fileName).use { input ->
            FileOutputStream(destFile).use { output -> input.copyTo(output) }
        }

        return destFile.absolutePath
    }

    private fun allPermissionsGranted() = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    override fun onDestroy() {
        super.onDestroy()
        // Safely tear down both C++ engines
        cleanupNcnn()
        inferenceExecutor.shutdown()
    }
}