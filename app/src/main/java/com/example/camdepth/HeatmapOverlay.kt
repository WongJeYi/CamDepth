package com.example.camdepth

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.util.AttributeSet
import android.util.Log
import android.view.View

class HeatmapOverlay @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null, defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    // NPU Output Dimensions
    private val modelWidth = 518
    private val modelHeight = 518
    private val totalPixels = modelWidth * modelHeight

    // PRE-ALLOCATE MEMORY (The secret to 60 FPS)
    private val pixels = IntArray(totalPixels)
    private val bitmap = Bitmap.createBitmap(modelWidth, modelHeight, Bitmap.Config.ARGB_8888)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG) // Smooths out the 518x518 image when scaling up
    private val matrix = Matrix()

    fun updateData(depthMap: FloatArray) {
        if (depthMap == null || depthMap.size != 518 * 518) return

        val min = depthMap.minOrNull() ?: 0f
        val max = depthMap.maxOrNull() ?: 1f
        val range = if (max - min > 0) max - min else 1.0f

        // 1. Colorize the 518x518 square ONLY (Fast: only 268k iterations)
        for (i in depthMap.indices) {
            val n = (depthMap[i] - min) / range
            val r = (n * 255).toInt().coerceIn(0, 255)
            val g = ((1f - Math.abs(n - 0.5f) * 2f) * 255).toInt().coerceIn(0, 255)
            val b = ((1f - n) * 255).toInt().coerceIn(0, 255)
            pixels[i] = (255 shl 24) or (r shl 16) or (g shl 8) or b
        }
        bitmap.setPixels(pixels, 0, 518, 0, 0, 518, 518)

        // 2. Use a Matrix to Rotate and Stretch to 20:9
        // This part happens on the GPU via the View's Canvas
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        matrix.reset()

        // 1. Move the center of the 518x518 bitmap to the origin (0, 0)
        // This makes all subsequent math perfectly symmetrical!
        matrix.postTranslate(-518f / 2f, -518f / 2f)

        // 2. Rotate 90 degrees around the origin
        matrix.postRotate(90f)

        // 3. The Un-Squash (Aspect Ratio Correction)
        // Adjust this to 16f/9f if your camera is set to 16:9
        val aspectRatioCorrection = 4f / 3f
        matrix.postScale(1f, aspectRatioCorrection)

        // Now calculate what our logical dimensions are after the un-squash
        val correctedWidth = 518f
        val correctedHeight = 518f * aspectRatioCorrection

        // 4. Calculate the Center Crop Scale
        val scaleX = width.toFloat() / correctedWidth
        val scaleY = height.toFloat() / correctedHeight

        // Pick the larger scale so it completely fills the screen
        val uniformScale = Math.max(scaleX, scaleY)
        matrix.postScale(uniformScale, uniformScale)

        // 5. Move the perfectly scaled/rotated image from (0,0) exactly to the center of your View
        matrix.postTranslate(width.toFloat() / 2f, height.toFloat() / 2f)

        // 6. Draw!
        canvas.drawBitmap(bitmap, matrix, paint)
    }
}