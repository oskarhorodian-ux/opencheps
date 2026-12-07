package com.letitchessify.offline

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import org.opencv.android.OpenCVLoader
import kotlin.math.max
import kotlin.math.min

/**
 * Digital screenshot recognizer ported from Let-It-Chessify's offline Android pipeline.
 * It detects a 9x9 grid, classifies all 64 squares with the synthetic ONNX model,
 * and emits a FEN without requiring the starting position.
 */
class DigitalBoardRecognizer(context: android.content.Context) {
    data class Result(
        val fen: String,
        val left: Int,
        val top: Int,
        val side: Int,
        val confidence: Double,
        val tier: String
    )

    private val classifier: Classifier

    init {
        check(OpenCVLoader.initLocal()) { "Не удалось загрузить OpenCV" }
        classifier = Classifier(context.applicationContext)
    }

    fun recognize(bitmap: Bitmap, userIsBlack: Boolean): Result? {
        val rgba = Mat()
        val bgr = Mat()
        try {
            Utils.bitmapToMat(bitmap, rgba)
            Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)

            val detected = ChessboardGridDetector.findBoardGridRobust(bgr) ?: return null
            val grid = detected.grid
            if (grid.size != 9 || grid.any { it.size != 9 }) return null

            val crops = ChessboardGridDetector.sliceSquares(bgr, grid, 96)
            val inputs = mutableMapOf<Int, Mat>()
            try {
                for (row in 0 until 8) {
                    for (file in 0 until 8) {
                        val imageRow = row
                        val imageFile = file
                        val rank = if (userIsBlack) imageRow else 7 - imageRow
                        val fenFile = if (userIsBlack) 7 - imageFile else imageFile
                        val squareIndex = rank * 8 + fenFile
                        val crop = crops[Pair(imageRow, imageFile)] ?: continue
                        val pre = Preprocessing.preprocessSyntheticCrop(crop, fenFile, rank)
                        val resized = Preprocessing.resizeToModelInput(pre, 64)
                        inputs[squareIndex] = resized
                        pre.release()
                    }
                }

                val classified = classifier.classifyBatch(inputs, isPhysical = false)
                val labels = mutableMapOf<Int, String>()
                var confidenceSum = 0.0
                var count = 0
                var whiteKings = 0
                var blackKings = 0
                for (square in 0..63) {
                    val result = classified[square] ?: continue
                    labels[square] = result.label
                    confidenceSum += result.confidence.toDouble()
                    count++
                    if (result.label == "wK") whiteKings++
                    if (result.label == "bK") blackKings++
                }
                if (count != 64 || whiteKings != 1 || blackKings != 1) return null
                val confidence = confidenceSum / count
                if (confidence < 0.38) return null

                val fen = ChessFen.labelsToFen(labels, "w").first
                val placement = fen.substringBefore(' ')
                if (placement.split('/').size != 8) return null

                var minX = Float.MAX_VALUE
                var minY = Float.MAX_VALUE
                var maxX = 0f
                var maxY = 0f
                for (r in 0..8) for (f in 0..8) {
                    val p = grid[r][f]
                    minX = min(minX, p.x)
                    minY = min(minY, p.y)
                    maxX = max(maxX, p.x)
                    maxY = max(maxY, p.y)
                }
                val left = minX.toInt().coerceAtLeast(0)
                val top = minY.toInt().coerceAtLeast(0)
                val side = max(maxX - minX, maxY - minY).toInt().coerceAtLeast(1)
                return Result(fen, left, top, side, confidence, detected.tierName)
            } finally {
                inputs.values.forEach { it.release() }
                crops.values.forEach { it.release() }
            }
        } finally {
            rgba.release()
            bgr.release()
        }
    }
}
