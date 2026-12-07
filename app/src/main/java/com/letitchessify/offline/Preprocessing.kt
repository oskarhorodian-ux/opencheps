package com.letitchessify.offline

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Direct Kotlin port of backend/detection/preprocessing.py.
 *
 * CRITICAL (kept from the Python docstring): synthetic and physical models
 * were trained on DIFFERENT preprocessing recipes. Do not merge or
 * "simplify" these two paths -- that was a real accuracy bug before.
 *
 * Requires OpenCV Android:
 *   repositories { maven { url 'https://jitpack.io' } }  // or Sdk Manager's OpenCV package
 *   dependencies { implementation 'org.opencv:opencv-android:4.9.0' }
 * and OpenCVLoader.initDebug() (or initLocal()) called once at app startup.
 *
 * All Mats in these functions are 8-bit single or 3-channel (CV_8UC1 /
 * CV_8UC3), matching numpy uint8 arrays on the Python side.
 */
object Preprocessing {

    // Shared constants -- exact same values as preprocessing.py
    private const val LIGHT_SQUARE_COLOR = 200.0
    private const val DARK_SQUARE_COLOR = 100.0
    private const val CLAHE_CLIP_LIMIT = 2.0
    private val CLAHE_TILE_GRID = Size(4.0, 4.0)

    /**
     * Direct port of preprocess_synthetic_crop(crop_img, file_idx, rank_idx).
     *
     * @param cropBgr OpenCV Mat (BGR, any size) -- the per-cell warped crop.
     *                Android/OpenCV convention is BGR, not RGB; the Python
     *                side used PIL (RGB), so the grayscale conversion code
     *                below uses COLOR_BGR2GRAY instead of COLOR_RGB2GRAY --
     *                the numeric result is identical either way since
     *                grayscale conversion doesn't depend on channel order
     *                for equal-weighted... actually it DOES for the standard
     *                luma weights, so make sure whatever decodes your image
     *                (BitmapFactory -> Mat) is fed in as BGR here, matching
     *                Utils.bitmapToMat's default output order.
     * @param fileIdx 0-7 (a-h)
     * @param rankIdx 0-7 (rank_idx=0 means rank "1")
     * @return single-channel (CV_8UC1) grayscale Mat, same size as input
     */
    fun preprocessSyntheticCrop(cropBgr: Mat, fileIdx: Int, rankIdx: Int): Mat {
        // python-chess convention: light square when (file + rank) % 2 == 1
        val isLight = (fileIdx + rankIdx) % 2 == 1
        val targetBg = if (isLight) LIGHT_SQUARE_COLOR else DARK_SQUARE_COLOR

        // Step 1 -- grayscale FIRST
        val gray = Mat()
        Imgproc.cvtColor(cropBgr, gray, Imgproc.COLOR_BGR2GRAY)
        val grayF = Mat()
        gray.convertTo(grayF, CvType.CV_32F)

        // Step 2 -- background normalize using 4x4 corner patches
        val h = grayF.rows()
        val w = grayF.cols()
        val patchSize = 4
        val corners = mutableListOf<Double>()
        fun collectPatch(y0: Int, x0: Int) {
            for (y in y0 until (y0 + patchSize).coerceAtMost(h)) {
                for (x in x0 until (x0 + patchSize).coerceAtMost(w)) {
                    corners.add(grayF.get(y, x)[0])
                }
            }
        }
        collectPatch(0, 0)
        collectPatch(0, (w - patchSize).coerceAtLeast(0))
        collectPatch((h - patchSize).coerceAtLeast(0), 0)
        collectPatch((h - patchSize).coerceAtLeast(0), (w - patchSize).coerceAtLeast(0))
        val cornerMean = corners.average()
        val shift = targetBg - cornerMean

        Core.add(grayF, org.opencv.core.Scalar(shift), grayF)
        Core.min(grayF, org.opencv.core.Scalar(255.0), grayF)
        Core.max(grayF, org.opencv.core.Scalar(0.0), grayF)

        val gray8 = Mat()
        grayF.convertTo(gray8, CvType.CV_8U)

        // Step 3 -- CLAHE directly on the grayscale array
        val clahe = Imgproc.createCLAHE(CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID)
        val result = Mat()
        clahe.apply(gray8, result)

        gray.release(); grayF.release(); gray8.release()
        return result // CV_8UC1
    }

    /**
     * Direct port of preprocess_physical_crop(crop_img).
     *
     * @param cropBgr OpenCV Mat (BGR, any size) -- tight piece bbox crop
     *                (no padding -- see main.py's PIECE_CROP_PADDING = 0).
     * @return single-channel (CV_8UC1) grayscale Mat, same size as input
     */
    fun preprocessPhysicalCrop(cropBgr: Mat): Mat {
        // Step 1 -- ensure 3-channel, convert to HSV
        val hsv = Mat()
        Imgproc.cvtColor(cropBgr, hsv, Imgproc.COLOR_BGR2HSV)

        // Step 2 -- CLAHE on V channel only (channel index 2 in HSV)
        val channels = ArrayList<Mat>(3)
        Core.split(hsv, channels)
        val clahe = Imgproc.createCLAHE(CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID)
        val vClahe = Mat()
        clahe.apply(channels[2], vClahe)
        channels[2] = vClahe
        Core.merge(channels, hsv)

        // Step 3 -- back to BGR, THEN grayscale (order matters -- matches training)
        val bgr = Mat()
        Imgproc.cvtColor(hsv, bgr, Imgproc.COLOR_HSV2BGR)
        val gray = Mat()
        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)

        hsv.release(); bgr.release(); vClahe.release()
        channels.forEach { it.release() }
        return gray // CV_8UC1
    }

    /**
     * Direct port of resize_to_model_input(img, size=64).
     * Python used PIL's LANCZOS; OpenCV's closest equivalent is INTER_LANCZOS4.
     */
    fun resizeToModelInput(img: Mat, size: Int = 64): Mat {
        val resized = Mat()
        Imgproc.resize(img, resized, Size(size.toDouble(), size.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        return resized
    }
}
