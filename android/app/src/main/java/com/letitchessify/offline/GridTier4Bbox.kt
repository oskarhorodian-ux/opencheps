package com.letitchessify.offline

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Tier 4 (_find_board_bbox_axis_aligned, _find_grid_via_bbox) from
 * chessboard_grid_segmentation.py: axis-aligned bounding box from row/
 * column mean brightness profiles. Last resort before Tier 5 -- assumes
 * no perspective skew, works from very low internal contrast since it
 * only needs the outer silhouette against a plain background.
 */
object GridTier4Bbox {

    /** Global min-max contrast stretch (deliberately not CLAHE -- see Python docstring). */
    fun contrastStretch(gray: Mat): Mat {
        val minMax = org.opencv.core.Core.minMaxLoc(gray)
        val mn = minMax.minVal; val mx = minMax.maxVal
        if (mx <= mn) return gray.clone()
        val out = Mat()
        gray.convertTo(out, CvType.CV_8U, 255.0 / (mx - mn), -mn * 255.0 / (mx - mn))
        return out
    }

    /**
     * Refines a coarse threshold-crossing index by finding the steepest
     * gradient within a small search window (robust to soft drop-shadow
     * fades past the true edge).
     */
    private fun refineBboxEdge(profile: DoubleArray, coarseIdx: Int, direction: Int, search: Int = 15): Int {
        val lo = max(0, coarseIdx - search)
        val hi = min(profile.size - 1, coarseIdx + search)
        val seg = profile.sliceArray(lo..hi)
        if (seg.size < 2) return coarseIdx
        var maxGrad = -Double.MAX_VALUE; var k = 0
        for (i in 0 until seg.size - 1) {
            val grad = (seg[i + 1] - seg[i]) * direction
            if (grad > maxGrad) { maxGrad = grad; k = i }
        }
        return lo + k + 1
    }

    data class Bbox(val x0: Int, val y0: Int, val x1: Int, val y1: Int)

    /**
     * Direct port of _find_board_bbox_axis_aligned. Throws (returns null
     * via caller's try/catch) if no plausible edge found.
     */
    fun findBoardBboxAxisAligned(grayStretched: Mat): Bbox? {
        val h = grayStretched.rows(); val w = grayStretched.cols()

        // Read the entire Mat in ONE JNI call instead of one per pixel --
        // grayStretched.get(y, x, buf) inside a nested w*h loop was doing
        // up to a million+ individual JNI crossings on a large photo,
        // which is the likely dominant cause of multi-second/minute-long
        // detection times on-device (this cost doesn't show up in Python/
        // numpy, where column means are a single vectorized C call).
        val flat = ByteArray(h * w)
        grayStretched.get(0, 0, flat)

        val colMean = DoubleArray(w)
        for (x in 0 until w) {
            var sum = 0.0
            for (y in 0 until h) { sum += (flat[y * w + x].toInt() and 0xFF) }
            colMean[x] = sum / h
        }

        val quarterLo = w / 4; val quarterHi = 3 * w / 4
        val plateauVals = colMean.sliceArray(quarterLo until quarterHi).sorted()
        if (plateauVals.isEmpty()) return null
        // FIXED: np.median averages the two middle elements for an
        // even-length array; taking sorted[size/2] alone (the upper-middle
        // element) isn't a true median for even N -- minor in magnitude for
        // a smooth brightness distribution, but a real, avoidable divergence.
        val mid = plateauVals.size / 2
        val plateau = if (plateauVals.size % 2 == 0) {
            (plateauVals[mid - 1] + plateauVals[mid]) / 2.0
        } else {
            plateauVals[mid]
        }
        val half = (255 + plateau) / 2

        val colsBelow = (0 until w).filter { colMean[it] < half }
        if (colsBelow.isEmpty()) return null
        val x0Coarse = colsBelow.min()
        val x1Coarse = colsBelow.max() + 1
        val x0 = refineBboxEdge(colMean, x0Coarse, -1)
        val x1 = refineBboxEdge(colMean, x1Coarse, 1)
        val size = x1 - x0

        // top edge from a strip on the right side, away from corner chrome
        val stripX0 = max(0, w - 100); val stripX1 = max(stripX0 + 1, w - 20)
        val rowMeanTop = DoubleArray(h / 3)
        val stripBuf = ByteArray(stripX1 - stripX0)
        for (y in 0 until h / 3) {
            grayStretched.get(y, stripX0, stripBuf)
            var sum = 0.0
            for (b in stripBuf) sum += (b.toInt() and 0xFF)
            rowMeanTop[y] = sum / stripBuf.size
        }
        val rowsBelow = (0 until h / 3).filter { rowMeanTop[it] < half }
        if (rowsBelow.isEmpty()) return null
        val y0 = rowsBelow.min()
        val y1 = y0 + size

        return Bbox(x0, y0, x1, y1)
    }

    data class Tier4Result(
        val score: Double,
        val grid: Array<Array<ChessboardGridDetector.GridPoint>>,
        val alignment: Double
    )

    /**
     * Runs the Tier-4 detector + a conservative aspect-ratio validity
     * check (this method has no internal cross-check like Tiers 1-3 do).
     */
    fun findGridViaBbox(img: Mat, n: Int = 9): Tier4Result? {
        val gray = Mat()
        Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)
        val stretched = contrastStretch(gray)
        val bbox = try { findBoardBboxAxisAligned(stretched) } catch (e: Exception) { null } ?: return null

        val h = img.rows(); val w = img.cols()
        val bw = bbox.x1 - bbox.x0; val bh = bbox.y1 - bbox.y0
        if (bw <= 0 || bh <= 0) return null
        if (bw < 0.15 * w || bh < 0.15 * h) return null
        val aspectPenalty = abs(bw.toDouble() / bh - 1.0)
        if (aspectPenalty > 0.15) return null
        if (bbox.x0 < 0 || bbox.y0 < 0 || bbox.x1 > w || bbox.y1 > h) return null

        val quad = listOf(
            CornerOrdering.Point(bbox.x0.toFloat(), bbox.y0.toFloat()),
            CornerOrdering.Point(bbox.x1.toFloat(), bbox.y0.toFloat()),
            CornerOrdering.Point(bbox.x1.toFloat(), bbox.y1.toFloat()),
            CornerOrdering.Point(bbox.x0.toFloat(), bbox.y1.toFloat())
        )
        val grid = ChessboardGridDetector.gridFromCorners(quad, n)
        val align = GridRefinement.gridAlignmentScore(img, grid)
        val score = (bw * bh) * max(0.0, 1.0 - aspectPenalty)
        return Tier4Result(score, grid, align)
    }
}
