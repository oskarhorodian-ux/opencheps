package com.letitchessify.offline

import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Port of Tier 2 (_find_quad_color, _find_quad_color_rect) and Tier 3
 * (_find_quad_edges) board-region detectors, plus _quad_sanity_score,
 * from chessboard_grid_segmentation.py.
 */
object QuadDetectors {

    /**
     * Direct port of _order_corners() from chessboard_grid_segmentation.py --
     * NOTE this is a DIFFERENT algorithm than classical_cv.py's order_corners
     * (CornerOrdering.orderCorners), despite the similar name/purpose. This
     * one uses the sum/diff trick: TL=min(x+y), BR=max(x+y), TR=min(y-x),
     * BL=max(y-x). The two functions usually agree for simple axis-aligned
     * quads but can diverge for more perspective-skewed ones -- exactly the
     * harder cases Tier 2/3 exist to handle -- so using the wrong one here
     * was a real, if subtle, bug. This is used ONLY by findQuadColor/
     * findQuadColorRect/findQuadEdges below, matching which Python function
     * each of THEIR sources actually calls.
     */
    private fun orderCornersSumDiff(pts: List<Point>): List<Point> {
        val sums = pts.map { it.x + it.y }
        val diffs = pts.map { it.y - it.x }
        val tl = pts[sums.indices.minByOrNull { sums[it] }!!]
        val br = pts[sums.indices.maxByOrNull { sums[it] }!!]
        val tr = pts[diffs.indices.minByOrNull { diffs[it] }!!]
        val bl = pts[diffs.indices.maxByOrNull { diffs[it] }!!]
        return listOf(tl, tr, br, bl)
    }

    /** Mirrors _order_corners -- identical logic to CornerOrdering.orderCorners, reused here. */
    private fun orderCorners(pts: List<Point>): List<Point> = orderCornersSumDiff(pts)

    /**
     * Tier-2 fallback: find the board via color/saturation, not lines.
     * Thresholds only saturated squares (isolated blobs, no closing
     * needed), takes convex hull, approximates to a quad.
     */
    fun findQuadColor(img: Mat): List<Point>? {
        val hsv = Mat()
        Imgproc.cvtColor(img, hsv, Imgproc.COLOR_BGR2HSV)
        val channels = ArrayList<Mat>(3)
        org.opencv.core.Core.split(hsv, channels)
        val s = channels[1]; val v = channels[2]

        val mask = Mat(img.size(), org.opencv.core.CvType.CV_8UC1, Scalar(0.0))
        val sMask = Mat(); val vMask = Mat()
        Imgproc.threshold(s, sMask, 30.0, 255.0, Imgproc.THRESH_BINARY)
        Imgproc.threshold(v, vMask, 60.0, 255.0, Imgproc.THRESH_BINARY)
        org.opencv.core.Core.bitwise_and(sMask, vMask, mask)
        Imgproc.medianBlur(mask, mask, 5)

        val contours = mutableListOf<MatOfPoint>()
        Imgproc.findContours(mask, contours, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        if (contours.isEmpty()) return null

        val imgArea = img.rows() * img.cols()
        val largest = contours.maxByOrNull { Imgproc.contourArea(it) } ?: return null
        if (Imgproc.contourArea(largest) < 0.1 * imgArea) return null

        val hullIdx = MatOfInt()
        Imgproc.convexHull(largest, hullIdx)
        val hullPoints = hullIdx.toArray().map { largest.toArray()[it] }
        val hullMat = MatOfPoint(*hullPoints.toTypedArray())
        val hull2f = MatOfPoint2f(*hullPoints.toTypedArray())

        val peri = Imgproc.arcLength(hull2f, true)
        for (epsFrac in listOf(0.01, 0.02, 0.03, 0.05, 0.08)) {
            val approx = MatOfPoint2f()
            Imgproc.approxPolyDP(hull2f, approx, epsFrac * peri, true)
            if (approx.toArray().size == 4) {
                return orderCorners(approx.toArray().toList())
            }
        }

        val rect = Imgproc.minAreaRect(hull2f)
        val boxPts = arrayOfNulls<Point>(4)
        rect.points(boxPts)
        return orderCorners(boxPts.filterNotNull())
    }

    /**
     * Variant of findQuadColor for axis-aligned boards: minAreaRect over
     * the hull instead of approxPolyDP, more robust to small gaps at a
     * corner square.
     */
    fun findQuadColorRect(img: Mat): List<Point>? {
        val hsv = Mat()
        Imgproc.cvtColor(img, hsv, Imgproc.COLOR_BGR2HSV)
        val channels = ArrayList<Mat>(3)
        org.opencv.core.Core.split(hsv, channels)
        val s = channels[1]; val v = channels[2]

        val sMask = Mat(); val vMask = Mat(); val mask = Mat()
        Imgproc.threshold(s, sMask, 30.0, 255.0, Imgproc.THRESH_BINARY)
        Imgproc.threshold(v, vMask, 60.0, 255.0, Imgproc.THRESH_BINARY)
        org.opencv.core.Core.bitwise_and(sMask, vMask, mask)
        Imgproc.medianBlur(mask, mask, 5)

        val contours = mutableListOf<MatOfPoint>()
        Imgproc.findContours(mask, contours, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        if (contours.isEmpty()) return null

        val imgArea = img.rows() * img.cols()
        val largest = contours.maxByOrNull { Imgproc.contourArea(it) } ?: return null
        if (Imgproc.contourArea(largest) < 0.1 * imgArea) return null

        val largest2f = MatOfPoint2f(*largest.toArray())
        val rect = Imgproc.minAreaRect(largest2f)
        val boxPts = arrayOfNulls<Point>(4)
        rect.points(boxPts)
        return orderCorners(boxPts.filterNotNull())
    }

    /** Tier-3 fallback: largest convex 4-point contour in the Canny edge map. */
    fun findQuadEdges(img: Mat): List<Point>? {
        val gray = Mat()
        Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)
        Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)
        val edges = Mat()
        Imgproc.Canny(gray, edges, 40.0, 120.0)
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
        Imgproc.dilate(edges, edges, kernel, Point(-1.0, -1.0), 2)

        val contours = mutableListOf<MatOfPoint>()
        Imgproc.findContours(edges, contours, Mat(), Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)

        val imgArea = img.rows() * img.cols()
        var best: List<Point>? = null
        var bestArea = -1.0
        for (c in contours) {
            val c2f = MatOfPoint2f(*c.toArray())
            val peri = Imgproc.arcLength(c2f, true)
            val approx = MatOfPoint2f()
            Imgproc.approxPolyDP(c2f, approx, 0.02 * peri, true)
            val approxArr = approx.toArray()
            if (approxArr.size == 4) {
                val approxMat = MatOfPoint(*approxArr.map { Point(it.x, it.y) }.toTypedArray())
                if (Imgproc.isContourConvex(approxMat)) {
                    val area = Imgproc.contourArea(approx)
                    if (area >= 0.05 * imgArea && area > bestArea) {
                        bestArea = area
                        best = approxArr.toList()
                    }
                }
            }
        }
        return best?.let { orderCorners(it) }
    }

    data class SanityResult(val score: Double, val isBorderHug: Boolean)

    /**
     * Rewards large, roughly-square quads; flags ones hugging the outer
     * image frame on 2+ sides (likely grabbed a UI frame, not the board).
     */
    fun quadSanityScore(quad: List<Point>, imgRows: Int, imgCols: Int): SanityResult {
        val h = imgRows; val w = imgCols
        val quadMat = MatOfPoint2f(*quad.toTypedArray())
        val area = Imgproc.contourArea(quadMat)
        if (area < 0.1 * h * w) return SanityResult(-1.0, true)

        val (tl, tr, br, bl) = listOf(quad[0], quad[1], quad[2], quad[3])
        fun dist(a: Point, b: Point) = sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y))
        val avgHoriz = (dist(tr, tl) + dist(br, bl)) / 2
        val avgVert = (dist(bl, tl) + dist(br, tr)) / 2
        if (avgVert == 0.0) return SanityResult(-1.0, true)
        val aspectPenalty = abs(avgHoriz / avgVert - 1.0)
        var score = area * maxOf(0.0, 1.0 - aspectPenalty)

        val tol = 0.01 * minOf(h, w)
        val xs = quad.map { it.x }; val ys = quad.map { it.y }
        var touches = 0
        if (xs.min() < tol) touches++
        if (xs.max() > w - tol) touches++
        if (ys.min() < tol) touches++
        if (ys.max() > h - tol) touches++
        val isBorderHug = touches >= 2
        if (isBorderHug) score *= 0.15
        return SanityResult(score, isBorderHug)
    }

    private operator fun <T> List<T>.component4(): T = this[3]
}
