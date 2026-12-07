package com.letitchessify.offline

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sqrt

/**
 * Port of the quad refinement + scoring machinery from
 * chessboard_grid_segmentation.py: _grid_alignment_score,
 * _trim_uniform_frame, _refine_quad_via_edge_peaks, _edge_undershoot_penalty,
 * and _find_grid_via_quad (the Tier 2/3 orchestrator).
 *
 * NOT ported (matching the Python file's own default behavior): the
 * module defines _refine_grid_tilt and _expand_edges_if_undershooting,
 * but explicitly leaves both DISABLED in find_board_grid_robust's default
 * path (see that function's own comment: "deliberately NOT applied here
 * by default... shipping it by default risked silently perturbing every
 * other Tier-1 image"). Omitting them here doesn't reduce parity with the
 * Python pipeline's actual default behavior.
 */
object GridRefinement {

    // Helper: sample a small averaged patch's mean brightness at pixel (cx,cy)
    private fun patchMean(img: Mat, cx: Int, cy: Int, patchHalf: Int): Double? {
        val y0 = max(0, cy - patchHalf); val y1 = min(img.rows(), cy + patchHalf + 1)
        val x0 = max(0, cx - patchHalf); val x1 = min(img.cols(), cx + patchHalf + 1)
        if (y1 <= y0 || x1 <= x0) return null
        val roi = Mat(img, org.opencv.core.Rect(x0, y0, x1 - x0, y1 - y0))
        val mean = org.opencv.core.Core.mean(roi)
        // FIXED: mean.val (Scalar) is ALWAYS a 4-element array in OpenCV's
        // Java bindings regardless of the Mat's actual channel count -- for
        // a 3-channel BGR image, mean.val = [meanB, meanG, meanR, 0], with
        // that trailing 0 not representing a real 4th channel. Dividing by
        // mean.val.size (always 4) instead of the real channel count
        // introduced a systematic (sum/4) instead of the correct (sum/3),
        // matching numpy's flat .mean() over all pixels+channels together
        // (mathematically equivalent to averaging the per-channel means,
        // but only when divided by the REAL channel count). This silently
        // biased every brightness patch sampled throughout trimUniformFrame
        // and edgeUndershootPenalty by a constant ~25% factor, which
        // squares in the variance comparisons those functions make against
        // both an adaptive threshold AND a fixed absolute floor -- exactly
        // the kind of subtle numeric bug that would make Tier 2/3 behave
        // differently on real photos without ever throwing an error.
        val channels = roi.channels()
        return (0 until channels).sumOf { mean.`val`[it] } / channels
    }

    private fun variance(vals: List<Double>): Double {
        if (vals.size < 2) return 0.0
        val m = vals.average()
        return vals.sumOf { (it - m) * (it - m) } / vals.size
    }

    private fun norm(p: Point): Double = sqrt(p.x * p.x + p.y * p.y)
    private operator fun Point.minus(o: Point) = Point(x - o.x, y - o.y)
    private operator fun Point.plus(o: Point) = Point(x + o.x, y + o.y)
    private operator fun Point.times(s: Double) = Point(x * s, y * s)
    private fun unit(p: Point): Point { val n = norm(p) + 1e-6; return Point(p.x / n, p.y / n) }

    /**
     * Post-hoc validity check, used only as a same-strategy tie-breaker
     * (see Python docstring caveat -- can be fooled by piece artwork on
     * low-contrast boards, so it's never a cross-strategy arbiter).
     */
    fun gridAlignmentScore(img: Mat, grid: Array<Array<ChessboardGridDetector.GridPoint>>, size: Int = 400): Double {
        val tl = grid[0][0]; val tr = grid[0][8]; val br = grid[8][8]; val bl = grid[8][0]
        val src = MatOfPoint2f(
            Point(tl.x.toDouble(), tl.y.toDouble()), Point(tr.x.toDouble(), tr.y.toDouble()),
            Point(br.x.toDouble(), br.y.toDouble()), Point(bl.x.toDouble(), bl.y.toDouble())
        )
        val dst = MatOfPoint2f(
            Point(0.0, 0.0), Point((size - 1).toDouble(), 0.0),
            Point((size - 1).toDouble(), (size - 1).toDouble()), Point(0.0, (size - 1).toDouble())
        )
        val m = try { Imgproc.getPerspectiveTransform(src, dst) } catch (e: Exception) { return -1.0 }
        val warped = Mat()
        Imgproc.warpPerspective(img, warped, m, Size(size.toDouble(), size.toDouble()))
        val gray = Mat()
        Imgproc.cvtColor(warped, gray, Imgproc.COLOR_BGR2GRAY)
        val grayF = Mat(); gray.convertTo(grayF, CvType.CV_32F)
        val gx = Mat(); val gy = Mat()
        Imgproc.Sobel(grayF, gx, CvType.CV_32F, 1, 0, 3)
        Imgproc.Sobel(grayF, gy, CvType.CV_32F, 0, 1, 3)
        val mag = Mat()
        org.opencv.core.Core.magnitude(gx, gy, mag)

        val sq = size / 8.0
        val band = max(2, (size * 0.01).toInt())
        var onGrid = 0.0
        var total = 0.0
        // Sum full mag for total
        val fullSum = org.opencv.core.Core.sumElems(mag).`val`[0]
        total = fullSum
        for (i in 1 until 8) {
            val c = round(i * sq).toInt()
            val lo = max(0, c - band); val hi = min(size, c + band)
            if (hi <= lo) continue
            val hBand = Mat(mag, org.opencv.core.Rect(0, lo, size, hi - lo))
            onGrid += org.opencv.core.Core.sumElems(hBand).`val`[0]
            val vBand = Mat(mag, org.opencv.core.Rect(lo, 0, hi - lo, size))
            onGrid += org.opencv.core.Core.sumElems(vBand).`val`[0]
        }
        return onGrid / (total + 1e-6)
    }

    /**
     * Trims inward on any of the 4 edges whose outer ring shows no genuine
     * cross-cell color alternation (i.e. it's a decorative frame, not real
     * checkered squares), using an adaptive threshold based on this
     * board's own interior variance.
     */
    fun trimUniformFrame(
        img: Mat, cornersIn: List<Point>, n: Int = 9, maxTrimSteps: Int = 6,
        thresholdFrac: Double = 0.04, minThreshold: Double = 20.0
    ): List<Point> {
        var corners = cornersIn.toMutableList() // [tl, tr, br, bl]

        fun sampleRingVariance(quad: List<Point>, edge: String, offsetPx: Double = 5.0, patchHalf: Int = 3): Double {
            val (tl, tr, br, bl) = quad
            val (p0, p1, inwardRaw) = when (edge) {
                "top" -> Triple(tl, tr, bl - tl)
                "bottom" -> Triple(bl, br, tl - bl)
                "left" -> Triple(tl, bl, tr - tl)
                else -> Triple(tr, br, tl - tr)
            }
            val inward = unit(inwardRaw)
            val means = mutableListOf<Double>()
            for (i in 0 until n - 1) {
                val base = p0 + (p1 - p0) * ((i + 0.5) / (n - 1)) + inward * offsetPx
                patchMean(img, round(base.x).toInt(), round(base.y).toInt(), patchHalf)?.let { means.add(it) }
            }
            return variance(means)
        }

        fun sampleMidVariance(quad: List<Point>, axis: String, patchHalf: Int = 3): Double {
            val (tl, tr, br, bl) = quad
            val (p0, p1) = if (axis == "row") Pair(tl + (bl - tl) * 0.5, tr + (br - tr) * 0.5)
                            else Pair(tl + (tr - tl) * 0.5, bl + (br - bl) * 0.5)
            val means = mutableListOf<Double>()
            for (i in 0 until n - 1) {
                val base = p0 + (p1 - p0) * ((i + 0.5) / (n - 1))
                patchMean(img, round(base.x).toInt(), round(base.y).toInt(), patchHalf)?.let { means.add(it) }
            }
            return variance(means)
        }

        val rowRef = sampleMidVariance(corners, "row")
        val colRef = sampleMidVariance(corners, "col")
        val rowThreshold = max(minThreshold, rowRef * thresholdFrac)
        val colThreshold = max(minThreshold, colRef * thresholdFrac)

        val stepFrac = 1.0 / (n * 4)
        for (edge in listOf("top", "bottom", "left", "right")) {
            val threshold = if (edge == "top" || edge == "bottom") rowThreshold else colThreshold
            for (step in 0 until maxTrimSteps) {
                if (sampleRingVariance(corners, edge) >= threshold) break // matches Python's break -- stop trimming this edge
                val (tl, tr, br, bl) = corners
                corners = when (edge) {
                    "top" -> mutableListOf(tl + (bl - tl) * stepFrac, tr + (br - tr) * stepFrac, br, bl)
                    "bottom" -> mutableListOf(tl, tr, br + (tr - br) * stepFrac, bl + (tl - bl) * stepFrac)
                    "left" -> mutableListOf(tl + (tr - tl) * stepFrac, tr, br, bl + (br - bl) * stepFrac)
                    else -> mutableListOf(tl, tr + (tl - tr) * stepFrac, br + (bl - br) * stepFrac, bl)
                }
            }
        }
        return corners
    }

    /**
     * Fix note: this repeat{return@repeat} bug pattern (Kotlin's return@repeat
     * only skips the current iteration, not a real break) has now been found
     * and fixed twice in this codebase (here and in ChessboardGridDetector's
     * autocropBorders) -- worth a final grep for any other instances before
     * considering this class of bug fully swept.
     */

    /**
     * Precision refinement: finds the strongest Canny edge-density peak
     * near each of the 9 assumed grid line positions per axis, fits a
     * single linear regression (uniform spacing) through the valid peaks.
     * Falls back to the input quad unchanged if geometry is too degenerate.
     */
    fun refineQuadViaEdgePeaks(img: Mat, quad: List<Point>, n: Int = 9, searchRadius: Int = 15): List<Point> {
        val h = img.rows(); val w = img.cols()
        val gray = Mat(); Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)
        val edges = Mat(); Imgproc.Canny(gray, edges, 50.0, 150.0)

        val (tl, tr, br, bl) = quad
        val xLo = max(0.0, min(tl.x, bl.x) + 10).toInt()
        val xHi = min(w.toDouble(), max(tr.x, br.x) - 10).toInt()
        val yLo = max(0.0, min(tl.y, tr.y) + 10).toInt()
        val yHi = min(h.toDouble(), max(bl.y, br.y) - 10).toInt()
        if (xHi <= xLo || yHi <= yLo) return quad

        // row_density: sum of edges columns [xLo,xHi) per row, over full height
        val rowDensity = DoubleArray(h)
        val colDensity = DoubleArray(w)
        val rowBuf = ByteArray(xHi - xLo)
        for (y in 0 until h) {
            edges.get(y, xLo, rowBuf)
            var s = 0.0
            for (b in rowBuf) if (b.toInt() != 0) s += 255.0
            rowDensity[y] = s
        }
        // Same fix as GridTier4Bbox: read the needed [yLo,yHi) x [0,w) region
        // in ONE JNI call instead of one call per pixel (was up to
        // w*(yHi-yLo) individual crossings -- easily hundreds of thousands
        // on a real photo, and this function runs per quad-detector
        // candidate in Tiers 2/3, so the cost compounds across the fallback
        // cascade on top of Tier 1's own cost).
        val regionRows = yHi - yLo
        val flat = ByteArray(regionRows * w)
        edges.get(yLo, 0, flat)

        for (x in 0 until w) {
            var s = 0.0
            for (yi in 0 until regionRows) {
                if (flat[yi * w + x].toInt() != 0) s += 255.0
            }
            colDensity[x] = s
        }

        fun refineAxis(density: DoubleArray, positions: List<Double>): Pair<Double, Double>? {
            val peaks = mutableListOf<Int>()
            val validIdx = mutableListOf<Int>()
            val peakDensities = mutableListOf<Double>()
            for ((j, ref) in positions.withIndex()) {
                val lo = max(0, (ref - searchRadius).toInt())
                val hi = min(density.size, (ref + searchRadius).toInt())
                if (hi <= lo) continue
                var maxV = -1.0; var maxIdx = lo
                for (k in lo until hi) if (density[k] > maxV) { maxV = density[k]; maxIdx = k }
                if (maxV <= 0.0) continue
                peaks.add(maxIdx); validIdx.add(j); peakDensities.add(maxV)
            }
            if (peaks.size < 2) return null
            val maxDensity = peakDensities.max()
            val keep = validIdx.indices.filter { peakDensities[it] >= maxDensity * 0.05 }
            if (keep.size < 2) return null
            val idxF = keep.map { validIdx[it].toDouble() }
            val peaksF = keep.map { peaks[it].toDouble() }
            val kMean = idxF.average(); val pMean = peaksF.average()
            var num = 0.0; var den = 0.0
            for (i in idxF.indices) { num += (idxF[i] - kMean) * (peaksF[i] - pMean); den += (idxF[i] - kMean) * (idxF[i] - kMean) }
            val slope = if (den != 0.0) num / den else 0.0
            val intercept = pMean - slope * kMean
            return Pair(intercept, slope)
        }

        val grid = ChessboardGridDetector.gridFromCorners(quad.map { CornerOrdering.Point(it.x.toFloat(), it.y.toFloat()) }, n)
        val rowPositions = (0 until n).map { grid[it][n / 2].y.toDouble() }
        val colPositions = (0 until n).map { grid[n / 2][it].x.toDouble() }

        val rowFit = refineAxis(rowDensity, rowPositions) ?: return quad
        val colFit = refineAxis(colDensity, colPositions) ?: return quad

        val (row0, rowStep) = rowFit
        val (col0, colStep) = colFit
        val rowLast = row0 + (n - 1) * rowStep
        val colLast = col0 + (n - 1) * colStep

        return listOf(Point(col0, row0), Point(colLast, row0), Point(colLast, rowLast), Point(col0, rowLast))
    }

    /**
     * Checks for real board content just OUTSIDE each of the 4 candidate
     * edges -- a correct boundary should have plain background there; an
     * undershot one (stopped at an internal line) still shows content.
     * Returns fraction in [0,1] across the 4 edges.
     */
    fun edgeUndershootPenalty(img: Mat, quad: List<Point>, n: Int = 9, outwardPx: Double = 12.0, patchHalf: Int = 10): Double {
        val (tl, tr, br, bl) = quad

        fun sampleVarianceAt(p0: Point, p1: Point, direction: Point, offset: Double): Double {
            val means = mutableListOf<Double>()
            for (i in 0 until n - 1) {
                val base = p0 + (p1 - p0) * ((i + 0.5) / (n - 1)) + direction * offset
                patchMean(img, round(base.x).toInt(), round(base.y).toInt(), patchHalf)?.let { means.add(it) }
            }
            return variance(means)
        }

        val checks = listOf(
            Triple(tl, tr, unit(tl - bl)),
            Triple(bl, br, unit(bl - tl)),
            Triple(tl, bl, unit(tl - tr)),
            Triple(tr, br, unit(tr - tl))
        )

        val midTop = tl + (tr - tl) * 0.5
        val midBot = bl + (br - bl) * 0.5
        val interiorRef = sampleVarianceAt(midTop, midBot, Point(0.0, 0.0), 0.0)
        val threshold = max(20.0, interiorRef * 0.04)

        var flagSum = 0.0
        for ((p0, p1, outward) in checks) {
            val v = sampleVarianceAt(p0, p1, outward, outwardPx)
            flagSum += if (v >= threshold) 1.0 else 0.0
        }
        return flagSum / checks.size
    }

    data class QuadCandidate(
        val score: Double,
        val grid: Array<Array<ChessboardGridDetector.GridPoint>>,
        val sanity: Double,
        val isBorderHug: Boolean,
        val alignment: Double,
        val undershoot: Double
    )

    /**
     * Runs a quad-detector function, validates + refines it, returns a
     * scored candidate or null. Shared orchestrator for Tier 2 and Tier 3.
     */
    fun findGridViaQuad(img: Mat, quadFn: (Mat) -> List<Point>?, n: Int = 9): QuadCandidate? {
        val quadRaw = try { quadFn(img) } catch (e: Exception) { null } ?: return null

        val sanityResult = QuadDetectors.quadSanityScore(quadRaw, img.rows(), img.cols())
        if (sanityResult.score <= 0) return null

        var quad = trimUniformFrame(img, quadRaw, n)
        quad = refineQuadViaEdgePeaks(img, quad, n)

        val gridPoints = ChessboardGridDetector.gridFromCorners(quad.map { CornerOrdering.Point(it.x.toFloat(), it.y.toFloat()) }, n)

        val imgH = img.rows(); val imgW = img.cols()
        val maxDim = max(imgW, imgH).toDouble()
        var minX = Double.MAX_VALUE; var maxX = -Double.MAX_VALUE
        var minY = Double.MAX_VALUE; var maxY = -Double.MAX_VALUE
        for (row in gridPoints) for (p in row) {
            minX = min(minX, p.x.toDouble()); maxX = max(maxX, p.x.toDouble())
            minY = min(minY, p.y.toDouble()); maxY = max(maxY, p.y.toDouble())
        }
        val overshoot = max(0.0, max(-minX, max(maxX - imgW, max(-minY, maxY - imgH)))) / maxDim
        val boundsPenalty = max(0.0, 1.0 - overshoot / 0.08)
        if (boundsPenalty <= 0) return null

        val align = gridAlignmentScore(img, gridPoints)
        val undershoot = edgeUndershootPenalty(img, quad, n)

        val score = sanityResult.score * boundsPenalty * (if (sanityResult.isBorderHug) 0.15 else 1.0) * (1.0 - 0.85 * undershoot)
        return QuadCandidate(score, gridPoints, sanityResult.score, sanityResult.isBorderHug, align, undershoot)
    }

    private operator fun <T> List<T>.component4(): T = this[3]
}
