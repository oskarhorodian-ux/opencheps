package com.letitchessify.offline

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Tier 5 (_periodic_grid_lines_1d, _find_grid_via_periodicity) from
 * chessboard_grid_segmentation.py: FFT-autocorrelation based periodic
 * comb-line detector. Last-resort tier, axis-aligned only.
 */
object GridTier5Periodicity {

    /**
     * 1D autocorrelation via FFT, matching np.fft.rfft(p, n=2n) /
     * irfft(f * conj(f)). OpenCV's Core.dft operates on real/complex Mats;
     * this pads to 2*len and uses DFT_COMPLEX_OUTPUT, manually computing
     * |F(k)|^2 (which is f * conj(f) for a real-valued autocorrelation)
     * before the inverse transform -- equivalent to the Python version.
     */
    private fun autocorrelation(profile: DoubleArray): DoubleArray {
        val n = profile.size
        val mean = profile.average()
        val padded = DoubleArray(2 * n)
        for (i in 0 until n) padded[i] = profile[i] - mean
        // 2*n length, rest zero-padded

        val src = Mat(1, 2 * n, CvType.CV_64F)
        src.put(0, 0, *padded)
        val complexOut = Mat()
        org.opencv.core.Core.dft(src, complexOut, org.opencv.core.Core.DFT_COMPLEX_OUTPUT)

        // complexOut has 2 channels (real, imag). Compute power = re^2+im^2,
        // store as a complex Mat with imag=0 for the inverse DFT (since
        // real autocorrelation's spectrum is real and symmetric).
        val channels = ArrayList<Mat>(2)
        org.opencv.core.Core.split(complexOut, channels)
        val re = channels[0]; val im = channels[1]
        val power = Mat()
        val reSq = Mat(); val imSq = Mat()
        org.opencv.core.Core.multiply(re, re, reSq)
        org.opencv.core.Core.multiply(im, im, imSq)
        org.opencv.core.Core.add(reSq, imSq, power)
        val zeroIm = Mat.zeros(power.size(), CvType.CV_64F)
        val powerComplex = Mat()
        org.opencv.core.Core.merge(listOf(power, zeroIm), powerComplex)

        val acfComplex = Mat()
        org.opencv.core.Core.dft(powerComplex, acfComplex, org.opencv.core.Core.DFT_INVERSE or org.opencv.core.Core.DFT_SCALE)
        val acfChannels = ArrayList<Mat>(2)
        org.opencv.core.Core.split(acfComplex, acfChannels)
        val acfReal = acfChannels[0]

        val result = DoubleArray(n)
        val buf = DoubleArray(1)
        for (i in 0 until n) {
            acfReal.get(0, i, buf)
            result[i] = buf[0]
        }
        return result
    }

    private fun bestSpacingViaAutocorr(profile: DoubleArray, lo: Double, hi: Double): Int? {
        val acf = autocorrelation(profile)
        val loI = lo.toInt(); val hiI = hi.toInt()
        if (hiI <= loI) return null
        var maxV = -Double.MAX_VALUE; var maxIdx = loI
        for (i in loI until min(hiI, acf.size)) {
            if (acf[i] > maxV) { maxV = acf[i]; maxIdx = i }
        }
        return maxIdx
    }

    private fun combScore(profile: DoubleArray, spacing: Int, phase: Int, nLines: Int): Double {
        var sum = 0.0
        var validCount = 0
        for (k in 0 until nLines) {
            val idx = Math.round(phase + spacing * k.toDouble()).toInt()
            if (idx in profile.indices) { sum += profile[idx]; validCount++ }
        }
        return if (validCount < nLines) -1.0 else sum
    }

    private fun snapToPeak(pos: Double, profile: DoubleArray, radius: Int): Double {
        val lo = max(0, pos.toInt() - radius)
        val hi = min(profile.size, pos.toInt() + radius + 1)
        if (hi <= lo) return pos
        var maxV = -Double.MAX_VALUE; var maxIdx = lo
        for (i in lo until hi) if (profile[i] > maxV) { maxV = profile[i]; maxIdx = i }
        if (maxV <= 0.0) return pos
        return maxIdx.toDouble()
    }

    data class PeriodicResult(val positions: DoubleArray, val spacing: Double, val combScore: Double)

    /**
     * Direct port of _periodic_grid_lines_1d: finds nLines periodic
     * positions via coarse FFT-autocorrelation spacing estimate, comb-fit
     * refinement over a small neighborhood, then subpixel end-anchoring.
     */
    fun periodicGridLines1d(
        profile: DoubleArray, dim: Int, nLines: Int = 9,
        spacingSearchFrac: Double = 0.35, refineRadius: Int = 3
    ): PeriodicResult? {
        val lo = dim / 8.0 * (1 - spacingSearchFrac)
        val hi = dim / 8.0 * (1 + spacingSearchFrac)
        val spacing0 = bestSpacingViaAutocorr(profile, lo, hi) ?: return null
        if (spacing0 <= 0) return null

        var bestSpacing = 0; var bestPhase = 0; var bestScore = -1.0
        for (spacing in max(1, spacing0 - refineRadius)..(spacing0 + refineRadius)) {
            val maxPhase = dim - spacing * (nLines - 1)
            if (maxPhase < 0) continue
            var localBestPhase = 0; var localBestScore = -1.0
            for (phase in 0..maxPhase) {
                val s = combScore(profile, spacing, phase, nLines)
                if (s > localBestScore) { localBestScore = s; localBestPhase = phase }
            }
            if (localBestScore > bestScore) { bestScore = localBestScore; bestSpacing = spacing; bestPhase = localBestPhase }
        }
        if (bestScore < 0) return null

        val positions = DoubleArray(nLines) { k -> bestPhase + bestSpacing * k.toDouble() }
        val snapRadius = max(8, (bestSpacing * 0.3).toInt())
        val firstAnchor = snapToPeak(positions[0], profile, snapRadius)
        val lastAnchor = snapToPeak(positions[nLines - 1], profile, snapRadius)
        val finalPositions = if (lastAnchor > firstAnchor) {
            DoubleArray(nLines) { k -> firstAnchor + (lastAnchor - firstAnchor) * k / (nLines - 1) }
        } else positions

        return PeriodicResult(finalPositions, bestSpacing.toDouble(), bestScore)
    }

    data class Tier5Result(
        val score: Double,
        val grid: Array<Array<ChessboardGridDetector.GridPoint>>,
        val xSpacing: Double,
        val ySpacing: Double,
        val alignment: Double
    )

    /**
     * Direct port of _find_grid_via_periodicity. Distinct global signal
     * from every other tier: edge density that repeats roughly every
     * dim/8 pixels. Axis-aligned only (no perspective correction).
     */
    fun findGridViaPeriodicity(img: Mat, n: Int = 9): Tier5Result? {
        val gray = Mat()
        Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)
        val h = gray.rows(); val w = gray.cols()
        val edges = Mat()
        Imgproc.Canny(gray, edges, 50.0, 150.0)

        val colDensity = DoubleArray(w)
        val rowDensity = DoubleArray(h)
        val rowBuf = ByteArray(w)
        for (y in 0 until h) {
            edges.get(y, 0, rowBuf)
            for (x in 0 until w) if (rowBuf[x].toInt() != 0) { colDensity[x] += 255.0; rowDensity[y] += 255.0 }
        }

        val xResult = periodicGridLines1d(colDensity, w, n) ?: return null
        val yResult = periodicGridLines1d(rowDensity, h, n) ?: return null

        val xLines = xResult.positions; val ySpacing = yResult.spacing; val xSpacing = xResult.spacing
        val yLines = yResult.positions

        if (xLines[0] < -5 || yLines[0] < -5 || xLines[n - 1] > w + 5 || yLines[n - 1] > h + 5) return null
        if (max(xSpacing, ySpacing) <= 0) return null
        val spacingRatio = min(xSpacing, ySpacing) / max(xSpacing, ySpacing)
        if (spacingRatio < 0.7) return null

        val quad = listOf(
            CornerOrdering.Point(xLines[0].toFloat(), yLines[0].toFloat()),
            CornerOrdering.Point(xLines[n - 1].toFloat(), yLines[0].toFloat()),
            CornerOrdering.Point(xLines[n - 1].toFloat(), yLines[n - 1].toFloat()),
            CornerOrdering.Point(xLines[0].toFloat(), yLines[n - 1].toFloat())
        )
        val grid = ChessboardGridDetector.gridFromCorners(quad, n)
        val align = GridRefinement.gridAlignmentScore(img, grid)

        val colMean = colDensity.average()
        val colStd = Math.sqrt(colDensity.sumOf { (it - colMean) * (it - colMean) } / colDensity.size)
        val rowMean = rowDensity.average()
        val rowStd = Math.sqrt(rowDensity.sumOf { (it - rowMean) * (it - rowMean) } / rowDensity.size)

        val xZ = (xResult.combScore / n - colMean) / (colStd + 1e-6)
        val yZ = (yResult.combScore / n - rowMean) / (rowStd + 1e-6)
        val score = min(xZ, yZ) * spacingRatio
        if (score <= 1.5) return null

        return Tier5Result(score, grid, xSpacing, ySpacing, align)
    }
}
