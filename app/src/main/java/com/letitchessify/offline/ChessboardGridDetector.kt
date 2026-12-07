package com.letitchessify.offline

import android.util.Log

import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Full Kotlin port of backend/detection/chessboard_grid_segmentation.py's
 * 5-tier grid detection cascade, plus the manual-corner fallback that
 * every tier ultimately feeds into.
 *
 * Tier implementations live across a few files, matching the Python
 * module's own internal organization:
 *   Tier 1 (line-based homography)      -- this file (findGridCandidates*)
 *   Tier 2 (color/saturation quad)      -- QuadDetectors.kt + GridRefinement.kt
 *   Tier 3 (largest edge-contour quad)  -- QuadDetectors.kt + GridRefinement.kt
 *   Tier 4 (axis-aligned bbox)          -- GridTier4Bbox.kt
 *   Tier 5 (FFT autocorrelation comb)   -- GridTier5Periodicity.kt
 * findBoardGridRobust() below is the orchestrator, a direct port of
 * find_board_grid_robust(), trying each tier in order and only falling
 * through when the prior tier produces zero valid candidates -- exactly
 * matching the Python version's tier independence (scores are never
 * compared across tiers, only within one tier's own candidates).
 *
 * NOT ported: _refine_grid_tilt and _expand_edges_if_undershooting. Both
 * exist in the Python source but are explicitly left DISABLED in that
 * file's own default pipeline (see find_board_grid_robust's own comment
 * explaining why -- three tuning attempts didn't converge to a safe
 * general fix). Skipping them here is not a coverage gap versus the
 * Python default; it's the same default.
 *
 * Grid coordinate convention (kept identical): a (9,9) array of (x,y)
 * points in ORIGINAL image coordinates. grid[row][col], row 0 = top of
 * image, col 0 = left of image -- this is IMAGE orientation, not chess
 * rank/file. Caller relabels to a1..h8 once board orientation (which side
 * is White) is known, same as the Python version.
 */
object ChessboardGridDetector {

    data class GridPoint(val x: Float, val y: Float)

    data class GridResult(
        val grid: Array<Array<GridPoint>>, // [9][9]
        val score: Double,
        val tierName: String = "unknown"
    )

    private data class Line(val rho: Double, val theta: Double)

    // ── _normalize_line ─────────────────────────────────────────────────
    private fun normalizeLine(rho: Double, theta: Double): Line {
        var r = rho
        var t = theta
        if (t < 0) { t += Math.PI; r = -r }
        if (t >= Math.PI) t -= Math.PI
        return Line(r, t)
    }

    // ── _canonicalize_vertical_family ───────────────────────────────────
    // See the Python docstring for why this matters: without it, roughly
    // 1 in 4 real photos comes out horizontally mirrored purely from Hough
    // line (rho,theta) representation ambiguity, unrelated to image content.
    private fun canonicalizeVerticalFamily(familyV: List<Line>): List<Line> {
        return familyV.map { (rho, theta) ->
            if (theta > Math.PI / 2) Line(-rho, theta - Math.PI) else Line(rho, theta)
        }
    }

    // ── _cluster_lines_2d ────────────────────────────────────────────────
    private fun clusterLines2d(family: List<Line>, gap: Double): List<Line> {
        val sorted = family.sortedBy { it.rho }
        val clusters = mutableListOf<MutableList<Line>>()
        var cur = mutableListOf(sorted[0])
        for (l in sorted.drop(1)) {
            if (l.rho - cur.last().rho <= gap) cur.add(l)
            else { clusters.add(cur); cur = mutableListOf(l) }
        }
        clusters.add(cur)
        return clusters.map { c -> Line(c.map { it.rho }.average(), c.map { it.theta }.average()) }
    }

    // ── _best_n_line_progression ────────────────────────────────────────
    // RANSAC-style search over spacing + anchor to find the best n-line
    // (default 9) evenly-spaced progression among noisy candidate rhos.
    private fun bestNLineProgression(rhosIn: List<Double>, n: Int = 9): Pair<List<Double>, Double>? {
        val rhosSorted = rhosIn.sorted()
        if (rhosSorted.size < 2) return null
        // Primitive array from here on -- avoids boxing every comparison in
        // the hot loop below, which was the actual bottleneck (see comment
        // on the loop itself).
        val rhos = rhosSorted.toDoubleArray()
        val numRhos = rhos.size

        val spacingSet = mutableSetOf<Double>()
        for (i in rhos.indices) {
            for (j in (i + 1) until numRhos) {
                val diff = rhos[j] - rhos[i]
                for (k in 1 until n) {
                    val s = Math.round(diff / k * 10.0) / 10.0
                    if (s > 3) spacingSet.add(s)
                }
            }
        }
        val spacingCandidates = spacingSet.toDoubleArray() // built once, outside the hot loop -- boxing cost here is negligible

        var bestScoreCount = -1
        var bestScoreErr = Double.MAX_VALUE
        var bestFitted: DoubleArray? = null
        var bestSpacing = 0.0

        // Reused scratch buffers -- allocated ONCE outside all three nested
        // loops instead of once per (spacing, anchor, startOffset) triple.
        // The original version allocated 2-3 new boxed List<Double> objects
        // PER ITERATION here, which for a realistic cluster count (dozens
        // of rhos -> potentially tens of thousands of triples across all 5
        // Hough thresholds) meant tens of thousands of heap allocations in
        // the single hottest loop of the whole algorithm. Desktop JVM with
        // a large young-gen heap barely notices this; Android's ART
        // runtime, especially on a cold first invocation before JIT
        // kicks in, pays for it heavily -- this is the most likely
        // explanation for the ~8x slowdown observed on-device vs Python.
        val expected = DoubleArray(n)
        val matched = DoubleArray(n)
        val ks = DoubleArray(n) { it.toDouble() }
        val kMean = ks.average()

        for (spacing in spacingCandidates) {
            for (anchorIdx in 0 until numRhos) {
                val anchor = rhos[anchorIdx]
                for (startOffset in (-n + 1)..0) {
                    for (k in 0 until n) expected[k] = anchor + (startOffset + k) * spacing

                    var totalErr = 0.0
                    var ok = true
                    for (k in 0 until n) {
                        val e = expected[k]
                        var bestD = Double.MAX_VALUE
                        var bestR = 0.0
                        for (r in rhos) {
                            val d = abs(e - r)
                            if (d < bestD) { bestD = d; bestR = r }
                        }
                        if (bestD > spacing * 0.35) { ok = false; break }
                        matched[k] = bestR
                        totalErr += bestD
                    }
                    if (!ok) continue

                    // Count unique values in `matched` without a HashSet --
                    // n is always 9, so a plain O(n^2) primitive comparison
                    // is both simpler and faster than boxing+hashing for
                    // something this small.
                    var uniqueCount = 0
                    for (a in 0 until n) {
                        var isDup = false
                        for (b in 0 until a) if (matched[b] == matched[a]) { isDup = true; break }
                        if (!isDup) uniqueCount++
                    }

                    val better = uniqueCount > bestScoreCount ||
                        (uniqueCount == bestScoreCount && totalErr < bestScoreErr)
                    if (better) {
                        val mMean = matched.average()
                        var num = 0.0; var den = 0.0
                        for (idx in 0 until n) {
                            num += (ks[idx] - kMean) * (matched[idx] - mMean)
                            den += (ks[idx] - kMean) * (ks[idx] - kMean)
                        }
                        val d0 = if (den != 0.0) num / den else 0.0
                        val a0 = mMean - d0 * kMean
                        val fitted = DoubleArray(n) { k -> a0 + d0 * ks[k] }

                        bestScoreCount = uniqueCount
                        bestScoreErr = totalErr
                        bestFitted = fitted
                        bestSpacing = spacing
                    }
                }
            }
        }

        return bestFitted?.let { Pair(it.toList(), bestSpacing) }
    }

    // ── _line_intersection ───────────────────────────────────────────────
    private fun lineIntersection(rho1: Double, theta1: Double, rho2: Double, theta2: Double): Point? {
        val a11 = Math.cos(theta1); val a12 = Math.sin(theta1)
        val a21 = Math.cos(theta2); val a22 = Math.sin(theta2)
        val det = a11 * a22 - a12 * a21
        if (abs(det) < 1e-6) return null
        val x = (rho1 * a22 - rho2 * a12) / det
        val y = (a11 * rho2 - a21 * rho1) / det
        return Point(x, y)
    }

    // ── _autocrop_borders ────────────────────────────────────────────────
    // Trims solid/near-uniform-color margins (UI letterboxing) before
    // detection using MAD-based flatness (robust to sensor/JPEG noise).
    data class AutocropResult(val cropped: Mat, val xOff: Int, val yOff: Int)

    fun autocropBorders(img: Mat, madThresh: Double = 10.0, maxCropFrac: Double = 0.30, iterations: Int = 3): AutocropResult {
        var xOff = 0
        var yOff = 0
        var cur = img

        for (iter in 0 until iterations) {
            val gray = Mat()
            Imgproc.cvtColor(cur, gray, Imgproc.COLOR_BGR2GRAY)
            val h = gray.rows()
            val w = gray.cols()

            val buf = ByteArray(w)
            val rowsData = Array(h) { y -> gray.get(y, 0, buf); ByteArray(w) { i -> buf[i] } }

            val rowMad = DoubleArray(h)
            val colMad = DoubleArray(w)
            for (y in 0 until h) {
                val vals = rowsData[y].map { it.toInt() and 0xFF }.sorted()
                val med = vals[vals.size / 2].toDouble()
                val absDevs = rowsData[y].map { abs((it.toInt() and 0xFF) - med) }.sorted()
                rowMad[y] = absDevs[absDevs.size / 2].toDouble()
            }
            for (x in 0 until w) {
                val col = (0 until h).map { y -> rowsData[y][x].toInt() and 0xFF }
                val sortedCol = col.sorted()
                val med = sortedCol[sortedCol.size / 2].toDouble()
                val absDevs = col.map { abs(it - med) }.sorted()
                colMad[x] = absDevs[absDevs.size / 2].toDouble()
            }

            var top = 0
            val maxTop = (h * maxCropFrac).toInt()
            while (top < maxTop && rowMad[top] < madThresh) top++

            var bottom = h - 1
            val maxBottom = h - (h * maxCropFrac).toInt()
            while (bottom > maxBottom && rowMad[bottom] < madThresh) bottom--

            var left = 0
            val maxLeft = (w * maxCropFrac).toInt()
            while (left < maxLeft && colMad[left] < madThresh) left++

            var right = w - 1
            val maxRight = w - (w * maxCropFrac).toInt()
            while (right > maxRight && colMad[right] < madThresh) right--

            gray.release()

            if (top == 0 && left == 0 && bottom == h - 1 && right == w - 1) {
                break // stable -- nothing more to trim, matches Python's break
            }

            val roi = org.opencv.core.Rect(left, top, right - left + 1, bottom - top + 1)
            val next = Mat(cur, roi)
            if (cur !== img) cur.release()
            cur = next
            xOff += left
            yOff += top
        }

        return AutocropResult(cur, xOff, yOff)
    }

    /**
     * Direct port of _find_grid_candidates (Tier 1 core). Returns
     * candidates sorted best-first (may be empty).
     */
    private fun findGridCandidates(img: Mat, n: Int = 9, houghThresholds: List<Int> = listOf(140, 120, 100, 80, 60)): List<GridResult> {
        val gray = Mat()
        Imgproc.cvtColor(img, gray, Imgproc.COLOR_BGR2GRAY)
        val clahe = Imgproc.createCLAHE(3.0, Size(8.0, 8.0))
        val eq = Mat()
        clahe.apply(gray, eq)
        Imgproc.GaussianBlur(eq, eq, Size(5.0, 5.0), 0.0)
        // NOTE: deliberately widened from Python's (3,3) to (5,5) -- this
        // is an intentional divergence, not a porting bug. Python's own
        // pipeline has zero image preprocessing upstream (no downscale,
        // no recompression), and we found real sensor noise from a raw
        // camera photo caused wrong classification even on Python's own
        // pipeline when tested directly -- so exact parity here would
        // reintroduce an already-diagnosed problem, not fix one. A
        // slightly stronger blur here suppresses more residual grain
        // before Canny without touching resolution/file size at all. Risk:
        // could very marginally soften thin grid lines on an already-clean
        // digital screenshot -- worth reverting to (3,3) if screenshot
        // detection (as opposed to photo-of-screen) regresses.
        val edges = Mat()
        Imgproc.Canny(eq, edges, 40.0, 120.0)

        val candidates = mutableListOf<Triple<Double, Array<Array<Point>>, Map<String, Double>>>()

        for (thresh in houghThresholds) {
            val linesMat = Mat()
            Imgproc.HoughLines(edges, linesMat, 1.0, Math.PI / 360, thresh)
            if (linesMat.rows() < 2 * n) continue

            val rawLines = mutableListOf<Line>()
            for (i in 0 until linesMat.rows()) {
                val v = linesMat.get(i, 0)
                rawLines.add(normalizeLine(v[0].toDouble(), v[1].toDouble()))
            }

            val familyV = mutableListOf<Line>()
            val familyH = mutableListOf<Line>()
            for (l in rawLines) {
                val d0 = min(l.theta, Math.PI - l.theta)
                val d90 = abs(l.theta - Math.PI / 2)
                if (d0 < d90) familyV.add(l) else familyH.add(l)
            }
            val canonV = canonicalizeVerticalFamily(familyV)

            if (canonV.size < n || familyH.size < n) continue

            val clustersV = clusterLines2d(canonV, 12.0)
            val clustersH = clusterLines2d(familyH, 12.0)

            val fitV = bestNLineProgression(clustersV.map { it.rho }, n) ?: continue
            val fitH = bestNLineProgression(clustersH.map { it.rho }, n) ?: continue
            val (fittedV, spacingV) = fitV
            val (fittedH, spacingH) = fitH

            fun indexMap(clusters: List<Line>, fitted: List<Double>, spacing: Double): Map<Int, Line?> {
                val out = mutableMapOf<Int, Line?>()
                for ((idx, expected) in fitted.withIndex()) {
                    var bestD: Double? = null
                    var bestC: Line? = null
                    for (c in clusters) {
                        val d = abs(c.rho - expected)
                        if (bestD == null || d < bestD) { bestD = d; bestC = c }
                    }
                    out[idx] = if (bestD != null && bestD <= spacing * 0.35) bestC else null
                }
                return out
            }

            val mapV = indexMap(clustersV, fittedV, spacingV)
            val mapH = indexMap(clustersH, fittedH, spacingH)

            val boardPts = mutableListOf<Point>()
            val imagePts = mutableListOf<Point>()
            for (i in 0 until n) {
                val h1 = mapH[i] ?: continue
                for (j in 0 until n) {
                    val v1 = mapV[j] ?: continue
                    val pt = lineIntersection(v1.rho, v1.theta, h1.rho, h1.theta) ?: continue
                    boardPts.add(Point(j.toDouble(), i.toDouble()))
                    imagePts.add(pt)
                }
            }

            if (boardPts.size < 4) continue

            val srcMat = MatOfPoint2f(*boardPts.toTypedArray())
            val dstMat = MatOfPoint2f(*imagePts.toTypedArray())
            // FIXED: this used to approximate n_inliers as "all points" and
            // average reprojection error over all points including RANSAC
            // outliers -- Python's actual score uses the real inlier mask
            // for both. That approximation was found to be a real bug: it
            // systematically distorts every candidate's score in a way
            // that can flip which Hough-threshold candidate gets picked as
            // "best" versus what Python picks, even when both find a
            // technically-valid candidate among the pool -- i.e. exactly
            // the kind of bug that produces a confidently wrong grid
            // rather than an obvious failure.
            val mask = Mat()
            val homography = try {
                Calib3d.findHomography(srcMat, dstMat, Calib3d.RANSAC, 4.0, mask)
            } catch (e: Exception) { null } ?: continue

            val maskArr = ByteArray(mask.rows())
            mask.get(0, 0, maskArr)
            val inlierIndices = maskArr.indices.filter { maskArr[it].toInt() != 0 }
            val nInliers = inlierIndices.size

            val spacingRatio = min(spacingV, spacingH) / max(spacingV, spacingH)
            val reprojDst = MatOfPoint2f()
            Core.perspectiveTransform(srcMat, reprojDst, homography)
            val reprojPts = reprojDst.toArray()

            val reprojErr = if (nInliers > 0) {
                var errSum = 0.0
                for (i in inlierIndices) {
                    val dx = reprojPts[i].x - imagePts[i].x
                    val dy = reprojPts[i].y - imagePts[i].y
                    errSum += Math.sqrt(dx * dx + dy * dy)
                }
                errSum / nInliers
            } else {
                1e9
            }
            val score = (nInliers / (1.0 + reprojErr)) * spacingRatio

            // Map ideal 9x9 board through homography
            val idealPts = mutableListOf<Point>()
            for (i in 0 until n) for (j in 0 until n) idealPts.add(Point(j.toDouble(), i.toDouble()))
            val idealMat = MatOfPoint2f(*idealPts.toTypedArray())
            val mappedMat = MatOfPoint2f()
            Core.perspectiveTransform(idealMat, mappedMat, homography)
            val mappedArr = mappedMat.toArray()

            val grid = Array(n) { i -> Array(n) { j -> mappedArr[i * n + j] } }

            val imgW = gray.cols(); val imgH = gray.rows()
            val maxDim = max(imgW, imgH).toDouble()
            var minX = Double.MAX_VALUE; var maxX = -Double.MAX_VALUE
            var minY = Double.MAX_VALUE; var maxY = -Double.MAX_VALUE
            for (row in grid) for (p in row) {
                minX = min(minX, p.x); maxX = max(maxX, p.x)
                minY = min(minY, p.y); maxY = max(maxY, p.y)
            }
            val overshoot = max(0.0, max(-minX, max(maxX - imgW, max(-minY, maxY - imgH)))) / maxDim
            val boundsPenalty = max(0.0, 1.0 - overshoot / 0.08)
            val finalScore = score * boundsPenalty

            candidates.add(Triple(finalScore, grid, mapOf("thresh" to thresh.toDouble(), "reprojErr" to reprojErr)))
        }

        candidates.sortByDescending { it.first }
        return candidates.map { (score, grid, _) ->
            GridResult(Array(n) { i -> Array(n) { j -> GridPoint(grid[i][j].x.toFloat(), grid[i][j].y.toFloat()) } }, score)
        }
    }

    /** _find_grid_candidates_scaled: resolution-normalize before detecting, scale grid back up. */
    private fun findGridCandidatesScaled(img: Mat, n: Int = 9, targetMaxDim: Int = 750): List<GridResult> {
        val h = img.rows(); val w = img.cols()
        val scale = min(1.0, targetMaxDim.toDouble() / max(h, w))
        val small = if (scale < 1.0) {
            val resized = Mat()
            Imgproc.resize(img, resized, Size(Math.round(w * scale).toDouble(), Math.round(h * scale).toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            resized
        } else img

        val candidates = findGridCandidates(small, n)
        if (scale < 1.0) {
            small.release()
            return candidates.map { c ->
                GridResult(
                    Array(9) { i -> Array(9) { j -> GridPoint((c.grid[i][j].x / scale).toFloat(), (c.grid[i][j].y / scale).toFloat()) } },
                    c.score
                )
            }
        }
        return candidates
    }

    /**
     * Public entry point -- full 5-tier cascade, direct port of
     * find_board_grid_robust. Each tier is a fallback for the previous,
     * never blended/compared across tiers by raw score (matching the
     * Python docstring's explicit warning about why that's unsafe -- see
     * _grid_alignment_score's caveat). Returns null only if all 5 tiers
     * fail, mirroring the Python version raising RuntimeError -- at that
     * point the Python module's own docstring recommends falling back to
     * a manual 4-corner picker UI + gridFromCorners(), same as here.
     *
     * NOT ported: _refine_grid_tilt and _expand_edges_if_undershooting.
     * The Python source defines both but explicitly leaves them DISABLED
     * in this exact function's default path (see its own comment block:
     * "deliberately NOT applied here by default... shipping it by default
     * risked silently perturbing every other Tier-1 image"). Omitting
     * them here matches the Python pipeline's actual default behavior,
     * not a gap relative to it.
     */
    fun findBoardGridRobust(img: Mat, n: Int = 9): GridResult? {
        val t0 = System.currentTimeMillis()
        fun elapsed() = System.currentTimeMillis() - t0

        // ---- Tier 1: line-based homography ----
        val allCandidates = mutableListOf<GridResult>()
        allCandidates.addAll(findGridCandidatesScaled(img, n))

        val autocrop = autocropBorders(img)
        val wasCropped = autocrop.xOff != 0 || autocrop.yOff != 0 ||
            autocrop.cropped.rows() != img.rows() || autocrop.cropped.cols() != img.cols()
        fun releaseAutocrop() { if (autocrop.cropped !== img) autocrop.cropped.release() }
        if (wasCropped) {
            val cropped = findGridCandidatesScaled(autocrop.cropped, n)
            allCandidates.addAll(cropped.map { c ->
                GridResult(
                    Array(9) { i -> Array(9) { j -> GridPoint(c.grid[i][j].x + autocrop.xOff, c.grid[i][j].y + autocrop.yOff) } },
                    c.score
                )
            })
        }

        val validTier1 = allCandidates.filter { it.score > 1e-6 }
        if (validTier1.isNotEmpty()) {
            val best = validTier1.maxByOrNull { it.score }!!
            Log.d("ChessGridDetector", "Tier 1 (lines) succeeded in ${elapsed()}ms, score=${best.score}")
            releaseAutocrop()
            return best.copy(tierName = "tier1-lines")
        }
        Log.d("ChessGridDetector", "Tier 1 (lines) found 0 valid candidates after ${elapsed()}ms, falling to Tier 2")

        // ---- Tier 2: color/saturation quad ----
        val tier2 = mutableListOf<GridRefinement.QuadCandidate>()
        for (quadFn in listOf(QuadDetectors::findQuadColor, QuadDetectors::findQuadColorRect)) {
            for ((variantImg, xOff2, yOff2) in listOf(Triple(img, 0, 0), Triple(autocrop.cropped, autocrop.xOff, autocrop.yOff))) {
                val result = GridRefinement.findGridViaQuad(variantImg, quadFn, n) ?: continue
                val offsetGrid = Array(9) { i -> Array(9) { j -> GridPoint(result.grid[i][j].x + xOff2, result.grid[i][j].y + yOff2) } }
                tier2.add(result.copy(grid = offsetGrid))
            }
        }
        if (tier2.isNotEmpty()) {
            // within-tier tie-break: score first, alignment as secondary
            val best = tier2.sortedWith(compareByDescending<GridRefinement.QuadCandidate> { it.score }.thenByDescending { it.alignment }).first()
            Log.d("ChessGridDetector", "Tier 2 (color quad) succeeded in ${elapsed()}ms, score=${best.score}")
            releaseAutocrop()
            return GridResult(best.grid, best.score, "tier2-color-quad")
        }
        Log.d("ChessGridDetector", "Tier 2 (color quad) found 0 candidates after ${elapsed()}ms, falling to Tier 3")

        // ---- Tier 3: largest edge-contour quad ----
        val tier3 = mutableListOf<GridRefinement.QuadCandidate>()
        for ((variantImg, xOff3, yOff3) in listOf(Triple(img, 0, 0), Triple(autocrop.cropped, autocrop.xOff, autocrop.yOff))) {
            val result = GridRefinement.findGridViaQuad(variantImg, QuadDetectors::findQuadEdges, n) ?: continue
            val offsetGrid = Array(9) { i -> Array(9) { j -> GridPoint(result.grid[i][j].x + xOff3, result.grid[i][j].y + yOff3) } }
            tier3.add(result.copy(grid = offsetGrid))
        }
        if (tier3.isNotEmpty()) {
            val best = tier3.sortedWith(compareByDescending<GridRefinement.QuadCandidate> { it.score }.thenByDescending { it.alignment }).first()
            Log.d("ChessGridDetector", "Tier 3 (edge quad) succeeded in ${elapsed()}ms, score=${best.score}")
            releaseAutocrop()
            return GridResult(best.grid, best.score, "tier3-edge-quad")
        }
        Log.d("ChessGridDetector", "Tier 3 (edge quad) found 0 candidates after ${elapsed()}ms, falling to Tier 4")

        // ---- Tier 4: axis-aligned bounding box ----
        val tier4 = mutableListOf<GridTier4Bbox.Tier4Result>()
        for ((variantImg, ox, oy) in listOf(Triple(img, 0, 0), Triple(autocrop.cropped, autocrop.xOff, autocrop.yOff))) {
            val result = GridTier4Bbox.findGridViaBbox(variantImg, n) ?: continue
            val offsetGrid = Array(9) { i -> Array(9) { j -> GridPoint(result.grid[i][j].x + ox, result.grid[i][j].y + oy) } }
            tier4.add(result.copy(grid = offsetGrid))
        }
        if (tier4.isNotEmpty()) {
            val best = tier4.sortedWith(compareByDescending<GridTier4Bbox.Tier4Result> { it.score }.thenByDescending { it.alignment }).first()
            Log.d("ChessGridDetector", "Tier 4 (bbox) succeeded in ${elapsed()}ms, score=${best.score}")
            releaseAutocrop()
            return GridResult(best.grid, best.score, "tier4-bbox")
        }
        Log.d("ChessGridDetector", "Tier 4 (bbox) found 0 candidates after ${elapsed()}ms, falling to Tier 5")

        // ---- Tier 5: axis-aligned periodicity ----
        val tier5 = mutableListOf<GridTier5Periodicity.Tier5Result>()
        for ((variantImg, xOff5, yOff5) in listOf(Triple(img, 0, 0), Triple(autocrop.cropped, autocrop.xOff, autocrop.yOff))) {
            val result = GridTier5Periodicity.findGridViaPeriodicity(variantImg, n) ?: continue
            val offsetGrid = Array(9) { i -> Array(9) { j -> GridPoint(result.grid[i][j].x + xOff5, result.grid[i][j].y + yOff5) } }
            tier5.add(result.copy(grid = offsetGrid))
        }
        if (tier5.isNotEmpty()) {
            val best = tier5.sortedWith(compareByDescending<GridTier5Periodicity.Tier5Result> { it.score }.thenByDescending { it.alignment }).first()
            Log.d("ChessGridDetector", "Tier 5 (periodicity) succeeded in ${elapsed()}ms, score=${best.score}")
            releaseAutocrop()
            return GridResult(best.grid, best.score, "tier5-periodicity")
        }

        Log.d("ChessGridDetector", "ALL 5 TIERS FAILED after ${elapsed()}ms -- no grid found")
        releaseAutocrop()
        return null
    }

    /** Backwards-compatible alias matching this module's earlier name during development. */
    fun findBoardGridTier1(img: Mat, n: Int = 9): GridResult? = findBoardGridRobust(img, n)

    /**
     * Direct port of grid_from_corners() -- the manual fallback. Given 4
     * outer corners [TL,TR,BR,BL], builds the same (9,9,2) grid structure
     * via a single homography from an ideal uniform 9x9 board.
     */
    fun gridFromCorners(corners: List<CornerOrdering.Point>, n: Int = 9): Array<Array<GridPoint>> {
        require(corners.size == 4) { "gridFromCorners expects exactly 4 corners [TL,TR,BR,BL]" }

        val boardCorners = MatOfPoint2f(
            Point(0.0, 0.0), Point((n - 1).toDouble(), 0.0),
            Point((n - 1).toDouble(), (n - 1).toDouble()), Point(0.0, (n - 1).toDouble())
        )
        val imgCorners = MatOfPoint2f(
            Point(corners[0].x.toDouble(), corners[0].y.toDouble()),
            Point(corners[1].x.toDouble(), corners[1].y.toDouble()),
            Point(corners[2].x.toDouble(), corners[2].y.toDouble()),
            Point(corners[3].x.toDouble(), corners[3].y.toDouble())
        )
        val homography = Imgproc.getPerspectiveTransform(boardCorners, imgCorners)

        val idealPts = mutableListOf<Point>()
        for (i in 0 until n) for (j in 0 until n) idealPts.add(Point(j.toDouble(), i.toDouble()))
        val idealMat = MatOfPoint2f(*idealPts.toTypedArray())
        val mappedMat = MatOfPoint2f()
        Core.perspectiveTransform(idealMat, mappedMat, homography)
        val mappedArr = mappedMat.toArray()

        return Array(n) { i -> Array(n) { j -> GridPoint(mappedArr[i * n + j].x.toFloat(), mappedArr[i * n + j].y.toFloat()) } }
    }

    /**
     * Direct port of slice_squares(). Warps each of the 64 cells to its
     * own cellPx x cellPx square via a per-cell perspective transform.
     * Returns a map keyed by (row, col), row/col in 0..7, IMAGE
     * orientation (row 0 = top of image).
     */
    fun sliceSquares(img: Mat, grid: Array<Array<GridPoint>>, cellPx: Int = 96): Map<Pair<Int, Int>, Mat> {
        val dst = MatOfPoint2f(
            Point(0.0, 0.0), Point(cellPx.toDouble(), 0.0),
            Point(cellPx.toDouble(), cellPx.toDouble()), Point(0.0, cellPx.toDouble())
        )
        val cells = mutableMapOf<Pair<Int, Int>, Mat>()
        for (i in 0 until 8) {
            for (j in 0 until 8) {
                val tl = grid[i][j]; val tr = grid[i][j + 1]
                val br = grid[i + 1][j + 1]; val bl = grid[i + 1][j]
                val src = MatOfPoint2f(
                    Point(tl.x.toDouble(), tl.y.toDouble()), Point(tr.x.toDouble(), tr.y.toDouble()),
                    Point(br.x.toDouble(), br.y.toDouble()), Point(bl.x.toDouble(), bl.y.toDouble())
                )
                val m = Imgproc.getPerspectiveTransform(src, dst)
                val warped = Mat()
                Imgproc.warpPerspective(img, warped, m, Size(cellPx.toDouble(), cellPx.toDouble()))
                cells[Pair(i, j)] = warped
            }
        }
        return cells
    }
}