package com.letitchessify.offline

/**
 * Port of order_corners() from backend/detection/classical_cv.py.
 *
 * The rest of classical_cv.py (_contour_detect, _pattern_detect,
 * _colorfulness_detect, detect_digital_board_border and friends) is the
 * coarse "find the board region in a raw screenshot" logic used only by
 * the digital pipeline's automatic first-pass detection. That's ported as
 * part of chessboard_grid_segmentation.py next (find_board_grid_robust
 * calls into these). This file only carries the one small piece
 * (order_corners) that's a shared dependency used everywhere corners get
 * normalized -- refine_corners endpoint, corner detector output, etc.
 */
object CornerOrdering {

    data class Point(val x: Float, val y: Float)

    /**
     * Direct port of order_corners(corners): sorts 4 arbitrary corner
     * points into [top-left, top-right, bottom-right, bottom-left] order.
     */
    fun orderCorners(corners: List<Point>): List<Point> {
        require(corners.size == 4) { "order_corners expects exactly 4 points" }

        val byY = corners.sortedBy { it.y }
        val topTwo = byY.subList(0, 2).sortedBy { it.x }
        val bottomTwo = byY.subList(2, 4).sortedBy { it.x }

        return listOf(
            topTwo[0],   // top-left
            topTwo[1],   // top-right
            bottomTwo[1], // bottom-right
            bottomTwo[0]  // bottom-left
        )
    }
}
