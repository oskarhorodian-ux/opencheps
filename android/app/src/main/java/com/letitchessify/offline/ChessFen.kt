package com.letitchessify.offline

/**
 * Direct Kotlin port of backend/detection/fen.py.
 *
 * Square index convention matches python-chess: 0=a1, 1=b1, ..., 7=h1,
 * 8=a2, ..., 63=h8 (rank-major from rank 1, file a->h within each rank).
 * This MUST match whatever convention board_mapper.py's square assignment
 * uses when you port it, so keep this indexing when you get to that file.
 *
 * No external chess library needed for this one -- it's just string
 * building, unlike engine.py which needed chesslib for move legality/SAN.
 */
object ChessFen {

    // label -> (pieceChar for FEN, isWhite) ; "Empty" maps to null
    private val LABEL_TO_FEN_CHAR: Map<String, Char> = mapOf(
        "wK" to 'K', "wQ" to 'Q', "wR" to 'R', "wB" to 'B', "wN" to 'N', "wP" to 'P',
        "bK" to 'k', "bQ" to 'q', "bR" to 'r', "bB" to 'b', "bN" to 'n', "bP" to 'p'
    )

    private val FEN_CHAR_TO_LABEL: Map<Char, String> =
        LABEL_TO_FEN_CHAR.entries.associate { (label, ch) -> ch to label }

    /**
     * Mirrors labels_to_fen(square_labels, turn).
     * squareLabels: square index (0=a1 ... 63=h8) -> label string.
     * Returns Pair(fen, warnings).
     */
    fun labelsToFen(squareLabels: Map<Int, String>, turn: String = "w"): Pair<String, List<String>> {
        // board[rank][file], rank 0 = rank 1 (a1 row), file 0 = 'a'
        val board = Array(8) { arrayOfNulls<Char>(8) }

        for ((sqIdx, label) in squareLabels) {
            val fenChar = LABEL_TO_FEN_CHAR[label] ?: continue // "Empty" or unknown -> skip
            val rank = sqIdx / 8
            val file = sqIdx % 8
            if (rank in 0..7 && file in 0..7) {
                board[rank][file] = fenChar
            }
        }

        // FEN placement is written rank 8 down to rank 1
        val placement = (7 downTo 0).joinToString("/") { rank ->
            val rowSb = StringBuilder()
            var emptyRun = 0
            for (file in 0..7) {
                val c = board[rank][file]
                if (c == null) {
                    emptyRun++
                } else {
                    if (emptyRun > 0) {
                        rowSb.append(emptyRun)
                        emptyRun = 0
                    }
                    rowSb.append(c)
                }
            }
            if (emptyRun > 0) rowSb.append(emptyRun)
            rowSb.toString()
        }

        val turnChar = if (turn == "w") "w" else "b"

        // Default castling rights to whatever is geometrically possible
        // (king and the relevant rook still on their home squares)
        // instead of always leaving this disabled. A static OCR'd image
        // can't know true game history (a rook could've moved away and
        // back), so this mirrors what any board editor does: assume
        // available unless proven otherwise. The frontend's turn-select
        // step offers a final confirm/override on top of this.
        // board[rank][file], rank 0 = rank 1, so e1 = board[0][4], etc.
        val castlingSb = StringBuilder()
        if (board[0][4] == 'K') {
            if (board[0][7] == 'R') castlingSb.append('K')
            if (board[0][0] == 'R') castlingSb.append('Q')
        }
        if (board[7][4] == 'k') {
            if (board[7][7] == 'r') castlingSb.append('k')
            if (board[7][0] == 'r') castlingSb.append('q')
        }
        val castling = if (castlingSb.isEmpty()) "-" else castlingSb.toString()

        // Matches Board(fen=None) defaults otherwise: no en passant,
        // halfmove clock 0, fullmove number 1.
        val fen = "$placement $turnChar $castling - 0 1"

        val warnings = validatePosition(board)
        return Pair(fen, warnings)
    }

    private fun validatePosition(board: Array<Array<Char?>>): List<String> {
        val warnings = mutableListOf<String>()

        var whiteKings = 0
        var blackKings = 0
        for (rank in 0..7) {
            for (file in 0..7) {
                when (board[rank][file]) {
                    'K' -> whiteKings++
                    'k' -> blackKings++
                    else -> {}
                }
            }
        }

        if (whiteKings == 0) warnings.add("No white king detected — add one in the editor")
        if (whiteKings > 1) warnings.add("Multiple white kings detected ($whiteKings) — check editor")
        if (blackKings == 0) warnings.add("No black king detected — add one in the editor")
        if (blackKings > 1) warnings.add("Multiple black kings detected ($blackKings) — check editor")

        // White pawn on rank 8 (board row index 7) is illegal / misclassified
        for (file in 0..7) {
            if (board[7][file] == 'P') {
                warnings.add("White pawn on rank 8 — likely misclassified piece")
                break
            }
        }
        // Black pawn on rank 1 (board row index 0)
        for (file in 0..7) {
            if (board[0][file] == 'p') {
                warnings.add("Black pawn on rank 1 — likely misclassified piece")
                break
            }
        }

        return warnings
    }

    /**
     * Mirrors fen_to_square_labels(fen) -- parses FEN placement field back
     * into a square-index -> label map, for editor round-trips.
     */
    fun fenToSquareLabels(fen: String): Map<Int, String> {
        val labels = mutableMapOf<Int, String>()
        // Initialize all squares Empty first, matching the Python version's
        // full-board loop over chess.SQUARES.
        for (sq in 0..63) labels[sq] = "Empty"

        val placement = fen.trim().split(" ").firstOrNull() ?: return labels
        val ranks = placement.split("/")
        if (ranks.size != 8) return labels

        // ranks[0] is rank 8 (top), ranks[7] is rank 1 (bottom)
        for ((i, rankStr) in ranks.withIndex()) {
            val rank = 7 - i // convert to 0-based rank index (0 = rank 1)
            var file = 0
            for (c in rankStr) {
                if (c.isDigit()) {
                    file += c.digitToInt()
                } else {
                    val sqIdx = rank * 8 + file
                    labels[sqIdx] = FEN_CHAR_TO_LABEL[c] ?: "Empty"
                    file++
                }
            }
        }
        return labels
    }

    /**
     * Mirrors get_turn_from_fen(fen).
     */
    fun getTurnFromFen(fen: String): String {
        val parts = fen.trim().split(Regex("\\s+"))
        return if (parts.size > 1) parts[1] else "w"
    }
}