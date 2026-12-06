
package com.opencheps.vision;

import com.opencheps.util.Side;
import java.util.ArrayList;
import java.util.List;

public class MoveAnalyzer {

    public enum Kind {
        NONE, QUIET, CAPTURE, CASTLE, EN_PASSANT, PROMOTION, UNKNOWN
    }

    public static class Result {
        public final Kind kind;
        public final Side mover;
        public final int changeCount;
        public final int fromRow, fromFile, toRow, toFile;

        public Result(Kind kind, Side mover, int changeCount) {
            this(kind, mover, changeCount, -1, -1, -1, -1);
        }

        public Result(Kind kind, Side mover, int changeCount,
                      int fromRow, int fromFile, int toRow, int toFile) {
            this.kind = kind;
            this.mover = mover;
            this.changeCount = changeCount;
            this.fromRow = fromRow;
            this.fromFile = fromFile;
            this.toRow = toRow;
            this.toFile = toFile;
        }
    }

    public static Result analyze(char[][] prev, char[][] curr) {
        if (!validBoard(prev) || !validBoard(curr))
            return unknown(0);

        List<int[]> emptied = new ArrayList<>();
        List<int[]> filled = new ArrayList<>();
        List<int[]> replaced = new ArrayList<>();
        int changes = 0;

        for (int r = 0; r < 8; r++) {
            for (int f = 0; f < 8; f++) {
                char p = norm(prev[r][f]);
                char c = norm(curr[r][f]);
                if (p == c) continue;

                changes++;
                if (p == '.' && c != '.') filled.add(new int[]{r, f, c});
                else if (p != '.' && c == '.') emptied.add(new int[]{r, f, p});
                else replaced.add(new int[]{r, f, p, c});
            }
        }

        if (changes == 0) return new Result(Kind.NONE, null, 0);

        // Quiet move or promotion
        if (emptied.size() == 1 && filled.size() == 1
                && replaced.isEmpty()) {
            int[] from = emptied.get(0);
            int[] to = filled.get(0);
            char piece = (char) from[2];
            char dest = (char) to[2];

            if (!sameColor(piece, dest)) return unknown(changes);

            boolean promotion = Character.toLowerCase(piece) == 'p'
                    && Character.toLowerCase(dest) != 'p';

            return move(promotion ? Kind.PROMOTION : Kind.QUIET,
                    piece, changes, from, to);
        }

        // Capture or capture-promotion
        if (emptied.size() == 1 && filled.isEmpty()
                && replaced.size() == 1) {
            int[] from = emptied.get(0);
            int[] to = replaced.get(0);
            char attacker = (char) from[2];
            char victim = (char) to[2];
            char arrived = (char) to[3];

            if (sameColor(attacker, victim)
                    || !sameColor(attacker, arrived))
                return unknown(changes);

            boolean promotion = Character.toLowerCase(attacker) == 'p'
                    && Character.toLowerCase(arrived) != 'p';

            return move(promotion ? Kind.PROMOTION : Kind.CAPTURE,
                    attacker, changes, from,
                    new int[]{to[0], to[1], arrived});
        }

        // En passant
        if (emptied.size() == 2 && filled.size() == 1
                && replaced.isEmpty()) {
            int[] destination = filled.get(0);
            int[] source = null;
            int pawnCount = 0;

            for (int[] e : emptied) {
                char piece = (char) e[2];
                if (Character.toLowerCase(piece) == 'p') {
                    pawnCount++;
                    if (sameColor(piece, (char) destination[2]))
                        source = e;
                }
            }

            if (pawnCount == 2 && source != null
                    && Character.toLowerCase((char) destination[2]) == 'p') {
                return move(Kind.EN_PASSANT, (char) source[2],
                        changes, source, destination);
            }

            return unknown(changes);
        }

        // Castling
        if (emptied.size() == 2 && filled.size() == 2
                && replaced.isEmpty()) {
            int[] kingFrom = findPiece(emptied, 'k');
            int[] rookFrom = findPiece(emptied, 'r');

            if (kingFrom != null && rookFrom != null
                    && sameColor((char) kingFrom[2], (char) rookFrom[2])) {
                int[] kingTo = findPiece(filled, 'k');
                int[] rookTo = findPiece(filled, 'r');

                if (kingTo != null && rookTo != null
                        && sameColor((char) kingFrom[2], (char) kingTo[2])
                        && sameColor((char) kingFrom[2], (char) rookTo[2])) {
                    return move(Kind.CASTLE, (char) kingFrom[2],
                            changes, kingFrom, kingTo);
                }
            }
        }

        return unknown(changes);
    }

    private static Result move(Kind kind, char piece, int changes,
                               int[] from, int[] to) {
        Side side = Character.isUpperCase(piece)
                ? Side.WHITE : Side.BLACK;

        return new Result(kind, side, changes,
                from[0], from[1], to[0], to[1]);
    }

    private static int[] findPiece(List<int[]> squares, char wanted) {
        for (int[] square : squares) {
            if (Character.toLowerCase((char) square[2]) == wanted)
                return square;
        }
        return null;
    }

    private static boolean sameColor(char a, char b) {
        return Character.isUpperCase(a) == Character.isUpperCase(b);
    }

    private static char norm(char c) {
        return c == 0 ? '.' : c;
    }

    private static boolean validBoard(char[][] board) {
        if (board == null || board.length != 8) return false;
        for (int r = 0; r < 8; r++) {
            if (board[r] == null || board[r].length != 8) return false;
        }
        return true;
    }

    private static Result unknown(int changes) {
        return new Result(Kind.UNKNOWN, null, changes);
    }
}
