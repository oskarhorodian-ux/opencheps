package com.opencheps.capture;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Bitmap;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.util.DisplayMetrics;
import android.util.Log;
import android.view.WindowManager;

import androidx.annotation.Nullable;
import androidx.core.app.NotificationCompat;

import com.opencheps.R;
import com.opencheps.automation.ChessTapAccessibilityService;
import com.opencheps.engine.StockfishEngine;
import com.opencheps.overlay.ArrowOverlayView;
import com.opencheps.overlay.FloatingPanel;
import com.opencheps.overlay.OverlayService;
import com.opencheps.util.Prefs;
import com.opencheps.util.Side;
import com.opencheps.vision.BoardDetector;
import com.opencheps.vision.FenBuilder;
import com.opencheps.vision.MoveAnalyzer;
import com.opencheps.vision.PieceClassifier;
import com.letitchessify.offline.DigitalBoardRecognizer;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class ScreenCaptureService extends Service {

    private static final String TAG = "OC/Capture";
    private static final String CHANNEL_ID = "opencheps_capture";

    public static final String EXTRA_RESULT_CODE = "result_code";
    public static final String EXTRA_RESULT_DATA = "result_data";
    public static final String EXTRA_USER_SIDE   = "user_side";
    public static final String ACTION_STOP       = "com.opencheps.STOP";

    private static final int[]   ARROW_COLORS = { 0xFF00C853, 0xFFFFB300, 0xFF29B6F6 };
    private static final float[] ARROW_WIDTHS = { 18f, 13f, 10f };
    private static final long    SAMPLE_PERIOD_MS = 1200;
    private static final int     LOST_BOARD_THRESHOLD = 8;

    private MediaProjection projection;
    private VirtualDisplay   virtualDisplay;
    private ImageReader      reader;
    private HandlerThread    workerThread;
    private Handler          worker;

    private StockfishEngine  engine;
    private boolean engineReady;
    private PieceClassifier  classifier;
    private DigitalBoardRecognizer digitalRecognizer;

    private int captureW, captureH, density;
    private int screenW, screenH;
    private float capToScreenX = 1f, capToScreenY = 1f;
    private volatile boolean busy = false;
    private volatile boolean paused = false;
    private volatile boolean autoMovesEnabled = false;
    private boolean autoReady = false;
    private boolean autoAwaitingOwnMoveApplied = false;
    private boolean autoWaitingForOpponent = false;
    private String autoExpectedPlacement = null;
    private String autoOpponentBaseline = null;
    private String autoCandidatePlacement = null;
    private int autoCandidateRepeats = 0;

    private Side userSide = Side.WHITE;
// Chess game history
private String castlingRights = "KQkq";
private String enPassantSquare = "-";
private int halfmoveClock = 0;
private int fullmoveNumber = 1;
    
    private char[][] confirmedGrid;
    private char[][] candidateGrid;
    private int candidateRepeats;
    private Side observedStm = Side.WHITE;
    private String lastEngineFen = "";
    private String lastDisplayedArrowFen = "";
    private int lostBoardCount = 0;
    private BoardDetector.Board lastKnownBoard;
    private List<ArrowOverlayView.Arrow> currentArrows = new ArrayList<>();

    @Nullable @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && ACTION_STOP.equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }

        startInForeground();

        int resultCode = intent.getIntExtra(EXTRA_RESULT_CODE, 0);
        Intent data = intent.getParcelableExtra(EXTRA_RESULT_DATA);
        String sideStr = intent.getStringExtra(EXTRA_USER_SIDE);
        if (sideStr == null) sideStr = Prefs.userSide(this);
        userSide = "b".equals(sideStr) ? Side.BLACK : Side.WHITE;

        MediaProjectionManager mpm =
                (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
        projection = mpm.getMediaProjection(resultCode, data);
        if (projection == null) {
            Log.e(TAG, "MediaProjection acquisition failed");
            stopSelf();
            return START_NOT_STICKY;
        }
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() { stopSelf(); }
        }, null);

        workerThread = new HandlerThread("oc-worker", Thread.NORM_PRIORITY);
        workerThread.start();
        worker = new Handler(workerThread.getLooper());

        engine = new StockfishEngine();
        classifier = new PieceClassifier();

        worker.post(() -> {
            try {
                digitalRecognizer = new DigitalBoardRecognizer(getApplicationContext());
                panelStatus("Цифровой распознаватель загружен");
            } catch (Exception e) {
                Log.e(TAG, "digital recognizer init failed", e);
                panelStatus("Ошибка загрузки распознавания: " + e.getMessage());
            }
            try {
                engine.start(getApplicationContext());
                engineReady = true;
                panelStatus("Engine ready · playing as " + userSide);
            } catch (Exception e) {
                Log.e(TAG, "engine start failed", e);
                panelStatus("Engine error: " + e.getMessage());
            }
        });

        setupVirtualDisplay();
        wirePanel();
        worker.postDelayed(sampleLoop, 1000);
        panelStatus("Starting as " + userSide);
        return START_STICKY;
    }

    private void wirePanel() {
        new Handler(getMainLooper()).postDelayed(() -> {
            FloatingPanel p = OverlayService.panel();
            if (p != null) {
                p.placeBottomLeft(screenW, screenH);
                p.setUserSide(userSide);
                p.setListener(new FloatingPanel.Listener() {
                    @Override public void onPauseToggle(boolean isPaused) {
                        paused = isPaused;
                        if (isPaused) autoMovesEnabled = false;
                        if (isPaused) {
                            OverlayService.clearAll();
                            panelStatus("Paused");
                        } else {
                            lastEngineFen = "";
                            lastDisplayedArrowFen = "";
                            candidateGrid = null;
                            candidateRepeats = 0;
                            if (worker != null) worker.post(() -> drainReader());
                            panelStatus("Resumed");
                        }
                    }

                    @Override public void onStop() { autoMovesEnabled = false; stopSelf(); }
                    @Override public void onAutoMoveToggle(boolean enabled) {
                        autoMovesEnabled = enabled;
                        autoReady = enabled;
                        if (enabled) lastEngineFen = "";
                        autoAwaitingOwnMoveApplied = false;
                        autoWaitingForOpponent = false;
                        autoExpectedPlacement = null;
                        autoOpponentBaseline = null;
                        autoCandidatePlacement = null;
                        autoCandidateRepeats = 0;
                        panelStatus(enabled
                                ? "AUTO: подтверждена игра против бота и ваш ход"
                                : "Автоматические ходы выключены");
                    }
                    @Override public void onRecalibrate() {
                        classifier.reset();
                        resetGameState();
                        OverlayService.clearAll();
                        panelStatus("Recalibrating · show starting position");
                    }
                    @Override public void onSideChange(Side newSide) {
                        userSide = newSide;
                        Prefs.setUserSide(getApplicationContext(),
                                newSide == Side.BLACK ? "b" : "w");
                        if (classifier.isTrained() && classifier.bootstrapSide() != newSide) {
                            classifier.reset();
                            resetGameState();
                            OverlayService.clearAll();
                            panelStatus("Switched to " + newSide + " · recalibrate");
                        } else {
                            lastEngineFen = "";
                            lastDisplayedArrowFen = "";
                            panelStatus("Now playing " + newSide);
                        }
                    }
                });
            }
        }, 400);
    }

    private void resetGameState() {
    confirmedGrid = null;
    candidateGrid = null;
    candidateRepeats = 0;

    lastEngineFen = "";
    lastDisplayedArrowFen = "";

    observedStm = Side.WHITE;

    // Reset chess game history
    castlingRights = "KQkq";
    enPassantSquare = "-";
    halfmoveClock = 0;
    fullmoveNumber = 1;

    currentArrows.clear();
    }

    private final Runnable sampleLoop = new Runnable() {
        @Override public void run() {
            try { if (!paused) sampleOnce(); else drainReader(); }
            catch (Throwable t) { Log.e(TAG, "sample error", t); }
            if (worker != null) worker.postDelayed(this, SAMPLE_PERIOD_MS);
        }
    };

    private void drainReader() {
        if (reader == null) return;
        while (true) {
            Image im;
            try { im = reader.acquireNextImage(); }
            catch (Exception e) { break; }
            if (im == null) break;
            im.close();
        }
    }

    private void sampleOnce() {
        if (busy || reader == null) return;
        Image img;
        try { img = reader.acquireLatestImage(); }
        catch (Exception e) { return; }
        if (img == null) return;
        busy = true;
        Bitmap bmp = null;
        try {
            bmp = imageToBitmap(img);
            img.close();
            img = null;

            DigitalBoardRecognizer.Result digital = null;
            if (digitalRecognizer != null) {
                try {
                    digital = digitalRecognizer.recognize(bmp, userSide == Side.BLACK);
                } catch (Throwable t) {
                    Log.e(TAG, "digital recognition failed", t);
                    panelStatus("Ошибка распознавания доски");
                }
            }
            // Keep the legacy detector as a real fallback even when the ONNX
            // recognizer is initialized but cannot classify this board/theme.
            // Previously, merely initializing DigitalBoardRecognizer disabled
            // BoardDetector completely, so one ONNX miss meant "no board".
            BoardDetector.Board board = digital != null
                    ? new BoardDetector.Board(digital.getLeft(), digital.getTop(), digital.getSide(), digital.getConfidence())
                    : BoardDetector.locate(bmp);

            if (board == null) {
                lostBoardCount++;
                if (lostBoardCount < LOST_BOARD_THRESHOLD) {
                    if (lostBoardCount == 1) panelStatus("Looking for board…");
                    return;
                }
                panelStatus(digitalRecognizer == null
                        ? "Не загружен цифровой распознаватель"
                        : "Не удалось распознать доску · проверьте, чтобы она целиком помещалась на экране");
                OverlayService.clearAll();
                return;
            }
            lostBoardCount = 0;
            lastKnownBoard = board;
            Rect screenBounds = boardBoundsOnScreen(board);
            OverlayService.setBoardBounds(screenBounds);

            if (!engineReady) {
                panelStatus("Доска распознана · жду запуска движка");
                return;
            }

            if (digital != null) {
                String[] parts = digital.getFen().trim().split("\\s+");
                if (parts.length >= 6) {
                    parts[1] = userSide == Side.BLACK ? "b" : "w";
                    String fen = String.join(" ", parts);
                    if (!autoTurnAllowsAnalysis(fen, digital.getConfidence())) {
                        if (autoMovesEnabled) panelStatus("AUTO · жду подтверждения изменения позиции");
                        return;
                    }
                    OverlayService.setBoardFrameColor(0x6600C853);
                    panelStatus("Доска распознана · " + digital.getTier() + " · точность "
                            + Math.round(digital.getConfidence() * 100) + "%");
                    if (!fen.equals(lastEngineFen)) {
                        queryEngineAndRenderFromFen(fen, board, digital.getConfidence());
                    } else {
                        repushCurrentArrows(board);
                        panelStatus("Позиция распознана · подсказки готовы");
                    }
                } else {
                    panelStatus("Не удалось собрать позицию для анализа");
                }
                return;
            }

            if (!classifier.isTrained()) {
                boolean ok = classifier.tryBootstrap(bmp, board);
                if (!ok) {
                    panelStatus("Show STARTING position to calibrate");
                    OverlayService.setBoardFrameColor(0x66FFB300);
                    return;
                }
                Side detected = classifier.bootstrapSide();
                if (detected != userSide) {
                    classifier.reset();
                    panelStatus("Board shows " + detected + " — flip or change colour");
                    OverlayService.setBoardFrameColor(0x66D32F2F);
                    return;
                }
                OverlayService.setBoardFrameColor(0x6600C853);
                confirmedGrid = startingGridFor(userSide);
                observedStm = Side.WHITE;
                candidateGrid = null;
                candidateRepeats = 0;
                panelStatus("Calibrated · you play " + userSide);
                if (observedStm == userSide) {
                    queryEngineAndRender(board, bmp);
                } else {
                    panelStatus(observedStm + "'s turn — waiting");
                }
                return;
            }

            char[][] grid = classifier.classifyBoard(bmp, board);
            if (grid == null) return;

            grid = repairWithMoveLogic(confirmedGrid, grid);

            if (gridsEqual(grid, confirmedGrid)) {
                candidateGrid = null;
                candidateRepeats = 0;
                classifier.commitConfirmed(confirmedGrid, bmp, board);

                if (observedStm == userSide && !lastEngineFen.equals(fenOf(confirmedGrid))) {
                    queryEngineAndRender(board, bmp);
                } else if (observedStm == userSide) {
                    repushCurrentArrows(board);
                    panelStatus("Your move (ready)");
                } else {
                    OverlayService.clearArrowsOnly();
                    panelStatus(observedStm + "'s turn — waiting");
                }
                return;
            }

            if (!gridsEqual(grid, candidateGrid)) {
                candidateGrid = grid;
                candidateRepeats = 1;
                panelStatus("Saw change…");
                return;
            }
            candidateRepeats++;

            if (candidateRepeats < 2) {
                panelStatus("Saw change… confirming");
                return;
            }

            MoveAnalyzer.Result m = MoveAnalyzer.analyze(confirmedGrid, grid);
            Log.i(TAG, "Move attempt: kind=" + m.kind + " mover=" + m.mover
                    + " changes=" + m.changeCount);

            if (m.kind == MoveAnalyzer.Kind.UNKNOWN || m.mover == null) {
                if (candidateRepeats >= 5) {
                    char[][] forced = forceValidGrid(grid);
                    if (forced != null) {
                        confirmedGrid = forced;
                        classifier.commitConfirmed(confirmedGrid, bmp, board);
                        observedStm = userSide;
                        candidateGrid = null;
                        candidateRepeats = 0;
                        panelStatus("Forced re-sync");
                        if (observedStm == userSide) queryEngineAndRender(board, bmp);
                    } else {
                        panelStatus("Position unclear · " + m.changeCount + " changed");
                    }
                } else {
                    panelStatus("Unclear change · " + m.changeCount + " sq");
                }
                return;
            }

            FenBuilder.Validation v = FenBuilder.validate(
                    classifier.bootstrapSide() == Side.BLACK ? FenBuilder.flip(grid) : grid);
            if (!v.ok) {
                panelStatus("Position invalid (" + v.reason + ") · keeping previous");
                return;
            }
// Update FEN game history from the detected move
char movedPiece = confirmedGrid[m.fromRow][m.fromFile];
char capturedPiece = confirmedGrid[m.toRow][m.toFile];

int fr = m.fromRow;
int ff = m.fromFile;
int tr = m.toRow;
int tf = m.toFile;

// Convert board coordinates to standard chess orientation
if (classifier.bootstrapSide() == Side.BLACK) {
    fr = 7 - fr;
    ff = 7 - ff;
    tr = 7 - tr;
    tf = 7 - tf;
}

// Update castling rights
if (movedPiece == 'K') {
    castlingRights = castlingRights.replace("K", "").replace("Q", "");
} else if (movedPiece == 'k') {
    castlingRights = castlingRights.replace("k", "").replace("q", "");
}

if (movedPiece == 'R') {
    if (fr == 7 && ff == 0) castlingRights = castlingRights.replace("Q", "");
    if (fr == 7 && ff == 7) castlingRights = castlingRights.replace("K", "");
} else if (movedPiece == 'r') {
    if (fr == 0 && ff == 0) castlingRights = castlingRights.replace("q", "");
    if (fr == 0 && ff == 7) castlingRights = castlingRights.replace("k", "");
}

// Remove castling rights if a rook was captured on its starting square
if (capturedPiece == 'R') {
    if (tr == 7 && tf == 0) castlingRights = castlingRights.replace("Q", "");
    if (tr == 7 && tf == 7) castlingRights = castlingRights.replace("K", "");
} else if (capturedPiece == 'r') {
    if (tr == 0 && tf == 0) castlingRights = castlingRights.replace("q", "");
    if (tr == 0 && tf == 7) castlingRights = castlingRights.replace("k", "");
}

if (castlingRights.isEmpty()) castlingRights = "-";

// En passant target
enPassantSquare = "-";
if (Character.toLowerCase(movedPiece) == 'p' && Math.abs(fr - tr) == 2) {
    int targetRow = (fr + tr) / 2;
    enPassantSquare = "" + (char)('a' + tf) + (8 - targetRow);
}

// Move counters
boolean isPawnMove = Character.toLowerCase(movedPiece) == 'p';
boolean isCapture = capturedPiece != '.' && capturedPiece != 0
        || m.kind == MoveAnalyzer.Kind.EN_PASSANT;

if (isPawnMove || isCapture) {
    halfmoveClock = 0;
} else {
    halfmoveClock++;
}

if (m.mover == Side.BLACK) {
    fullmoveNumber++;
}
            confirmedGrid = grid;
            classifier.commitConfirmed(confirmedGrid, bmp, board);
            observedStm = m.mover == Side.WHITE ? Side.BLACK : Side.WHITE;
            candidateGrid = null;
            candidateRepeats = 0;

            panelStatus(m.mover + " played " + m.kind);

            if (observedStm == userSide) {
                queryEngineAndRender(board, bmp);
            } else {
                OverlayService.clearArrowsOnly();
                currentArrows.clear();
                lastDisplayedArrowFen = "";
                panelStatus(observedStm + "'s turn — waiting");
                panelEval("");
            }
        } catch (Exception e) {
            Log.w(TAG, "loop iter failed: " + e.getMessage(), e);
        } finally {
            if (bmp != null && !bmp.isRecycled()) bmp.recycle();
            if (img != null) try { img.close(); } catch (Exception ignored) {}
            busy = false;
        }
    }

    private char[][] forceValidGrid(char[][] grid) {
        FenBuilder.Validation v = FenBuilder.validate(
                classifier.bootstrapSide() == Side.BLACK ? FenBuilder.flip(grid) : grid);
        return v.ok ? grid : null;
    }


    private boolean autoTurnAllowsAnalysis(String fen, double confidence) {
        if (!autoMovesEnabled) return true;
        if (confidence < 0.80) return false;
        String placement = fen.split("\\s+")[0];
        if (!placement.equals(autoCandidatePlacement)) {
            autoCandidatePlacement = placement;
            autoCandidateRepeats = 1;
            return false;
        }
        autoCandidateRepeats++;
        if (autoCandidateRepeats < 2) return false;
        if (autoAwaitingOwnMoveApplied) {
            if (placement.equals(autoExpectedPlacement)) {
                autoAwaitingOwnMoveApplied = false;
                autoWaitingForOpponent = true;
                autoOpponentBaseline = placement;
                panelStatus("Ваш ход выполнен · жду ход бота");
            }
            return false;
        }
        if (autoWaitingForOpponent) {
            if (placement.equals(autoOpponentBaseline)) return false;
            autoWaitingForOpponent = false;
            autoReady = true;
            panelStatus("Ход бота обнаружен · анализирую ответ");
            return true;
        }
        return autoReady;
    }

    private String applyUciPlacement(String fen, String uci) {
        try {
            String[] fields = fen.trim().split("\\s+");
            if (fields.length < 4 || uci == null || uci.length() != 4) return null;
            String[] rows = fields[0].split("/");
            if (rows.length != 8) return null;
            char[][] b = new char[8][8];
            for (int r = 0; r < 8; r++) {
                int file = 0;
                for (int i = 0; i < rows[r].length(); i++) {
                    char ch = rows[r].charAt(i);
                    if (Character.isDigit(ch)) file += ch - '0';
                    else if (file < 8) b[r][file++] = ch;
                }
                if (file != 8) return null;
            }
            int ff = uci.charAt(0) - 'a', fr = 8 - (uci.charAt(1) - '0');
            int tf = uci.charAt(2) - 'a', tr = 8 - (uci.charAt(3) - '0');
            if (ff < 0 || ff > 7 || tf < 0 || tf > 7 || fr < 0 || fr > 7 || tr < 0 || tr > 7) return null;
            char piece = b[fr][ff];
            if (piece == 0) return null;
            if (Character.toLowerCase(piece) == 'p' && ff != tf && b[tr][tf] == 0) {
                int capturedRow = tr + (Character.isUpperCase(piece) ? 1 : -1);
                if (capturedRow >= 0 && capturedRow < 8) b[capturedRow][tf] = 0;
            }
            b[fr][ff] = 0;
            b[tr][tf] = piece;
            if (Character.toLowerCase(piece) == 'k' && Math.abs(tf - ff) == 2) {
                int rookFrom = tf > ff ? 7 : 0;
                int rookTo = tf > ff ? tf - 1 : tf + 1;
                b[tr][rookTo] = b[tr][rookFrom];
                b[tr][rookFrom] = 0;
            }
            StringBuilder out = new StringBuilder();
            for (int r = 0; r < 8; r++) {
                if (r > 0) out.append('/');
                int empty = 0;
                for (int file = 0; file < 8; file++) {
                    char p = b[r][file];
                    if (p == 0) empty++;
                    else {
                        if (empty > 0) { out.append(empty); empty = 0; }
                        out.append(p);
                    }
                }
                if (empty > 0) out.append(empty);
            }
            return out.toString();
        } catch (Exception e) {
            Log.w(TAG, "AUTO expected-position calculation failed", e);
            return null;
        }
    }

    private void queryEngineAndRenderFromFen(String fen, BoardDetector.Board board, double confidence) {
        lastEngineFen = fen;
        int think = Prefs.thinkMs(getApplicationContext());
        int multiPv = Math.max(1, Math.min(3, Prefs.multiPv(getApplicationContext())));
        panelStatus("Анализирую распознанную позицию…");
        try {
            long t0 = System.currentTimeMillis();
            List<StockfishEngine.Pv> pvs = engine.topMoves(fen, think, multiPv);
            long dt = System.currentTimeMillis() - t0;
            if (pvs.isEmpty()) {
                panelStatus("Для позиции не найден допустимый ход");
                return;
            }
            currentArrows = buildArrows(pvs, board);
            lastDisplayedArrowFen = fen;
            OverlayService.pushArrows(currentArrows, boardBoundsOnScreen(board));
            StockfishEngine.Pv best = pvs.get(0);
            String evalStr = best.mate
                    ? "M" + Math.abs(plyToMate(best.cp))
                    : String.format("%+.2f", best.cp / 100.0);
            panelEval("ЛУЧШИЙ ХОД: " + formatUci(best.uci) + "  ·  оценка " + evalStr);
            if (autoMovesEnabled && autoReady) {
                if (confidence < 0.80 || best.uci == null || best.uci.length() != 4) {
                    autoMovesEnabled = false;
                    autoReady = false;
                    panelStatus("AUTO остановлен · низкая точность или ход с превращением");
                } else {
                    String expected = applyUciPlacement(fen, best.uci);
                    int ff = best.uci.charAt(0) - 'a';
                    int fr = best.uci.charAt(1) - '1';
                    int tf = best.uci.charAt(2) - 'a';
                    int tr = best.uci.charAt(3) - '1';
                    boolean sent = expected != null && ChessTapAccessibilityService.performMove(
                            boardBoundsOnScreen(board), ff, fr, tf, tr,
                            userSide == Side.WHITE, true);
                    if (sent) {
                        autoExpectedPlacement = expected;
                        autoAwaitingOwnMoveApplied = true;
                        autoWaitingForOpponent = false;
                        autoReady = false;
                        panelStatus("Ход отправлен · проверяю изменение доски");
                    } else {
                        autoMovesEnabled = false;
                        autoReady = false;
                        panelStatus("AUTO остановлен · проверьте Chess.com/Lichess и разрешение службы");
                    }
                }
            } else {
                panelStatus("Анализ готов · " + dt + " мс");
            }
        } catch (Exception e) {
            Log.e(TAG, "digital FEN engine query failed", e);
            panelStatus("Ошибка анализа распознанной позиции");
        }
    }

    private void queryEngineAndRender(BoardDetector.Board board, Bitmap currentBitmap) {
        if (confirmedGrid == null) return;
        FenBuilder.Validation v = FenBuilder.validate(
                classifier.bootstrapSide() == Side.BLACK
                        ? FenBuilder.flip(confirmedGrid) : confirmedGrid);
        if (!v.ok) {
            panelStatus("Invalid: " + v.reason);
            return;
        }
        String fen = FenBuilder.build(
        confirmedGrid,
        classifier.bootstrapSide(),
        observedStm,
        castlingRights,
        enPassantSquare,
        halfmoveClock,
        fullmoveNumber
);
        if (fen == null) { panelStatus("FEN build failed"); return; }
        if (fen.equals(lastEngineFen)) {
            repushCurrentArrows(board);
            return;
        }
        lastEngineFen = fen;

        int think = Prefs.thinkMs(getApplicationContext());
        int multiPv = Math.max(1, Math.min(3, Prefs.multiPv(getApplicationContext())));
        panelStatus("Thinking " + think + " ms…");
        try {
            long t0 = System.currentTimeMillis();
            List<StockfishEngine.Pv> pvs = engine.topMoves(fen, think, multiPv);
            long dt = System.currentTimeMillis() - t0;
            if (pvs.isEmpty()) { panelStatus("No legal move"); return; }
            currentArrows = buildArrows(pvs, board);
            lastDisplayedArrowFen = fen;
            OverlayService.pushArrows(currentArrows, boardBoundsOnScreen(board));
            StockfishEngine.Pv best = pvs.get(0);
            String evalStr = best.mate
                    ? "M" + Math.abs(plyToMate(best.cp))
                    : String.format("%+.2f", best.cp / 100.0);
            panelEval("ЛУЧШИЙ ХОД: " + formatUci(best.uci) + "  ·  оценка " + evalStr);
            panelStatus("Your move (" + dt + " ms)");
        } catch (Exception e) {
            Log.w(TAG, "engine query failed", e);
            panelStatus("Engine query failed");
        }
    }

    private void repushCurrentArrows(BoardDetector.Board board) {
        if (currentArrows == null || currentArrows.isEmpty()) return;
        List<ArrowOverlayView.Arrow> rebuilt = rebuildArrowsForNewBounds(board);
        OverlayService.pushArrows(rebuilt, boardBoundsOnScreen(board));
    }

    private List<ArrowOverlayView.Arrow> rebuildArrowsForNewBounds(BoardDetector.Board board) {
        return currentArrows;
    }

    private List<ArrowOverlayView.Arrow> buildArrows(
            List<StockfishEngine.Pv> pvs, BoardDetector.Board board) {
        List<ArrowOverlayView.Arrow> out = new ArrayList<>();
        Side persp = userSide;
        float cellX = board.square * capToScreenX;
        float cellY = board.square * capToScreenY;
        float cellAvg = (cellX + cellY) * 0.5f;
        float ox = board.left * capToScreenX;
        float oy = board.top  * capToScreenY;
        for (int i = 0; i < pvs.size(); i++) {
            String uci = pvs.get(i).uci;
            if (uci == null || uci.length() < 4) continue;
            int fx = uci.charAt(0) - 'a', fy = 8 - (uci.charAt(1) - '0');
            int tx = uci.charAt(2) - 'a', ty = 8 - (uci.charAt(3) - '0');
            if (persp == Side.BLACK) {
                fx = 7 - fx; fy = 7 - fy; tx = 7 - tx; ty = 7 - ty;
            }
            float sx = ox + (fx + 0.5f) * cellX, sy = oy + (fy + 0.5f) * cellY;
            float ex = ox + (tx + 0.5f) * cellX, ey = oy + (ty + 0.5f) * cellY;
            String lbl = (i == 0 ? "★ " : "") + uci;
            float width = Math.max(8f, ARROW_WIDTHS[i] * Math.min(1.5f, cellAvg / 60f));
            out.add(new ArrowOverlayView.Arrow(sx, sy, ex, ey, ARROW_COLORS[i], width, lbl));
        }
        return out;
    }

    private char[][] repairWithMoveLogic(char[][] prev, char[][] curr) {
        if (prev == null || curr == null) return curr;
        char emptiedPiece = 0;
        int emptiedCount = 0, filledCount = 0;
        int[] filledPos = null;
        for (int r = 0; r < 8; r++) {
            for (int f = 0; f < 8; f++) {
                char p = prev[r][f] == 0 ? '.' : prev[r][f];
                char c = curr[r][f] == 0 ? '.' : curr[r][f];
                if (p == c) continue;
                if (p != '.' && c == '.') {
                    if (emptiedCount == 0) emptiedPiece = p;
                    emptiedCount++;
                } else if (p == '.' && c != '.') {
                    filledCount++;
                    filledPos = new int[]{r, f};
                }
            }
        }
        if (emptiedCount == 1 && filledCount == 1 && filledPos != null) {
            char arrived = curr[filledPos[0]][filledPos[1]];
            if (Character.isUpperCase(arrived) == Character.isUpperCase(emptiedPiece)
                    && arrived != emptiedPiece) {
                boolean isPromotion = Character.toLowerCase(emptiedPiece) == 'p'
                        && (filledPos[0] == 0 || filledPos[0] == 7);
                if (!isPromotion) {
                    curr[filledPos[0]][filledPos[1]] = emptiedPiece;
                }
            }
        }
        return curr;
    }

    private String fenOf(char[][] grid) {
        if (grid == null) return "";
        String f = FenBuilder.build(
        grid,
        classifier.bootstrapSide(),
        observedStm,
        castlingRights,
        enPassantSquare,
        halfmoveClock,
        fullmoveNumber
);
        return f == null ? "" : f;
    }

    private boolean gridsEqual(char[][] a, char[][] b) {
        if (a == null || b == null) return false;
        for (int r = 0; r < 8; r++) if (!Arrays.equals(a[r], b[r])) return false;
        return true;
    }

    private char[][] startingGridFor(Side userSide) {
        char[][] base = {
            {'r','n','b','q','k','b','n','r'},
            {'p','p','p','p','p','p','p','p'},
            {'.','.','.','.','.','.','.','.'},
            {'.','.','.','.','.','.','.','.'},
            {'.','.','.','.','.','.','.','.'},
            {'.','.','.','.','.','.','.','.'},
            {'P','P','P','P','P','P','P','P'},
            {'R','N','B','Q','K','B','N','R'},
        };
        if (userSide == Side.BLACK) {
            char[][] o = new char[8][8];
            for (int r = 0; r < 8; r++) for (int f = 0; f < 8; f++) o[r][f] = base[7-r][7-f];
            return o;
        }
        return base;
    }

    private int plyToMate(int cp) { return cp > 0 ? 100000 - cp : -(100000 + cp); }

    private String formatUci(String uci) {
        if (uci == null || uci.length() < 4) return uci == null ? "?" : uci;
        return uci.substring(0, 2) + "→" + uci.substring(2, 4)
                + (uci.length() > 4 ? "=" + Character.toUpperCase(uci.charAt(4)) : "");
    }

    private Rect boardBoundsOnScreen(BoardDetector.Board board) {
        return new Rect(
                Math.round(board.left * capToScreenX),
                Math.round(board.top  * capToScreenY),
                Math.round((board.left + board.side) * capToScreenX),
                Math.round((board.top  + board.side) * capToScreenY));
    }

    private void panelStatus(String s) {
        FloatingPanel p = OverlayService.panel();
        if (p != null) p.setStatus(translateStatus(s));
    }

    private String translateStatus(String s) {
        if (s == null) return "";
        if (s.startsWith("Engine ready")) return "Движок готов · играете за " + sideRu(userSide);
        if (s.startsWith("Engine error")) return "Ошибка движка: " + s.substring("Engine error:".length()).trim();
        if (s.startsWith("Starting as")) return "Запуск · ваш цвет: " + sideRu(userSide);
        if (s.equals("Paused")) return "Пауза";
        if (s.equals("Resumed")) return "Продолжаю анализ";
        if (s.startsWith("Recalibrating")) return "Калибровка · покажите начальную позицию";
        if (s.startsWith("Switched to")) return "Цвет изменён · нужна калибровка";
        if (s.startsWith("Now playing")) return "Ваш цвет: " + sideRu(userSide);
        if (s.startsWith("Looking for board")) return "Ищу шахматную доску…";
        if (s.startsWith("Board lost")) return "Доска не найдена (" + s.replaceAll("[^0-9]", "") + ")";
        if (s.startsWith("Board found")) return "Доска найдена · жду запуска движка";
        if (s.startsWith("Show STARTING")) return "Покажите начальную расстановку для калибровки";
        if (s.startsWith("Board shows")) return "Неверная ориентация доски · измените цвет или переверните её";
        if (s.startsWith("Calibrated")) return "Калибровка завершена · вы играете за " + sideRu(userSide);
        if (s.contains("'s turn — waiting")) return "Ход соперника · жду";
        if (s.equals("Your move (ready)")) return "Ваш ход · подсказки готовы";
        if (s.equals("Saw change…")) return "Обнаружено изменение позиции…";
        if (s.equals("Saw change… confirming")) return "Проверяю изменение позиции…";
        if (s.equals("Forced re-sync")) return "Позиция синхронизирована повторно";
        if (s.startsWith("Position unclear")) return "Не удалось распознать позицию · " + s.substring("Position unclear".length()).trim();
        if (s.startsWith("Unclear change")) return "Неясное изменение · " + s.substring("Unclear change".length()).trim();
        if (s.startsWith("Position invalid")) return "Некорректная позиция · оставляю предыдущую";
        if (s.startsWith("Invalid:")) return "Ошибка позиции: " + s.substring(8).trim();
        if (s.equals("FEN build failed")) return "Не удалось собрать описание позиции";
        if (s.startsWith("Thinking")) return "Анализирую позицию " + s.replace("Thinking", "").trim();
        if (s.equals("No legal move")) return "Допустимых ходов нет";
        if (s.startsWith("Your move (")) return "Ваш ход · расчёт готов " + s.substring("Your move (".length());
        if (s.equals("Engine query failed")) return "Ошибка анализа движком";
        if (s.startsWith("WHITE played")) return "Белые сделали ход";
        if (s.startsWith("BLACK played")) return "Чёрные сделали ход";
        return s;
    }

    private String sideRu(Side side) {
        return side == Side.BLACK ? "чёрных" : "белых";
    }

    private void panelEval(String s) {
        FloatingPanel p = OverlayService.panel();
        if (p != null) p.setEval(s);
    }

    private void setupVirtualDisplay() {
        DisplayMetrics dm = new DisplayMetrics();
        ((WindowManager) getSystemService(WINDOW_SERVICE))
                .getDefaultDisplay().getRealMetrics(dm);
        screenW = dm.widthPixels;
        screenH = dm.heightPixels;

        float maxEdge = Math.max(screenW, screenH);
        float scale = Math.min(1f, 800f / maxEdge);
        captureW = Math.round(screenW * scale);
        captureH = Math.round(screenH * scale);
        density  = dm.densityDpi;
        capToScreenX = (float) screenW / captureW;
        capToScreenY = (float) screenH / captureH;

        Log.i(TAG, "screen=" + screenW + "x" + screenH
                + " capture=" + captureW + "x" + captureH);

        reader = ImageReader.newInstance(captureW, captureH, PixelFormat.RGBA_8888, 4);
        virtualDisplay = projection.createVirtualDisplay(
                "OpenChepsVD", captureW, captureH, density,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                reader.getSurface(), null, worker);
    }

    private Bitmap imageToBitmap(Image image) {
        Image.Plane plane = image.getPlanes()[0];
        ByteBuffer buf = plane.getBuffer();
        int rowStride = plane.getRowStride();
        int pixelStride = plane.getPixelStride();
        int w = image.getWidth();
        int h = image.getHeight();
        int rowPadding = rowStride - pixelStride * w;
        int bitmapW = w + rowPadding / pixelStride;

        Bitmap raw = Bitmap.createBitmap(bitmapW, h, Bitmap.Config.ARGB_8888);
        buf.rewind();
        raw.copyPixelsFromBuffer(buf);
        if (bitmapW != w) {
            Bitmap cropped = Bitmap.createBitmap(raw, 0, 0, w, h);
            raw.recycle();
            return cropped;
        }
        return raw;
    }

    private void startInForeground() {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel ch = new NotificationChannel(
                    CHANNEL_ID, getString(R.string.notif_channel),
                    NotificationManager.IMPORTANCE_LOW);
            nm.createNotificationChannel(ch);
        }
        Intent stopIntent = new Intent(this, ScreenCaptureService.class).setAction(ACTION_STOP);
        PendingIntent stopPi = PendingIntent.getService(this, 1, stopIntent,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification n = new NotificationCompat.Builder(this, CHANNEL_ID)
                .setContentTitle(getString(R.string.notif_title))
                .setContentText(getString(R.string.notif_text))
                .setSmallIcon(R.mipmap.ic_launcher)
                .setOngoing(true)
                .addAction(0, "Остановить", stopPi)
                .build();

        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(7, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION);
        } else {
            startForeground(7, n);
        }
        startService(new Intent(this, com.opencheps.overlay.OverlayService.class));
    }

    @Override public void onDestroy() {
        if (worker != null) worker.removeCallbacksAndMessages(null);
        try { if (engine != null) engine.stop(); } catch (Exception ignored) {}
        if (virtualDisplay != null) virtualDisplay.release();
        if (reader != null) reader.close();
        if (projection != null) projection.stop();
        if (workerThread != null) workerThread.quitSafely();
        stopService(new Intent(this, com.opencheps.overlay.OverlayService.class));
        super.onDestroy();
    }
}
