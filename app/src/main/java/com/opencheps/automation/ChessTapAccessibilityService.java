package com.opencheps.automation;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.graphics.Path;
import android.graphics.Rect;
import android.os.Build;
import android.view.accessibility.AccessibilityEvent;
import java.util.concurrent.atomic.AtomicBoolean;

/** User-enabled touch bridge restricted to supported native chess apps. */
public class ChessTapAccessibilityService extends AccessibilityService {
    private static volatile ChessTapAccessibilityService instance;
    private final AtomicBoolean moveInProgress = new AtomicBoolean(false);
    private volatile String foregroundPackage;

    @Override public void onServiceConnected() {
        super.onServiceConnected();
        instance = this;
    }

    @Override public void onAccessibilityEvent(AccessibilityEvent event) {
        if (event == null) return;
        CharSequence pkg = event.getPackageName();
        if (pkg != null) foregroundPackage = pkg.toString();
    }

    @Override public void onInterrupt() { moveInProgress.set(false); }

    @Override public void onDestroy() {
        if (instance == this) instance = null;
        moveInProgress.set(false);
        super.onDestroy();
    }

    public static boolean isEnabled() { return instance != null; }

    public static boolean performMove(Rect board, int fromFile, int fromRank,
            int toFile, int toRank, boolean whiteAtBottom, boolean userConfirmedBotGame) {
        ChessTapAccessibilityService s = instance;
        if (s == null || board == null || !userConfirmedBotGame || Build.VERSION.SDK_INT < 24) return false;
        if (ChessPlatformProfile.fromPackage(s.foregroundPackage) == null) return false;
        if (board.width() < 160 || board.height() < 160) return false;
        if (fromFile < 0 || fromFile > 7 || toFile < 0 || toFile > 7
                || fromRank < 0 || fromRank > 7 || toRank < 0 || toRank > 7) return false;
        if (!s.moveInProgress.compareAndSet(false, true)) return false;

        int screenFromFile = whiteAtBottom ? fromFile : 7 - fromFile;
        int screenToFile = whiteAtBottom ? toFile : 7 - toFile;
        int sx = board.left + (int)((screenFromFile + .5f) * board.width() / 8f);
        int sy = whiteAtBottom
                ? board.bottom - (int)((fromRank + .5f) * board.height() / 8f)
                : board.top + (int)((fromRank + .5f) * board.height() / 8f);
        int ex = board.left + (int)((screenToFile + .5f) * board.width() / 8f);
        int ey = whiteAtBottom
                ? board.bottom - (int)((toRank + .5f) * board.height() / 8f)
                : board.top + (int)((toRank + .5f) * board.height() / 8f);

        s.tap(sx, sy, () -> s.tap(ex, ey, () -> s.moveInProgress.set(false)));
        return true;
    }

    private void tap(int x, int y, Runnable done) {
        Path path = new Path();
        path.moveTo(x, y);
        GestureDescription gesture = new GestureDescription.Builder()
                .addStroke(new GestureDescription.StrokeDescription(path, 0, 75)).build();
        boolean accepted = dispatchGesture(gesture, new GestureResultCallback() {
            @Override public void onCompleted(GestureDescription g) { if (done != null) done.run(); }
            @Override public void onCancelled(GestureDescription g) { moveInProgress.set(false); }
        }, null);
        if (!accepted) moveInProgress.set(false);
    }
}
