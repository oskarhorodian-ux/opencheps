package com.opencheps.automation;

import android.accessibilityservice.AccessibilityService;
import android.accessibilityservice.GestureDescription;
import android.graphics.Path;
import android.graphics.Rect;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;

import java.util.concurrent.atomic.AtomicBoolean;

/**
 * User-authorized touch bridge. It is intentionally inert until a future UI
 * control explicitly enables bot mode. It only accepts moves while a known
 * chess app is foregrounded and the caller confirms bot-mode intent.
 */
public class ChessTapAccessibilityService extends AccessibilityService {
    private static volatile ChessTapAccessibilityService instance;
    private static final Handler MAIN = new Handler(Looper.getMainLooper());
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

    @Override public void onInterrupt() {
        moveInProgress.set(false);
    }

    @Override public void onDestroy() {
        if (instance == this) instance = null;
        moveInProgress.set(false);
        super.onDestroy();
    }

    public static boolean isEnabled() {
        return instance != null;
    }

    /**
     * Performs a two-square move using current screen coordinates.
     * Caller must pass botModeConfirmed=true only after the user explicitly
     * enabled automation for a match against a computer opponent.
     */
    public static boolean performMove(Rect board, int fromFile, int fromRank,
                                      int toFile, int toRank, boolean whiteAtBottom,
                                      boolean botModeConfirmed) {
        ChessTapAccessibilityService service = instance;
        if (service == null || board == null || !botModeConfirmed) return false;
        if (Build.VERSION.SDK_INT < 24) return false;
        if (fromFile < 0 || fromFile > 7 || toFile < 0 || toFile > 7
                || fromRank < 0 || fromRank > 7 || toRank < 0 || toRank > 7) return false;

        ChessPlatformProfile profile = ChessPlatformProfile.fromPackage(service.foregroundPackage);
        if (profile == null || !profile.supportsUserEnabledBotAutomation()) return false;
        if (board.width() < 80 || board.height() < 80) return false;
        if (!service.moveInProgress.compareAndSet(false, true)) return false;

        int startX = board.left + (int) ((fromFile + 0.5f) * board.width() / 8f);
        int startY = whiteAtBottom
                ? board.bottom - (int) ((fromRank + 0.5f) * board.height() / 8f)
                : board.top + (int) ((fromRank + 0.5f) * board.height() / 8f);
        int endX = board.left + (int) ((toFile + 0.5f) * board.width() / 8f);
        int endY = whiteAtBottom
                ? board.bottom - (int) ((toRank + 0.5f) * board.height() / 8f)
                : board.top + (int) ((toRank + 0.5f) * board.height() / 8f);

        service.tap(startX, startY, () -> MAIN.postDelayed(
                () -> service.tap(endX, endY, () -> service.moveInProgress.set(false)),
                140));
        return true;
    }

    private void tap(int x, int y, Runnable completion) {
        if (Build.VERSION.SDK_INT < 24) {
            moveInProgress.set(false);
            return;
        }
        Path path = new Path();
        path.moveTo(x, y);
        GestureDescription gesture = new GestureDescription.Builder()
                .addStroke(new GestureDescription.StrokeDescription(path, 0, 70))
                .build();
        boolean accepted = dispatchGesture(gesture,
                new GestureResultCallback() {
                    @Override public void onCompleted(GestureDescription g) {
                        if (completion != null) completion.run();
                    }
                    @Override public void onCancelled(GestureDescription g) {
                        moveInProgress.set(false);
                    }
                }, null);
        if (!accepted) moveInProgress.set(false);
    }
}
