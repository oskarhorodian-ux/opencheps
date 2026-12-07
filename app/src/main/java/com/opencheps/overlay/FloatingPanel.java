package com.opencheps.overlay;

import android.annotation.SuppressLint;
import android.content.Context;
import android.content.Intent;
import android.provider.Settings;
import android.graphics.PixelFormat;
import android.os.Build;
import android.view.Gravity;
import android.view.LayoutInflater;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import android.widget.ImageButton;
import android.widget.TextView;

import com.opencheps.R;
import com.opencheps.automation.ChessTapAccessibilityService;
import com.opencheps.util.Side;

public class FloatingPanel {

    private final Context ctx;
    private final WindowManager wm;
    private View root;
    private WindowManager.LayoutParams lp;
    private TextView statusTv, evalTv, sideWhiteTv, sideBlackTv;
    private ImageButton toggleBtn, collapseBtn;
    private TextView autoBtn;
    private boolean autoEnabled = false;
    private boolean autoConfirmPending = false;
    private View detailsRow;
    private boolean collapsed = false;
    private boolean paused = false;
    private Side userSide = Side.WHITE;
    private int screenW, screenH;

    public interface Listener {
        void onPauseToggle(boolean paused);
        void onStop();
        void onRecalibrate();
        void onSideChange(Side newSide);
        void onAutoMoveToggle(boolean enabled);
    }
    private Listener listener;

    public FloatingPanel(Context ctx) {
        this.ctx = ctx;
        this.wm = (WindowManager) ctx.getSystemService(Context.WINDOW_SERVICE);
    }

    public void setListener(Listener l) { this.listener = l; }

    @SuppressLint("ClickableViewAccessibility")
    public void attach() {
        if (root != null) return;
        root = LayoutInflater.from(ctx).inflate(R.layout.floating_panel, null);
        statusTv    = root.findViewById(R.id.panelStatus);
        evalTv      = root.findViewById(R.id.panelEval);
        sideWhiteTv = root.findViewById(R.id.sideWhite);
        sideBlackTv = root.findViewById(R.id.sideBlack);
        toggleBtn   = root.findViewById(R.id.panelToggle);
        collapseBtn = root.findViewById(R.id.panelCollapse);
        autoBtn = root.findViewById(R.id.panelAuto);
        detailsRow = root.findViewById(R.id.panelDetails);
        ImageButton stopBtn  = root.findViewById(R.id.panelStop);
        ImageButton recalBtn = root.findViewById(R.id.panelRecal);

        toggleBtn.setOnClickListener(v -> {
            paused = !paused;
            if (paused && autoEnabled) {
                autoEnabled = false;
                autoConfirmPending = false;
                autoBtn.setText("AUTO: ВЫКЛ");
                if (listener != null) listener.onAutoMoveToggle(false);
            }
            toggleBtn.setImageResource(paused
                    ? android.R.drawable.ic_media_play
                    : android.R.drawable.ic_media_pause);
            if (listener != null) listener.onPauseToggle(paused);
        });
        stopBtn.setOnClickListener(v -> {
            if (listener != null) listener.onStop();
        });
        recalBtn.setOnClickListener(v -> {
            disableAutoMode();
            if (listener != null) listener.onRecalibrate();
        });

        autoBtn.setOnClickListener(v -> {
            if (paused && !autoEnabled) {
                setStatus("Сначала возобновите анализ");
                return;
            }
            if (autoEnabled) {
                autoEnabled = false;
                autoConfirmPending = false;
                autoBtn.setText("AUTO: ВЫКЛ");
                autoBtn.setBackgroundResource(R.drawable.panel_btn_alt);
                if (listener != null) listener.onAutoMoveToggle(false);
                setStatus("Автоходы выключены");
                return;
            }
            if (!ChessTapAccessibilityService.isEnabled()) {
                try {
                    Intent settings = new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS);
                    settings.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    ctx.startActivity(settings);
                    setStatus("Включите службу OpenCheps в специальных возможностях");
                } catch (Exception e) {
                    setStatus("Не удалось открыть настройки специальных возможностей");
                }
                return;
            }
            if (!autoConfirmPending) {
                autoConfirmPending = true;
                autoBtn.setText("ПОДТВЕРДИТЬ");
                setStatus("Нажмите ещё раз, только если это игра против бота и сейчас ваш ход");
                return;
            }
            autoConfirmPending = false;
            autoEnabled = true;
            autoBtn.setText("AUTO: ВКЛ");
            autoBtn.setBackgroundResource(R.drawable.panel_btn);
            if (listener != null) listener.onAutoMoveToggle(true);
            setStatus("Автоходы включены · аварийное отключение кнопкой AUTO");
        });
        collapseBtn.setOnClickListener(v -> {
            collapsed = !collapsed;
            detailsRow.setVisibility(collapsed ? View.GONE : View.VISIBLE);
            evalTv.setVisibility(collapsed ? View.GONE : View.VISIBLE);
            collapseBtn.setImageResource(collapsed
                    ? android.R.drawable.arrow_up_float
                    : android.R.drawable.arrow_down_float);
            collapseBtn.setContentDescription(collapsed ? "Развернуть панель" : "Свернуть панель");
            root.requestLayout();
            try { wm.updateViewLayout(root, lp); } catch (Exception ignored) {}
        });
        sideWhiteTv.setOnClickListener(v -> chooseSide(Side.WHITE));
        sideBlackTv.setOnClickListener(v -> chooseSide(Side.BLACK));

        int type = Build.VERSION.SDK_INT >= 26
                ? WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
                : WindowManager.LayoutParams.TYPE_PHONE;
        lp = new WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                type,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                        | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT);
        lp.gravity = Gravity.TOP | Gravity.START;
        lp.x = 16;
        lp.y = 80;

        root.setOnTouchListener(new View.OnTouchListener() {
            float dx, dy; int sx, sy; boolean dragging;
            @Override public boolean onTouch(View v, MotionEvent e) {
                switch (e.getActionMasked()) {
                    case MotionEvent.ACTION_DOWN:
                        dx = e.getRawX(); dy = e.getRawY();
                        sx = lp.x; sy = lp.y;
                        dragging = false;
                        return false;
                    case MotionEvent.ACTION_MOVE:
                        float dist = (float) Math.hypot(e.getRawX() - dx, e.getRawY() - dy);
                        if (dist > 16) {
                            dragging = true;
                            lp.x = sx + (int) (e.getRawX() - dx);
                            lp.y = sy + (int) (e.getRawY() - dy);
                            try { wm.updateViewLayout(root, lp); } catch (Exception ignored) {}
                            return true;
                        }
                        return false;
                    case MotionEvent.ACTION_UP:
                    case MotionEvent.ACTION_CANCEL:
                        return dragging;
                    default:
                        return false;
                }
            }
        });

        try { wm.addView(root, lp); } catch (Exception ignored) {}
        renderSideToggle();
    }

    private void chooseSide(Side s) {
        if (s == userSide) return;
        disableAutoMode();
        userSide = s;
        renderSideToggle();
        if (listener != null) listener.onSideChange(s);
    }

    private void disableAutoMode() {
        autoConfirmPending = false;
        if (!autoEnabled) {
            if (autoBtn != null) autoBtn.setText("AUTO: ВЫКЛ");
            return;
        }
        autoEnabled = false;
        if (autoBtn != null) {
            autoBtn.setText("AUTO: ВЫКЛ");
            autoBtn.setBackgroundResource(R.drawable.panel_btn_alt);
        }
        if (listener != null) listener.onAutoMoveToggle(false);
    }

    private void renderSideToggle() {
        if (sideWhiteTv == null || sideBlackTv == null) return;
        sideWhiteTv.post(() -> {
            if (userSide == Side.WHITE) {
                sideWhiteTv.setBackgroundResource(R.drawable.pill_white);
                sideWhiteTv.setTextColor(0xFF000000);
                sideBlackTv.setBackgroundResource(R.drawable.pill_unselected);
                sideBlackTv.setTextColor(0xFFCCCCCC);
            } else {
                sideBlackTv.setBackgroundResource(R.drawable.pill_black);
                sideBlackTv.setTextColor(0xFFFFFFFF);
                sideWhiteTv.setBackgroundResource(R.drawable.pill_unselected);
                sideWhiteTv.setTextColor(0xFFCCCCCC);
            }
        });
    }

    public void setUserSide(Side s) {
        userSide = s;
        renderSideToggle();
    }

    public void placeBottomLeft(int screenWidth, int screenHeight) {
        this.screenW = screenWidth;
        this.screenH = screenHeight;
        if (root == null || lp == null) return;
        root.post(() -> {
            int h = root.getHeight();
            if (h <= 0) h = 180;
            lp.x = 16;
            lp.y = Math.max(40, screenHeight - h - 200);
            try { wm.updateViewLayout(root, lp); } catch (Exception ignored) {}
        });
    }

    public boolean isPaused() { return paused; }

    public void setStatus(String s) {
        if (statusTv != null) statusTv.post(() -> statusTv.setText(s));
    }

    public void setEval(String s) {
        if (evalTv != null) evalTv.post(() -> evalTv.setText(s == null ? "" : s));
    }

    public void detach() {
        if (root != null) {
            try { wm.removeView(root); } catch (Exception ignored) {}
            root = null;
        }
    }
}
