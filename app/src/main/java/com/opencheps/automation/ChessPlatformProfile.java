package com.opencheps.automation;

/**
 * Explicit allow-list of native chess clients whose board interaction has been
 * designed around a detected 8x8 board. Unknown apps remain analysis-only:
 * this prevents AUTO from tapping arbitrary foreground applications.
 */
public enum ChessPlatformProfile {
    CHESS_COM("com.chess", "Chess.com"),
    LICHESS("org.lichess.mobileapp", "Lichess"),
    CHECKMATE_SPLEND_APPS("com.splendapps.checkmate", "Checkmate! (Splend Apps)");

    public final String packageName;
    public final String displayName;

    ChessPlatformProfile(String packageName, String displayName) {
        this.packageName = packageName;
        this.displayName = displayName;
    }

    public static ChessPlatformProfile fromPackage(String packageName) {
        if (packageName == null) return null;
        for (ChessPlatformProfile profile : values()) {
            if (profile.packageName.equals(packageName)) return profile;
        }
        return null;
    }
}
