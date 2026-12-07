package com.opencheps.automation;

/** Supported native chess clients. Browser automation is intentionally not enabled. */
public enum ChessPlatformProfile {
    CHESS_COM("com.chess", "Chess.com"),
    LICHESS("org.lichess.mobileapp", "Lichess");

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
