package com.opencheps.automation;

/**
 * Package-specific screen profiles for supported chess clients.
 * Coordinates are never hard-coded: the board detector supplies the live bounds.
 */
public enum ChessPlatformProfile {
    CHESS_COM("com.chess", "Chess.com"),
    LICHESS("org.lichess.mobileapp", "Lichess"),
    GENERIC("", "Generic chess UI");

    public final String packageName;
    public final String displayName;

    ChessPlatformProfile(String packageName, String displayName) {
        this.packageName = packageName;
        this.displayName = displayName;
    }

    public static ChessPlatformProfile fromPackage(String packageName) {
        if (packageName == null) return null;
        for (ChessPlatformProfile profile : values()) {
            if (!profile.packageName.isEmpty() && profile.packageName.equals(packageName)) {
                return profile;
            }
        }
        // Browser-based chess sites are deliberately not auto-clicked by default.
        return null;
    }

    public boolean supportsUserEnabledBotAutomation() {
        return this == CHESS_COM || this == LICHESS;
    }
}
