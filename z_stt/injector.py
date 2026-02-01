"""Text injection into active window (X11 and Wayland support)."""

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)


def is_wayland() -> bool:
    """Check if running under Wayland."""
    return bool(os.environ.get("WAYLAND_DISPLAY"))


class TextInjector:
    """Inject text into the active window.

    Automatically detects X11 vs Wayland and uses the appropriate tool:
    - X11: xdotool
    - Wayland: wtype or ydotool
    """

    def __init__(self):
        """Initialize text injector."""
        self._backend = self._detect_backend()
        logger.info(f"Text injection backend: {self._backend}")

    def _detect_backend(self) -> str:
        """Detect available text injection backend."""
        if is_wayland():
            # Wayland backends
            if shutil.which("wtype"):
                return "wtype"
            elif shutil.which("ydotool"):
                return "ydotool"
            elif shutil.which("wl-copy"):
                return "wl-clipboard"
            else:
                raise RuntimeError(
                    "No Wayland text injection tool found. "
                    "Install wtype: sudo apt install wtype"
                )
        else:
            # X11 backends
            if shutil.which("xdotool"):
                return "xdotool"
            elif shutil.which("xclip"):
                return "x-clipboard"
            else:
                raise RuntimeError(
                    "No X11 text injection tool found. "
                    "Install xdotool: sudo apt install xdotool"
                )

    def inject(self, text: str) -> bool:
        """Inject text into the active window.

        Args:
            text: Text to type.

        Returns:
            True if successful, False otherwise.
        """
        if not text:
            return True

        try:
            if self._backend == "xdotool":
                return self._inject_xdotool(text)
            elif self._backend == "wtype":
                return self._inject_wtype(text)
            elif self._backend == "ydotool":
                return self._inject_ydotool(text)
            elif self._backend == "wl-clipboard":
                return self._inject_wl_clipboard(text)
            elif self._backend == "x-clipboard":
                return self._inject_x_clipboard(text)
            else:
                return False
        except Exception as e:
            logger.error(f"Text injection failed: {e}")
            # Try clipboard as fallback
            if self._backend not in ("wl-clipboard", "x-clipboard"):
                logger.info("Falling back to clipboard")
                if is_wayland():
                    return self._inject_wl_clipboard(text)
                else:
                    return self._inject_x_clipboard(text)
            return False

    def _inject_xdotool(self, text: str) -> bool:
        """Inject text using xdotool (X11)."""
        # Small delay to ensure window focus
        result = subprocess.run(
            ["xdotool", "type", "--clearmodifiers", "--", text],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"xdotool error: {result.stderr}")
            return False

        logger.debug(f"Injected {len(text)} characters via xdotool")
        return True

    def _inject_wtype(self, text: str) -> bool:
        """Inject text using wtype (Wayland)."""
        result = subprocess.run(
            ["wtype", "--", text],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"wtype error: {result.stderr}")
            return False

        logger.debug(f"Injected {len(text)} characters via wtype")
        return True

    def _inject_ydotool(self, text: str) -> bool:
        """Inject text using ydotool (works on both X11 and Wayland)."""
        result = subprocess.run(
            ["ydotool", "type", "--", text],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"ydotool error: {result.stderr}")
            return False

        logger.debug(f"Injected {len(text)} characters via ydotool")
        return True

    def _inject_wl_clipboard(self, text: str) -> bool:
        """Copy text to clipboard using wl-copy (Wayland)."""
        result = subprocess.run(
            ["wl-copy", "--", text],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"wl-copy error: {result.stderr}")
            return False

        logger.info("Text copied to clipboard (press Ctrl+V to paste)")
        print("\n[Text copied to clipboard - press Ctrl+V to paste]")
        return True

    def _inject_x_clipboard(self, text: str) -> bool:
        """Copy text to clipboard using xclip (X11)."""
        result = subprocess.run(
            ["xclip", "-selection", "clipboard"],
            input=text,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"xclip error: {result.stderr}")
            return False

        logger.info("Text copied to clipboard (press Ctrl+V to paste)")
        print("\n[Text copied to clipboard - press Ctrl+V to paste]")
        return True


def test_inject(text: str) -> bool:
    """Test text injection.

    Args:
        text: Text to inject.

    Returns:
        True if successful.
    """
    print(f"Injecting text: {text!r}")
    print(f"Session type: {'Wayland' if is_wayland() else 'X11'}")
    print("Focus a text field within 3 seconds...")

    import time
    time.sleep(3)

    injector = TextInjector()
    success = injector.inject(text)

    if success:
        print("Success!")
    else:
        print("Failed!")

    return success
