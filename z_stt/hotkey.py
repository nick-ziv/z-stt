"""Global hotkey detection using evdev (Wayland-compatible)."""

import logging
import select
from threading import Event, Lock, Thread
from typing import Callable, Optional

from evdev import InputDevice, categorize, ecodes, list_devices

logger = logging.getLogger(__name__)


def find_all_keyboard_devices(required_keys: list[str] | None = None) -> list[str]:
    """Find all keyboard devices that have the required keys.

    Args:
        required_keys: List of key names that must be present.

    Returns:
        List of device paths that have all required keys.
    """
    if required_keys is None:
        required_keys = ["KEY_LEFTCTRL", "KEY_LEFTSHIFT", "KEY_SPACE"]

    devices = []

    for device_path in list_devices():
        try:
            device = InputDevice(device_path)
            caps = device.capabilities(verbose=True)

            # Check if device has key events
            if ("EV_KEY", ecodes.EV_KEY) not in caps:
                continue

            # Get all key names this device supports
            key_caps = caps.get(("EV_KEY", ecodes.EV_KEY), [])
            key_names = set(
                k[0] if isinstance(k, tuple) else k
                for k in key_caps
                if isinstance(k[0] if isinstance(k, tuple) else k, str)
            )

            # Check if device has ALL required keys
            has_all_required = all(k in key_names for k in required_keys)

            if has_all_required:
                devices.append(device_path)
                logger.debug(f"Found candidate device: {device.name} at {device_path}")

        except (PermissionError, OSError) as e:
            logger.debug(f"Cannot access {device_path}: {e}")

    return devices


class HotkeyListener:
    """Listen for global hotkey combinations using evdev.

    Listens on ALL devices that have the required keys simultaneously.
    Works on Wayland by reading directly from /dev/input.
    Requires user to be in 'input' group or elevated permissions.
    """

    def __init__(
        self,
        keys: list[str],
        on_press: Callable[[], None],
        on_release: Callable[[], None],
    ):
        """Initialize hotkey listener.

        Args:
            keys: List of evdev key names (e.g., ["KEY_LEFTCTRL", "KEY_SPACE"]).
            on_press: Callback when all hotkey keys are pressed.
            on_release: Callback when any hotkey key is released.
        """
        self.keys = keys
        self.on_press = on_press
        self.on_release = on_release

        self._devices: list[InputDevice] = []
        self._thread: Optional[Thread] = None
        self._stop_event = Event()
        self._pressed_keys: set[str] = set()
        self._pressed_lock = Lock()
        self._hotkey_active = False

        # Convert key names to codes
        self._key_codes = {}
        for key_name in keys:
            code = getattr(ecodes, key_name, None)
            if code is None:
                raise ValueError(f"Unknown key: {key_name}")
            self._key_codes[code] = key_name

    def start(self) -> None:
        """Start listening for hotkeys in a background thread."""
        if self._thread is not None:
            return

        # Find ALL devices that have the keys we need
        device_paths = find_all_keyboard_devices(self.keys)
        if not device_paths:
            raise RuntimeError(
                "No keyboard device found. "
                "Make sure you are in the 'input' group: sudo usermod -a -G input $USER"
            )

        # Open all devices
        for device_path in device_paths:
            try:
                device = InputDevice(device_path)
                self._devices.append(device)
                logger.info(f"Listening on: {device.name}")
            except PermissionError:
                logger.warning(f"Cannot access {device_path}, skipping")

        if not self._devices:
            raise RuntimeError(
                "Cannot access any keyboard devices. "
                "Add yourself to 'input' group: sudo usermod -a -G input $USER"
            )

        logger.info(f"Hotkey: {' + '.join(self.keys)}")
        logger.info(f"Listening on {len(self._devices)} device(s)")

        self._stop_event.clear()
        self._thread = Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop listening for hotkeys."""
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

        for device in self._devices:
            try:
                device.close()
            except Exception:
                pass
        self._devices = []

    def _listen_loop(self) -> None:
        """Main event loop - uses select() to listen on multiple devices."""
        try:
            # Create a dict mapping file descriptors to devices
            fd_to_device = {dev.fd: dev for dev in self._devices}

            while not self._stop_event.is_set():
                # Use select to wait for events on any device
                r, _, _ = select.select(fd_to_device.keys(), [], [], 0.1)

                for fd in r:
                    device = fd_to_device[fd]
                    for event in device.read():
                        self._handle_event(event)

        except Exception as e:
            if not self._stop_event.is_set():
                logger.error(f"Hotkey listener error: {e}")

    def _handle_event(self, event) -> None:
        """Handle a single input event."""
        if event.type != ecodes.EV_KEY:
            return

        key_event = categorize(event)
        key_code = event.code
        key_name = self._key_codes.get(key_code)

        if key_name is None:
            return

        with self._pressed_lock:
            # Key pressed
            if key_event.keystate in (key_event.key_down, key_event.key_hold):
                self._pressed_keys.add(key_name)

                # Check if all hotkey keys are pressed
                if not self._hotkey_active and self._pressed_keys >= set(self.keys):
                    self._hotkey_active = True
                    logger.debug("Hotkey pressed")
                    try:
                        self.on_press()
                    except Exception as e:
                        logger.error(f"on_press callback error: {e}")

            # Key released
            elif key_event.keystate == key_event.key_up:
                self._pressed_keys.discard(key_name)

                # If hotkey was active and any key is released
                if self._hotkey_active and key_name in self.keys:
                    self._hotkey_active = False
                    logger.debug("Hotkey released")
                    try:
                        self.on_release()
                    except Exception as e:
                        logger.error(f"on_release callback error: {e}")


def test_hotkey(keys: list[str]) -> None:
    """Test hotkey detection.

    Args:
        keys: List of key names to listen for.
    """
    print(f"Testing hotkey: {' + '.join(keys)}")
    print("Press the hotkey combination to test. Ctrl+C to exit.")

    def on_press():
        print(">>> HOTKEY PRESSED")

    def on_release():
        print(">>> HOTKEY RELEASED")

    listener = HotkeyListener(keys, on_press, on_release)

    try:
        listener.start()
        # Keep running until interrupted
        import time
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        listener.stop()
