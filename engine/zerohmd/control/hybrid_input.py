"""Global non-blocking keyboard + mouse listener for Desk Mode VR camera look, WASD & hotkeys."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass


@dataclass(slots=True)
class HybridInputState:
    move_x: float = 0.0
    move_y: float = 0.0
    mouse_dx: float = 0.0
    mouse_dy: float = 0.0
    mouse_look_active: bool = False
    crouch_held: bool = False
    sprint_held: bool = False
    snap_turn_delta: int = 0  # Consumed once per poll
    recenter_requested: bool = False
    clutch_toggled: bool = False
    pause_toggled: bool = False


class HybridInputListener:
    """Listens globally for WASD, Q/E, C crouch, Right-Click / F7 Mouse-Look, F8/F9/F10."""

    def __init__(self, hybrid_locomotion_enabled: bool = True, mouse_look_enabled: bool = True) -> None:
        self.hybrid_locomotion_enabled = hybrid_locomotion_enabled
        self.mouse_look_enabled = mouse_look_enabled
        self._lock = threading.Lock()
        self._pressed: set[str] = set()
        self._snap_queue: int = 0
        self._recenter_flag: bool = False
        self._clutch_flag: bool = False
        self._pause_flag: bool = False

        self._rmb_down: bool = False
        self._mouse_look_locked: bool = False
        self._last_mouse_xy: tuple[float, float] | None = None
        self._mouse_dx_acc: float = 0.0
        self._mouse_dy_acc: float = 0.0

        self._kb_listener = None
        self._mouse_listener = None

    @property
    def mouse_look_locked(self) -> bool:
        with self._lock:
            return self._mouse_look_locked

    def inject_mouse_delta(self, dx: float, dy: float) -> None:
        """Allow Qt/WebGL viewport mouse drags to feed camera look cleanly too."""
        with self._lock:
            self._mouse_dx_acc += float(dx)
            self._mouse_dy_acc += float(dy)

    def start(self) -> None:
        if self._kb_listener is not None:
            return
        try:
            from pynput import keyboard, mouse

            def _key_id(key: object) -> str | None:
                if hasattr(key, "char") and key.char:
                    return str(key.char).lower()
                if hasattr(key, "name") and key.name:
                    return str(key.name).lower()
                return None

            def _on_press(key: object) -> None:
                kid = _key_id(key)
                if not kid:
                    return
                with self._lock:
                    already = kid in self._pressed
                    self._pressed.add(kid)
                    if not already:
                        if kid == "f7":
                            self._mouse_look_locked = not self._mouse_look_locked
                            self._last_mouse_xy = None
                        elif kid == "f8":
                            self._recenter_flag = True
                        elif kid == "f9":
                            self._clutch_flag = True
                        elif kid == "f10":
                            self._pause_flag = True
                        elif self.hybrid_locomotion_enabled:
                            if kid == "q":
                                self._snap_queue -= 1
                            elif kid == "e":
                                self._snap_queue += 1

            def _on_release(key: object) -> None:
                kid = _key_id(key)
                if not kid:
                    return
                with self._lock:
                    self._pressed.discard(kid)

            def _on_click(x: int, y: int, button: object, pressed: bool) -> None:
                with self._lock:
                    if button == mouse.Button.right:
                        self._rmb_down = bool(pressed)
                        self._last_mouse_xy = (float(x), float(y)) if pressed else None
                    elif button == mouse.Button.middle and pressed:
                        self._mouse_look_locked = not self._mouse_look_locked
                        self._last_mouse_xy = (float(x), float(y))

            def _on_move(x: int, y: int) -> None:
                with self._lock:
                    active = self.mouse_look_enabled and (self._rmb_down or self._mouse_look_locked)
                    if not active:
                        self._last_mouse_xy = (float(x), float(y))
                        return
                    if self._last_mouse_xy is not None:
                        dx = float(x) - self._last_mouse_xy[0]
                        dy = float(y) - self._last_mouse_xy[1]
                        # Clamp single-event spikes (e.g. cursor warp)
                        if abs(dx) < 300.0 and abs(dy) < 300.0:
                            self._mouse_dx_acc += dx
                            self._mouse_dy_acc += dy
                    self._last_mouse_xy = (float(x), float(y))

            self._kb_listener = keyboard.Listener(on_press=_on_press, on_release=_on_release)
            self._kb_listener.daemon = True
            self._kb_listener.start()

            self._mouse_listener = mouse.Listener(on_move=_on_move, on_click=_on_click)
            self._mouse_listener.daemon = True
            self._mouse_listener.start()
        except Exception:
            self._kb_listener = None
            self._mouse_listener = None

    def stop(self) -> None:
        if self._kb_listener is not None:
            with contextlib.suppress(Exception):
                self._kb_listener.stop()
            self._kb_listener = None
        if self._mouse_listener is not None:
            with contextlib.suppress(Exception):
                self._mouse_listener.stop()
            self._mouse_listener = None

    def poll(self) -> HybridInputState:
        with self._lock:
            mx = 0.0
            my = 0.0
            crouch = False
            sprint = False
            if self.hybrid_locomotion_enabled:
                if "d" in self._pressed:
                    mx += 1.0
                if "a" in self._pressed:
                    mx -= 1.0
                if "w" in self._pressed:
                    my += 1.0
                if "s" in self._pressed:
                    my -= 1.0
                if mx != 0.0 and my != 0.0:
                    inv = 0.70710678
                    mx *= inv
                    my *= inv
                crouch = ("c" in self._pressed) or ("ctrl_l" in self._pressed)
                sprint = ("shift" in self._pressed) or ("shift_l" in self._pressed)

            state = HybridInputState(
                move_x=mx,
                move_y=my,
                mouse_dx=self._mouse_dx_acc,
                mouse_dy=self._mouse_dy_acc,
                mouse_look_active=self.mouse_look_enabled and (self._rmb_down or self._mouse_look_locked),
                crouch_held=crouch,
                sprint_held=sprint,
                snap_turn_delta=self._snap_queue,
                recenter_requested=self._recenter_flag,
                clutch_toggled=self._clutch_flag,
                pause_toggled=self._pause_flag,
            )
            self._mouse_dx_acc = 0.0
            self._mouse_dy_acc = 0.0
            self._snap_queue = 0
            self._recenter_flag = False
            self._clutch_flag = False
            self._pause_flag = False
            return state
