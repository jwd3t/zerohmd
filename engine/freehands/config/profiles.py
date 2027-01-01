"""Built-in VR game control profiles."""

from __future__ import annotations

from freehands.config.models import (
    CameraCurveConfig,
    ControlProfile,
    DspConfig,
    GestureConfig,
)


def get_builtin_profiles() -> dict[str, ControlProfile]:
    """Return curated profiles covering major VR game archetypes."""
    return {
        "Sandbox / Solo-Manos": ControlProfile(
            name="Sandbox / Solo-Manos",
            description=(
                "Perfil equilibrado 100% manos libres (con atajos de teclado opcionales). "
                "Ideal para calibrar, probar el Sandbox 3D, SteamVR Home y juegos de físicas."
            ),
            hybrid_keyboard_enabled=True,
            aerial_joystick_enabled=True,
            controller_profile="knuckles",
            camera_curve=CameraCurveConfig(
                deadzone_deg=3.0,
                max_phys_yaw_deg=28.0,
                max_vr_yaw_deg=105.0,
                max_phys_pitch_deg=22.0,
                max_vr_pitch_deg=75.0,
                exponent=1.45,
                snap_turn_deg=45.0,
            ),
            gestures=GestureConfig(
                trigger_press=0.76,
                trigger_release=0.56,
                grip_press=0.72,
                grip_release=0.52,
                right_stick_snap_turn=True,
                gun_trigger_mode=False,  # Fist = Grip only, Pinch = Trigger only in Sandbox!
            ),
            dsp=DspConfig(pos_min_cutoff=1.2, pos_beta=6.5, rot_min_cutoff=1.5, rot_beta=2.0),
        ),
        "VRChat / Social (Solo-Manos)": ControlProfile(
            name="VRChat / Social (Solo-Manos)",
            description=(
                "100% manos libres sin teclado. Máxima fidelidad en 31 huesos de dedos "
                "(Valve Index), joystick virtual aéreo para caminar y giro suave continuo."
            ),
            hybrid_keyboard_enabled=False,
            aerial_joystick_enabled=True,
            controller_profile="knuckles",
            camera_curve=CameraCurveConfig(
                deadzone_deg=2.5,
                max_phys_yaw_deg=30.0,
                max_vr_yaw_deg=110.0,
                max_phys_pitch_deg=24.0,
                max_vr_pitch_deg=70.0,
                exponent=1.35,
                snap_turn_deg=45.0,
                smooth_turn_dps=95.0,
            ),
            gestures=GestureConfig(
                trigger_press=0.78,
                trigger_release=0.58,
                grip_press=0.74,
                grip_release=0.54,
                right_stick_snap_turn=False,  # Smooth turn for social exploration
                gun_trigger_mode=False,
            ),
            dsp=DspConfig(pos_min_cutoff=1.1, pos_beta=5.5, rot_min_cutoff=1.4, rot_beta=1.8),
        ),
        "Shooter / Half-Life: Alyx (Híbrido)": ControlProfile(
            name="Shooter / Half-Life: Alyx (Híbrido)",
            description=(
                "Máxima estabilidad para apuntar. Manos por webcam (gatillo tipo pistola + agarre) "
                "combinadas con WASD para caminar, Q/E para Snap-Turn 45° y F8/F9 para cámara."
            ),
            hybrid_keyboard_enabled=True,
            aerial_joystick_enabled=False,  # Prevents accidental stick drift while reloading
            controller_profile="knuckles",
            camera_curve=CameraCurveConfig(
                deadzone_deg=4.0,
                max_phys_yaw_deg=26.0,
                max_vr_yaw_deg=95.0,
                max_phys_pitch_deg=20.0,
                max_vr_pitch_deg=70.0,
                exponent=1.60,
                roll_scale=0.35,
                snap_turn_deg=45.0,
            ),
            gestures=GestureConfig(
                trigger_press=0.72,
                trigger_release=0.52,
                grip_press=0.70,
                grip_release=0.50,
                right_stick_snap_turn=True,
                gun_trigger_mode=True,
            ),
            dsp=DspConfig(pos_min_cutoff=0.95, pos_beta=8.0, rot_min_cutoff=1.2, rot_beta=2.2),
        ),
        "Beat Saber / Ritmo (Alta Velocidad)": ControlProfile(
            name="Beat Saber / Ritmo (Alta Velocidad)",
            description=(
                "Latencia mínima para cortes rápidos. Filtro One Euro agresivo en velocidad, "
                "alcance amplificado y cámara casi fija mirando al frente."
            ),
            hybrid_keyboard_enabled=True,
            aerial_joystick_enabled=False,
            controller_profile="knuckles",
            camera_curve=CameraCurveConfig(
                deadzone_deg=6.0,
                max_phys_yaw_deg=30.0,
                max_vr_yaw_deg=35.0,
                max_phys_pitch_deg=25.0,
                max_vr_pitch_deg=30.0,
                exponent=1.20,
                roll_scale=0.50,
                pos_scale=(1.35, 1.35, 1.0),
            ),
            gestures=GestureConfig(
                trigger_press=0.82,
                trigger_release=0.62,
                grip_press=0.85,
                grip_release=0.65,
                gun_trigger_mode=False,
            ),
            dsp=DspConfig(pos_min_cutoff=2.4, pos_beta=18.0, rot_min_cutoff=2.8, rot_beta=6.0),
            workspace_scale_override=(1.90, 1.75, 1.50),
        ),
    }
