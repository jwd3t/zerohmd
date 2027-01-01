#include "virtual_controller.hpp"

#include "shm_reader.hpp"

namespace freehands {

VirtualControllerDevice::VirtualControllerDevice(bool is_right)
    : m_isRight(is_right),
      m_serialNumber(is_right ? "FH_KNUCKLES_RIGHT_001" : "FH_KNUCKLES_LEFT_001") {
    m_lastPose.poseIsValid = true;
    m_lastPose.result = vr::TrackingResult_Running_OK;
    m_lastPose.deviceIsConnected = true;
    m_lastPose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
    m_lastPose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};
    m_lastPose.qRotation = {1.0, 0.0, 0.0, 0.0};
    m_lastPose.vecPosition[0] = is_right ? 0.24 : -0.24;
    m_lastPose.vecPosition[1] = 1.31;
    m_lastPose.vecPosition[2] = -0.36;

    for (auto& b : m_defaultBones) {
        b.position = {0.0f, 0.0f, 0.0f, 1.0f};
        b.orientation = {1.0f, 0.0f, 0.0f, 0.0f};
    }
}

vr::EVRInitError VirtualControllerDevice::Activate(uint32_t unObjectId) {
    m_objectId = unObjectId;
    m_props = vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);

    auto* props = vr::VRProperties();
    props->SetStringProperty(m_props, vr::Prop_ModelNumber_String, "Free-Hands Knuckles");
    props->SetStringProperty(m_props, vr::Prop_ManufacturerName_String, "FreeHands");
    props->SetStringProperty(m_props, vr::Prop_ControllerType_String, "knuckles");
    props->SetStringProperty(
        m_props,
        vr::Prop_InputProfilePath_String,
        "{indexcontroller}/input/index_controller_profile.json"
    );
    props->SetStringProperty(
        m_props,
        vr::Prop_RenderModelName_String,
        m_isRight ? "{indexcontroller}valve_controller_knu_1_0_right"
                  : "{indexcontroller}valve_controller_knu_1_0_left"
    );
    props->SetInt32Property(
        m_props,
        vr::Prop_ControllerRoleHint_Int32,
        m_isRight ? vr::TrackedControllerRole_RightHand : vr::TrackedControllerRole_LeftHand
    );
    props->SetInt32Property(m_props, vr::Prop_ControllerHandSelectionPriority_Int32, 100);
    props->SetBoolProperty(m_props, vr::Prop_Identifiable_Bool, false);

    auto* input = vr::VRDriverInput();
    input->CreateScalarComponent(
        m_props, "/input/trigger/value", &m_triggerVal, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
    );
    input->CreateBooleanComponent(m_props, "/input/trigger/click", &m_triggerClick);
    input->CreateBooleanComponent(m_props, "/input/trigger/touch", &m_triggerTouch);

    input->CreateScalarComponent(
        m_props, "/input/grip/value", &m_gripVal, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
    );
    input->CreateScalarComponent(
        m_props, "/input/grip/force", &m_gripForce, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
    );
    input->CreateBooleanComponent(m_props, "/input/grip/touch", &m_gripTouch);

    input->CreateScalarComponent(
        m_props, "/input/thumbstick/x", &m_stickX, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
    );
    input->CreateScalarComponent(
        m_props, "/input/thumbstick/y", &m_stickY, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
    );
    input->CreateBooleanComponent(m_props, "/input/thumbstick/click", &m_stickClick);
    input->CreateBooleanComponent(m_props, "/input/thumbstick/touch", &m_stickTouch);

    input->CreateScalarComponent(
        m_props, "/input/trackpad/x", &m_trackpadX, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
    );
    input->CreateScalarComponent(
        m_props, "/input/trackpad/y", &m_trackpadY, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedTwoSided
    );
    input->CreateScalarComponent(
        m_props, "/input/trackpad/force", &m_trackpadForce, vr::VRScalarType_Absolute, vr::VRScalarUnits_NormalizedOneSided
    );
    input->CreateBooleanComponent(m_props, "/input/trackpad/touch", &m_trackpadTouch);

    input->CreateBooleanComponent(m_props, "/input/a/click", &m_aClick);
    input->CreateBooleanComponent(m_props, "/input/a/touch", &m_aTouch);
    input->CreateBooleanComponent(m_props, "/input/b/click", &m_bClick);
    input->CreateBooleanComponent(m_props, "/input/b/touch", &m_bTouch);
    input->CreateBooleanComponent(m_props, "/input/system/click", &m_sysClick);
    input->CreateBooleanComponent(m_props, "/input/system/touch", &m_sysTouch);

    // Register full 31-bone OpenVR hand skeleton component (also translates to XR_EXT_hand_tracking)
    const char* skel_input_path = m_isRight ? "/input/skeleton/right" : "/input/skeleton/left";
    const char* skel_path = m_isRight ? "/skeleton/hand/right" : "/skeleton/hand/left";
    input->CreateSkeletonComponent(
        m_props,
        skel_input_path,
        skel_path,
        "/pose/raw",
        vr::VRSkeletalTracking_Full,
        m_defaultBones.data(),
        FH_MAX_BONES,
        &m_skeletonHandle
    );

    input->CreateHapticComponent(m_props, "/output/haptic", &m_hapticHandle);
    return vr::VRInitError_None;
}

void VirtualControllerDevice::Deactivate() {
    m_objectId = vr::k_unTrackedDeviceIndexInvalid;
}

void VirtualControllerDevice::DebugRequest(
    const char* /*pchRequest*/, char* pchResponseBuffer, uint32_t unResponseBufferSize
) {
    if (unResponseBufferSize >= 1) {
        pchResponseBuffer[0] = '\0';
    }
}

vr::DriverPose_t VirtualControllerDevice::GetPose() {
    std::lock_guard<std::mutex> lock(m_poseMutex);
    return m_lastPose;
}

void VirtualControllerDevice::updateFromShm(
    const FhControllerState& state, double dt_s, bool engine_active
) {
    if (m_objectId == vr::k_unTrackedDeviceIndexInvalid) {
        return;
    }

    vr::DriverPose_t pose{};
    pose.deviceIsConnected = true;
    pose.poseIsValid = true;
    pose.result = vr::TrackingResult_Running_OK;
    pose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
    pose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};

    if (engine_active && state.connected != 0) {
        const auto ext = extrapolatePose(state.pos, state.rot, state.vel, state.ang_vel, dt_s, 0.028);
        if (!m_smoothInit) {
            m_smoothPos = ext.pos;
            m_smoothRot = ext.rot_wxyz;
            m_smoothInit = true;
        } else {
            constexpr double kStepDt = 1.0 / 90.0;
            const double aPos = expSmoothAlpha(kStepDt, 0.020);
            const double aRot = expSmoothAlpha(kStepDt, 0.024);
            for (int i = 0; i < 3; ++i) {
                m_smoothPos[i] += (ext.pos[i] - m_smoothPos[i]) * aPos;
            }
            m_smoothRot = slerpQuat(m_smoothRot, ext.rot_wxyz, aRot);
        }
        pose.vecPosition[0] = m_smoothPos[0];
        pose.vecPosition[1] = m_smoothPos[1];
        pose.vecPosition[2] = m_smoothPos[2];
        pose.qRotation = {m_smoothRot[0], m_smoothRot[1], m_smoothRot[2], m_smoothRot[3]};
        pose.vecVelocity[0] = state.vel[0];
        pose.vecVelocity[1] = state.vel[1];
        pose.vecVelocity[2] = state.vel[2];
        pose.vecAngularVelocity[0] = state.ang_vel[0];
        pose.vecAngularVelocity[1] = state.ang_vel[1];
        pose.vecAngularVelocity[2] = state.ang_vel[2];
        pose.poseTimeOffset = 0.0;
    } else {
        std::lock_guard<std::mutex> lock(m_poseMutex);
        pose = m_lastPose;
        pose.vecVelocity[0] = pose.vecVelocity[1] = pose.vecVelocity[2] = 0.0;
        pose.vecAngularVelocity[0] = pose.vecAngularVelocity[1] = pose.vecAngularVelocity[2] = 0.0;
    }

    {
        std::lock_guard<std::mutex> lock(m_poseMutex);
        m_lastPose = pose;
    }
    vr::VRServerDriverHost()->TrackedDevicePoseUpdated(m_objectId, pose, sizeof(vr::DriverPose_t));

    if (!engine_active || state.connected == 0) {
        return;
    }

    auto* input = vr::VRDriverInput();
    const uint32_t b = state.buttons;
    input->UpdateScalarComponent(m_triggerVal, state.trigger, 0.0);
    input->UpdateBooleanComponent(m_triggerClick, (b & FH_BTN_TRIGGER_CLICK) != 0, 0.0);
    input->UpdateBooleanComponent(m_triggerTouch, (b & FH_BTN_TRIGGER_TOUCH) != 0, 0.0);

    input->UpdateScalarComponent(m_gripVal, state.grip, 0.0);
    input->UpdateScalarComponent(m_gripForce, state.grip > 0.7f ? (state.grip - 0.7f) / 0.3f : 0.0f, 0.0);
    input->UpdateBooleanComponent(m_gripTouch, (b & FH_BTN_GRIP_TOUCH) != 0, 0.0);

    input->UpdateScalarComponent(m_stickX, state.thumbstick_x, 0.0);
    input->UpdateScalarComponent(m_stickY, state.thumbstick_y, 0.0);
    input->UpdateBooleanComponent(m_stickClick, (b & FH_BTN_THUMBSTICK_CLICK) != 0, 0.0);
    input->UpdateBooleanComponent(m_stickTouch, (b & FH_BTN_THUMBSTICK_TOUCH) != 0, 0.0);

    input->UpdateScalarComponent(m_trackpadX, state.trackpad_x, 0.0);
    input->UpdateScalarComponent(m_trackpadY, state.trackpad_y, 0.0);
    input->UpdateScalarComponent(m_trackpadForce, 0.0f, 0.0);
    input->UpdateBooleanComponent(m_trackpadTouch, (b & FH_BTN_TRACKPAD_TOUCH) != 0, 0.0);

    input->UpdateBooleanComponent(m_aClick, (b & FH_BTN_A_CLICK) != 0, 0.0);
    input->UpdateBooleanComponent(m_aTouch, (b & FH_BTN_A_TOUCH) != 0, 0.0);
    input->UpdateBooleanComponent(m_bClick, (b & FH_BTN_B_CLICK) != 0, 0.0);
    input->UpdateBooleanComponent(m_bTouch, (b & FH_BTN_B_TOUCH) != 0, 0.0);
    input->UpdateBooleanComponent(m_sysClick, (b & FH_BTN_SYSTEM_CLICK) != 0, 0.0);
    input->UpdateBooleanComponent(m_sysTouch, (b & FH_BTN_SYSTEM_TOUCH) != 0, 0.0);

    if (state.skeleton_valid != 0 && m_skeletonHandle != vr::k_ulInvalidInputComponentHandle) {
        const double aBone = expSmoothAlpha(1.0 / 90.0, 0.024);
        for (int i = 0; i < FH_MAX_BONES; ++i) {
            const auto& src = state.bones[i];
            if (!m_bonesSmoothInit) {
                m_smoothBones[i].position = {src.pos[0], src.pos[1], src.pos[2], src.pos[3]};
                m_smoothBones[i].orientation = {src.rot[0], src.rot[1], src.rot[2], src.rot[3]};
            } else {
                auto& dst = m_smoothBones[i];
                for (int k = 0; k < 3; ++k) {
                    dst.position.v[k] = static_cast<float>(
                        dst.position.v[k] + (src.pos[k] - dst.position.v[k]) * aBone
                    );
                }
                dst.position.v[3] = 1.0f;
                const auto qCur = std::array<double, 4>{
                    dst.orientation.w, dst.orientation.x, dst.orientation.y, dst.orientation.z
                };
                const auto qTgt = std::array<double, 4>{src.rot[0], src.rot[1], src.rot[2], src.rot[3]};
                const auto qNext = slerpQuat(qCur, qTgt, aBone);
                dst.orientation = {
                    static_cast<float>(qNext[0]),
                    static_cast<float>(qNext[1]),
                    static_cast<float>(qNext[2]),
                    static_cast<float>(qNext[3]),
                };
            }
        }
        m_bonesSmoothInit = true;
        input->UpdateSkeletonComponent(
            m_skeletonHandle, vr::VRSkeletalMotionRange_WithoutController, m_smoothBones.data(), FH_MAX_BONES
        );
        input->UpdateSkeletonComponent(
            m_skeletonHandle, vr::VRSkeletalMotionRange_WithController, m_smoothBones.data(), FH_MAX_BONES
        );
    }
}

} // namespace freehands
