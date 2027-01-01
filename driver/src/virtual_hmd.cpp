#include "virtual_hmd.hpp"

#include <cmath>
#include <cstring>

#include "shm_reader.hpp"

namespace freehands {

static constexpr const char* kSettingsSection = "driver_freehands";

VirtualHmdDevice::VirtualHmdDevice() {
    m_lastPose.poseIsValid = true;
    m_lastPose.result = vr::TrackingResult_Running_OK;
    m_lastPose.deviceIsConnected = true;
    m_lastPose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
    m_lastPose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};
    m_lastPose.qRotation = {1.0, 0.0, 0.0, 0.0};
    m_lastPose.vecPosition[0] = 0.0;
    m_lastPose.vecPosition[1] = 1.65;
    m_lastPose.vecPosition[2] = 0.0;
}

vr::EVRInitError VirtualHmdDevice::Activate(uint32_t unObjectId) {
    m_objectId = unObjectId;
    m_props = vr::VRProperties()->TrackedDeviceToPropertyContainer(m_objectId);

    if (auto* settings = vr::VRSettings()) {
        vr::EVRSettingsError err = vr::VRSettingsError_None;
        const int32_t rw = settings->GetInt32(kSettingsSection, "renderWidth", &err);
        if (err == vr::VRSettingsError_None && rw >= 640) m_renderWidth = static_cast<uint32_t>(rw);
        err = vr::VRSettingsError_None;
        const int32_t rh = settings->GetInt32(kSettingsSection, "renderHeight", &err);
        if (err == vr::VRSettingsError_None && rh >= 480) m_renderHeight = static_cast<uint32_t>(rh);
        err = vr::VRSettingsError_None;
        const float hz = settings->GetFloat(kSettingsSection, "displayFrequency", &err);
        if (err == vr::VRSettingsError_None && hz >= 30.0f) m_displayFrequency = hz;
        err = vr::VRSettingsError_None;
        const float ipd = settings->GetFloat(kSettingsSection, "ipdMeters", &err);
        if (err == vr::VRSettingsError_None && ipd >= 0.050f && ipd <= 0.080f) m_ipdMeters = ipd;
        err = vr::VRSettingsError_None;
        const float fov = settings->GetFloat(kSettingsSection, "horizontalFovDeg", &err);
        if (err == vr::VRSettingsError_None && fov >= 60.0f && fov <= 130.0f) m_hfovDeg = fov;
    }

    auto* props = vr::VRProperties();
    props->SetStringProperty(m_props, vr::Prop_ModelNumber_String, "Free-Hands Virtual HMD");
    props->SetStringProperty(m_props, vr::Prop_ManufacturerName_String, "FreeHands");
    props->SetStringProperty(m_props, vr::Prop_RenderModelName_String, "generic_hmd");
    props->SetFloatProperty(m_props, vr::Prop_UserIpdMeters_Float, m_ipdMeters);
    props->SetFloatProperty(m_props, vr::Prop_UserHeadToEyeDepthMeters_Float, 0.0f);
    props->SetFloatProperty(m_props, vr::Prop_DisplayFrequency_Float, m_displayFrequency);
    props->SetFloatProperty(m_props, vr::Prop_SecondsFromVsyncToPhotons_Float, m_secondsFromVsyncToPhotons);
    props->SetUint64Property(m_props, vr::Prop_CurrentUniverseId_Uint64, 2);
    props->SetBoolProperty(m_props, vr::Prop_IsOnDesktop_Bool, false);
    props->SetBoolProperty(m_props, vr::Prop_DisplayDebugMode_Bool, true);

    return vr::VRInitError_None;
}

void VirtualHmdDevice::Deactivate() {
    m_objectId = vr::k_unTrackedDeviceIndexInvalid;
}

void* VirtualHmdDevice::GetComponent(const char* pchComponentNameAndVersion) {
    if (std::strcmp(pchComponentNameAndVersion, vr::IVRDisplayComponent_Version) == 0) {
        return static_cast<vr::IVRDisplayComponent*>(this);
    }
    return nullptr;
}

void VirtualHmdDevice::DebugRequest(
    const char* /*pchRequest*/, char* pchResponseBuffer, uint32_t unResponseBufferSize
) {
    if (unResponseBufferSize >= 1) {
        pchResponseBuffer[0] = '\0';
    }
}

vr::DriverPose_t VirtualHmdDevice::GetPose() {
    std::lock_guard<std::mutex> lock(m_poseMutex);
    return m_lastPose;
}

void VirtualHmdDevice::GetWindowBounds(int32_t* pnX, int32_t* pnY, uint32_t* pnWidth, uint32_t* pnHeight) {
    *pnX = 0;
    *pnY = 0;
    *pnWidth = m_renderWidth;
    *pnHeight = m_renderHeight;
}

void VirtualHmdDevice::GetRecommendedRenderTargetSize(uint32_t* pnWidth, uint32_t* pnHeight) {
    *pnWidth = m_renderWidth / 2;
    *pnHeight = m_renderHeight;
}

void VirtualHmdDevice::GetEyeOutputViewport(
    vr::EVREye eEye, uint32_t* pnX, uint32_t* pnY, uint32_t* pnWidth, uint32_t* pnHeight
) {
    *pnY = 0;
    *pnWidth = m_renderWidth / 2;
    *pnHeight = m_renderHeight;
    *pnX = (eEye == vr::Eye_Left) ? 0 : (m_renderWidth / 2);
}

void VirtualHmdDevice::GetProjectionRaw(
    vr::EVREye /*eEye*/, float* pfLeft, float* pfRight, float* pfTop, float* pfBottom
) {
    const float half_rad = (m_hfovDeg * 0.5f) * (3.1415926535f / 180.0f);
    const float tan_h = std::tan(half_rad);
    const float aspect = static_cast<float>(m_renderWidth / 2) / static_cast<float>(m_renderHeight);
    const float tan_v = tan_h / (aspect > 0.1f ? aspect : 1.0f);

    *pfLeft = -tan_h;
    *pfRight = tan_h;
    *pfTop = -tan_v;
    *pfBottom = tan_v;
}

vr::DistortionCoordinates_t VirtualHmdDevice::ComputeDistortion(vr::EVREye /*eEye*/, float fU, float fV) {
    vr::DistortionCoordinates_t coords{};
    coords.rfRed[0] = fU;
    coords.rfRed[1] = fV;
    coords.rfGreen[0] = fU;
    coords.rfGreen[1] = fV;
    coords.rfBlue[0] = fU;
    coords.rfBlue[1] = fV;
    return coords;
}

void VirtualHmdDevice::updateFromShm(const FhHmdState& state, double dt_s, bool engine_active) {
    if (m_objectId == vr::k_unTrackedDeviceIndexInvalid) {
        return;
    }
    vr::DriverPose_t pose{};
    pose.deviceIsConnected = true;
    pose.poseIsValid = true;
    pose.result = vr::TrackingResult_Running_OK;
    pose.qWorldFromDriverRotation = {1.0, 0.0, 0.0, 0.0};
    pose.qDriverFromHeadRotation = {1.0, 0.0, 0.0, 0.0};

    if (engine_active && state.valid != 0) {
        const auto ext = extrapolatePose(state.pos, state.rot, state.vel, state.ang_vel, dt_s, 0.032);
        if (!m_smoothInit) {
            m_smoothPos = ext.pos;
            m_smoothRot = ext.rot_wxyz;
            m_smoothInit = true;
        } else {
            // Smooth 90 Hz LERP/SLERP eliminates micro-steps between 20-30 Hz webcam samples
            constexpr double kStepDt = 1.0 / 90.0;
            const double aPos = expSmoothAlpha(kStepDt, 0.028);
            const double aRot = expSmoothAlpha(kStepDt, 0.034);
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
}

} // namespace freehands
