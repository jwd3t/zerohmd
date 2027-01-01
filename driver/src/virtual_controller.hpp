#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

#include <openvr_driver.h>

#include "freehands_ipc.h"

namespace freehands {

class VirtualControllerDevice final : public vr::ITrackedDeviceServerDriver {
public:
    explicit VirtualControllerDevice(bool is_right);
    ~VirtualControllerDevice() = default;

    std::string serialNumber() const { return m_serialNumber; }
    bool isRight() const { return m_isRight; }
    vr::VRInputComponentHandle_t hapticHandle() const { return m_hapticHandle; }

    // ITrackedDeviceServerDriver
    vr::EVRInitError Activate(uint32_t unObjectId) override;
    void Deactivate() override;
    void EnterStandby() override {}
    void* GetComponent(const char* /*pchComponentNameAndVersion*/) override { return nullptr; }
    void DebugRequest(const char* pchRequest, char* pchResponseBuffer, uint32_t unResponseBufferSize) override;
    vr::DriverPose_t GetPose() override;

    // Called at 90 Hz from ServerDriver pose pump
    void updateFromShm(const FhControllerState& state, double dt_s, bool engine_active);

private:
    bool m_isRight = false;
    std::string m_serialNumber;
    vr::TrackedDeviceIndex_t m_objectId = vr::k_unTrackedDeviceIndexInvalid;
    vr::PropertyContainerHandle_t m_props = vr::k_ulInvalidPropertyContainer;

    // Input component handles
    vr::VRInputComponentHandle_t m_triggerVal = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_triggerTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripVal = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripForce = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_gripTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_stickX = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_stickY = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_stickClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_stickTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_trackpadX = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_trackpadY = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_trackpadForce = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_trackpadTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_aClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_aTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_bClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_bTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_sysClick = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_sysTouch = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_skeletonHandle = vr::k_ulInvalidInputComponentHandle;
    vr::VRInputComponentHandle_t m_hapticHandle = vr::k_ulInvalidInputComponentHandle;

    std::array<vr::VRBoneTransform_t, FH_MAX_BONES> m_defaultBones{};
    std::array<vr::VRBoneTransform_t, FH_MAX_BONES> m_smoothBones{};
    bool m_bonesSmoothInit = false;
    bool m_smoothInit = false;
    std::array<double, 3> m_smoothPos{0.0, 1.31, -0.36};
    std::array<double, 4> m_smoothRot{1.0, 0.0, 0.0, 0.0};
    std::mutex m_poseMutex;
    vr::DriverPose_t m_lastPose{};
};

} // namespace freehands
