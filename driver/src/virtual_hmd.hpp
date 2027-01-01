#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

#include <openvr_driver.h>

#include "freehands_ipc.h"

namespace freehands {

class VirtualHmdDevice final : public vr::ITrackedDeviceServerDriver, public vr::IVRDisplayComponent {
public:
    VirtualHmdDevice();
    ~VirtualHmdDevice() = default;

    std::string serialNumber() const { return m_serialNumber; }

    // ITrackedDeviceServerDriver
    vr::EVRInitError Activate(uint32_t unObjectId) override;
    void Deactivate() override;
    void EnterStandby() override {}
    void* GetComponent(const char* pchComponentNameAndVersion) override;
    void DebugRequest(const char* pchRequest, char* pchResponseBuffer, uint32_t unResponseBufferSize) override;
    vr::DriverPose_t GetPose() override;

    // IVRDisplayComponent (null/virtual style for reliable single-eye VR View across DX11/DX12/Vulkan)
    void GetWindowBounds(int32_t* pnX, int32_t* pnY, uint32_t* pnWidth, uint32_t* pnHeight) override;
    bool IsDisplayOnDesktop() override { return true; }
    bool IsDisplayRealDisplay() override { return false; }
    void GetRecommendedRenderTargetSize(uint32_t* pnWidth, uint32_t* pnHeight) override;
    void GetEyeOutputViewport(
        vr::EVREye eEye, uint32_t* pnX, uint32_t* pnY, uint32_t* pnWidth, uint32_t* pnHeight
    ) override;
    void GetProjectionRaw(
        vr::EVREye eEye, float* pfLeft, float* pfRight, float* pfTop, float* pfBottom
    ) override;
    vr::DistortionCoordinates_t ComputeDistortion(vr::EVREye eEye, float fU, float fV) override;
    bool ComputeInverseDistortion(
        vr::HmdVector2_t* pResult, vr::EVREye eEye, uint32_t unChannel, float fU, float fV
    ) override {
        if (pResult) {
            pResult->v[0] = fU;
            pResult->v[1] = fV;
        }
        return true;
    }

    // Called at 90 Hz from ServerDriver pose pump
    void updateFromShm(const FhHmdState& state, double dt_s, bool engine_active);

private:
    std::string m_serialNumber = "FH_VIRTUAL_HMD_001";
    vr::TrackedDeviceIndex_t m_objectId = vr::k_unTrackedDeviceIndexInvalid;
    vr::PropertyContainerHandle_t m_props = vr::k_ulInvalidPropertyContainer;

    uint32_t m_renderWidth = 1920;
    uint32_t m_renderHeight = 1080;
    float m_displayFrequency = 90.0f;
    float m_secondsFromVsyncToPhotons = 0.0111f;
    float m_ipdMeters = 0.063f;
    float m_hfovDeg = 100.0f;

    std::mutex m_poseMutex;
    vr::DriverPose_t m_lastPose{};
    bool m_smoothInit = false;
    std::array<double, 3> m_smoothPos{0.0, 1.65, 0.0};
    std::array<double, 4> m_smoothRot{1.0, 0.0, 0.0, 0.0};
};

} // namespace freehands
