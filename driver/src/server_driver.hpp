#pragma once

#include <atomic>
#include <memory>
#include <thread>

#include <openvr_driver.h>

#include "shm_reader.hpp"
#include "virtual_controller.hpp"
#include "virtual_hmd.hpp"

namespace freehands {

class ServerDriver final : public vr::IServerTrackedDeviceProvider {
public:
    ServerDriver() = default;
    ~ServerDriver() = default;

    vr::EVRInitError Init(vr::IVRDriverContext* pDriverContext) override;
    void Cleanup() override;
    const char* const* GetInterfaceVersions() override { return vr::k_InterfaceVersions; }
    void RunFrame() override;
    bool ShouldBlockStandbyMode() override { return false; }
    void EnterStandby() override {}
    void LeaveStandby() override {}

private:
    void posePumpLoop();

    std::unique_ptr<VirtualHmdDevice> m_hmd;
    std::unique_ptr<VirtualControllerDevice> m_leftCtrl;
    std::unique_ptr<VirtualControllerDevice> m_rightCtrl;
    ShmReader m_shm;

    std::atomic<bool> m_running{false};
    std::thread m_poseThread;
};

} // namespace freehands
