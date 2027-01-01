#include "server_driver.hpp"

#include <chrono>

#ifdef _WIN32
#include <windows.h>
#include <timeapi.h>
#endif

namespace freehands {

vr::EVRInitError ServerDriver::Init(vr::IVRDriverContext* pDriverContext) {
    VR_INIT_SERVER_DRIVER_CONTEXT(pDriverContext);

    if (auto* log = vr::VRDriverLog()) {
        log->Log("[Free-Hands] Initializing SteamVR OpenVR Driver v0.1.0\n");
    }

    m_hmd = std::make_unique<VirtualHmdDevice>();
    m_leftCtrl = std::make_unique<VirtualControllerDevice>(false);
    m_rightCtrl = std::make_unique<VirtualControllerDevice>(true);

    auto* host = vr::VRServerDriverHost();
    host->TrackedDeviceAdded(
        m_hmd->serialNumber().c_str(), vr::TrackedDeviceClass_HMD, m_hmd.get()
    );
    host->TrackedDeviceAdded(
        m_leftCtrl->serialNumber().c_str(), vr::TrackedDeviceClass_Controller, m_leftCtrl.get()
    );
    host->TrackedDeviceAdded(
        m_rightCtrl->serialNumber().c_str(), vr::TrackedDeviceClass_Controller, m_rightCtrl.get()
    );

    m_running.store(true);
    m_poseThread = std::thread(&ServerDriver::posePumpLoop, this);
    return vr::VRInitError_None;
}

void ServerDriver::Cleanup() {
    m_running.store(false);
    if (m_poseThread.joinable()) {
        m_poseThread.join();
    }
    m_shm.detach();
    m_rightCtrl.reset();
    m_leftCtrl.reset();
    m_hmd.reset();
    VR_CLEANUP_SERVER_DRIVER_CONTEXT();
}

void ServerDriver::RunFrame() {
    vr::VREvent_t evt{};
    while (vr::VRServerDriverHost()->PollNextEvent(&evt, sizeof(evt))) {
        if (evt.eventType == vr::VREvent_Input_HapticVibration) {
            const auto& h = evt.data.hapticVibration;
            if (m_leftCtrl && h.componentHandle == m_leftCtrl->hapticHandle()) {
                m_shm.writeHapticPulse(FH_HAND_LEFT, h.fAmplitude, h.fDurationSeconds);
            } else if (m_rightCtrl && h.componentHandle == m_rightCtrl->hapticHandle()) {
                m_shm.writeHapticPulse(FH_HAND_RIGHT, h.fAmplitude, h.fDurationSeconds);
            }
        }
    }
}

void ServerDriver::posePumpLoop() {
#ifdef _WIN32
    timeBeginPeriod(1);
#endif
    constexpr auto kPeriod = std::chrono::microseconds(11111); // 90 Hz
    auto next_tick = std::chrono::steady_clock::now();

    FhSharedState state{};
    while (m_running.load()) {
        const bool ok = m_shm.readLatest(state);
        const bool active = ok && ((state.flags & FH_FLAG_ACTIVE) != 0) && ((state.flags & FH_FLAG_PAUSED) == 0);

        double dt_s = 0.0;
        if (active) {
            const int64_t now_us = qpcNowUs();
            const int64_t age_us = now_us - state.timestamp_qpc_us;
            dt_s = static_cast<double>(age_us) * 1e-6;
            // Treat stale frames (> 0.75 s) as engine paused/disconnected
            if (dt_s > 0.75) {
                dt_s = 0.0;
            }
        }

        if (m_hmd) {
            m_hmd->updateFromShm(state.hmd, dt_s, active);
        }
        if (m_leftCtrl) {
            m_leftCtrl->updateFromShm(state.controllers[FH_HAND_LEFT], dt_s, active);
        }
        if (m_rightCtrl) {
            m_rightCtrl->updateFromShm(state.controllers[FH_HAND_RIGHT], dt_s, active);
        }

        next_tick += kPeriod;
        const auto now = std::chrono::steady_clock::now();
        if (next_tick < now) {
            next_tick = now;
        }
        std::this_thread::sleep_until(next_tick);
    }

#ifdef _WIN32
    timeEndPeriod(1);
#endif
}

} // namespace freehands
