#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "freehands_ipc.h"

namespace freehands {

struct ExtrapolatedPose {
    std::array<double, 3> pos;
    std::array<double, 4> rot_wxyz;
    double applied_dt_s;
};

int64_t qpcNowUs();

std::array<double, 4> normalizeQuat(const std::array<double, 4>& q);

std::array<double, 4> slerpQuat(
    const std::array<double, 4>& a,
    const std::array<double, 4>& b,
    double alpha
);

double expSmoothAlpha(double step_dt_s, double tau_s);

ExtrapolatedPose extrapolatePose(
    const double pos[3],
    const double rot_wxyz[4],
    const float vel[3],
    const float ang_vel[3],
    double dt_s,
    double max_dt_s = 0.060
);

class ShmReader {
public:
    explicit ShmReader(std::string shm_name = FH_SHM_NAME_A);
    ~ShmReader();

    ShmReader(const ShmReader&) = delete;
    ShmReader& operator=(const ShmReader&) = delete;

    bool tryAttach();
    void detach();
    bool isAttached() const;

    // Lock-free Seqlock snapshot read. Returns true if a consistent active frame was read.
    bool readLatest(FhSharedState& out_state);

    // Reverse haptic pulse notification (Driver -> Python Studio/HUD).
    void writeHapticPulse(int hand_index, float amplitude, float duration_s);

private:
    std::string m_shmName;
    void* m_hMapFile = nullptr;
    FhSharedState* m_view = nullptr;
    uint64_t m_leftHapticSeq = 0;
    uint64_t m_rightHapticSeq = 0;
};

} // namespace freehands
