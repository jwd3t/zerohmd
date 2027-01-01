#include "shm_reader.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#endif

namespace freehands {

int64_t qpcNowUs() {
#ifdef _WIN32
    LARGE_INTEGER freq{}, counter{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    if (freq.QuadPart > 0) {
        return (counter.QuadPart * 1000000LL) / freq.QuadPart;
    }
#endif
    return 0;
}

std::array<double, 4> normalizeQuat(const std::array<double, 4>& q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12) {
        return {1.0, 0.0, 0.0, 0.0};
    }
    const double inv = (q[0] < 0.0) ? (-1.0 / n) : (1.0 / n);
    return {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
}

std::array<double, 4> slerpQuat(
    const std::array<double, 4>& a,
    const std::array<double, 4>& b,
    double alpha
) {
    const double t = std::clamp(alpha, 0.0, 1.0);
    const auto q0 = normalizeQuat(a);
    auto q1 = normalizeQuat(b);
    double dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
    if (dot < 0.0) {
        for (double& c : q1) c = -c;
        dot = -dot;
    }
    if (dot > 0.9995) {
        return normalizeQuat({
            q0[0] + t * (q1[0] - q0[0]),
            q0[1] + t * (q1[1] - q0[1]),
            q0[2] + t * (q1[2] - q0[2]),
            q0[3] + t * (q1[3] - q0[3]),
        });
    }
    const double theta0 = std::acos(std::clamp(dot, -1.0, 1.0));
    const double sin0 = std::sin(theta0);
    const double theta = theta0 * t;
    const double s0 = std::cos(theta) - dot * std::sin(theta) / sin0;
    const double s1 = std::sin(theta) / sin0;
    return normalizeQuat({
        s0 * q0[0] + s1 * q1[0],
        s0 * q0[1] + s1 * q1[1],
        s0 * q0[2] + s1 * q1[2],
        s0 * q0[3] + s1 * q1[3],
    });
}

double expSmoothAlpha(double step_dt_s, double tau_s) {
    const double tau = std::max(0.004, tau_s);
    const double dt = std::max(0.0, step_dt_s);
    return 1.0 - std::exp(-dt / tau);
}

static std::array<double, 4> quatMul(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

ExtrapolatedPose extrapolatePose(
    const double pos[3],
    const double rot_wxyz[4],
    const float vel[3],
    const float ang_vel[3],
    double dt_s,
    double max_dt_s
) {
    const double dt = std::clamp(dt_s, 0.0, max_dt_s);
    ExtrapolatedPose out{};
    out.applied_dt_s = dt;

    for (int i = 0; i < 3; ++i) {
        out.pos[i] = pos[i] + static_cast<double>(vel[i]) * dt;
    }

    const std::array<double, 4> q0 = normalizeQuat({rot_wxyz[0], rot_wxyz[1], rot_wxyz[2], rot_wxyz[3]});
    const double wx = static_cast<double>(ang_vel[0]);
    const double wy = static_cast<double>(ang_vel[1]);
    const double wz = static_cast<double>(ang_vel[2]);
    const double omega = std::sqrt(wx * wx + wy * wy + wz * wz);

    if (omega > 1e-6 && dt > 1e-6) {
        const double half_angle = 0.5 * omega * dt;
        const double s = std::sin(half_angle) / omega;
        const std::array<double, 4> dq = {std::cos(half_angle), wx * s, wy * s, wz * s};
        out.rot_wxyz = normalizeQuat(quatMul(dq, q0));
    } else {
        out.rot_wxyz = q0;
    }
    return out;
}

ShmReader::ShmReader(std::string shm_name) : m_shmName(std::move(shm_name)) {}

ShmReader::~ShmReader() {
    detach();
}

bool ShmReader::isAttached() const {
    return m_view != nullptr;
}

bool ShmReader::tryAttach() {
    if (m_view != nullptr) {
        return true;
    }
#ifdef _WIN32
    HANDLE hMap = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, m_shmName.c_str());
    if (!hMap) {
        hMap = OpenFileMappingA(FILE_MAP_READ, FALSE, m_shmName.c_str());
    }
    if (!hMap) {
        return false;
    }
    void* ptr = MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(FhSharedState));
    if (!ptr) {
        ptr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, sizeof(FhSharedState));
    }
    if (!ptr) {
        CloseHandle(hMap);
        return false;
    }
    m_hMapFile = hMap;
    m_view = static_cast<FhSharedState*>(ptr);
    return true;
#else
    return false;
#endif
}

void ShmReader::detach() {
#ifdef _WIN32
    if (m_view != nullptr) {
        UnmapViewOfFile(m_view);
        m_view = nullptr;
    }
    if (m_hMapFile != nullptr) {
        CloseHandle(static_cast<HANDLE>(m_hMapFile));
        m_hMapFile = nullptr;
    }
#endif
}

bool ShmReader::readLatest(FhSharedState& out_state) {
    if (!m_view && !tryAttach()) {
        return false;
    }
    const volatile FhSharedState* src = m_view;

    for (int attempt = 0; attempt < 5; ++attempt) {
        const uint64_t seq1 = src->seq;
        std::atomic_thread_fence(std::memory_order_acquire);
        if ((seq1 & 1ULL) != 0ULL) {
            continue; // Writer currently updating
        }
        std::memcpy(&out_state, const_cast<const FhSharedState*>(m_view), sizeof(FhSharedState));
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t seq2 = src->seq;

        if (seq1 == seq2) {
            return (out_state.magic == FH_IPC_MAGIC) && (out_state.version == FH_IPC_VERSION);
        }
    }
    return false;
}

void ShmReader::writeHapticPulse(int hand_index, float amplitude, float duration_s) {
    if (!m_view) {
        return;
    }
    if (hand_index == FH_HAND_LEFT) {
        m_view->haptics.left_amplitude = amplitude;
        m_view->haptics.left_duration_s = duration_s;
        std::atomic_thread_fence(std::memory_order_release);
        m_view->haptics.left_seq = ++m_leftHapticSeq;
    } else if (hand_index == FH_HAND_RIGHT) {
        m_view->haptics.right_amplitude = amplitude;
        m_view->haptics.right_duration_s = duration_s;
        std::atomic_thread_fence(std::memory_order_release);
        m_view->haptics.right_seq = ++m_rightHapticSeq;
    }
}

} // namespace freehands
