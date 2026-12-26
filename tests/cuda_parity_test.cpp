// The kernels as CUDA against the same kernels on the CPU, function by function: the sampler, the
// OpenPBR and hair BSDFs, light sampling, texture filtering and material programs. Each family
// runs the same inputs through cuda_parity_jobs.h on the GPU and on the host and prints the largest
// difference it found. The twin of the Metal unit tests (material_oracle_test.mm,
// texture_parity_test.mm), with the oracle's material cases (material_cases.h).
//
// Twice: with exact division and square roots on the GPU, which is the test of the source, and with
// the approximate ones that OptiX renders with (UCR_CUDA_EXACT_DIVISION). Those are off by a last
// bit or two, which an ill-conditioned job turns into any difference at all, so --approximate leaves
// out the jobs where the CPU's own result moves as far for such a change of what goes in.
//
// Usage: cuda_parity_test <MaterialX libraries folder> <cuda_parity_kernels.ptx> [--approximate] [--verbose]
// Exit code 77 (skipped) on a machine without a CUDA device.
#include "material_cases.h"

#include "cuda_parity_jobs.h"
#include "device/cpu/cpu_textures.h"
#include "device/optix/cuda_api.h"
#include "device/optix/texture_array.h"

#include <MaterialXFormat/Util.h>

#include <optix_function_table_definition.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <vector>

// In ucr, where the CUDA driver's functions are the loaded ones (device/optix/cuda_api.h).
namespace ucr::parity {
namespace {

bool gVerbose = false;
bool gApproximate = false;  // the GPU's division and square roots
int gFailures = 0;

// ---------------------------------------------------------------------------------------------
// The GPU: a context, the module of test kernels, buffers.

class Gpu
{
public:
    ~Gpu()
    {
        for (CUdeviceptr p : _buffers)
            cuMemFree(p);
        if (_module)
            cuModuleUnload(_module);
        if (_context)
            cuDevicePrimaryCtxRelease(_device);
    }

    // 0: ready; 77: no device; 1: an error, printed.
    int open(const std::string& ptxPath)
    {
        if (!ucr::loadCudaDriver(nullptr) || cuInit(0) != CUDA_SUCCESS)
            return 77;
        int count = 0;
        if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count == 0)
            return 77;
        if (!ok(cuDeviceGet(&_device, 0), "cuDeviceGet") ||
            !ok(cuDevicePrimaryCtxRetain(&_context, _device), "cuDevicePrimaryCtxRetain") ||
            !ok(cuCtxSetCurrent(_context), "cuCtxSetCurrent"))
            return 1;
        char name[256] = {};
        cuDeviceGetName(name, sizeof(name), _device);
        std::printf("device: %s\n", name);

        std::ifstream file(ptxPath, std::ios::binary);
        std::string ptx((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (ptx.empty())
        {
            std::fprintf(stderr, "cannot read %s\n", ptxPath.c_str());
            return 1;
        }
        return ok(cuModuleLoadData(&_module, ptx.c_str()), "cuModuleLoadData") ? 0 : 1;
    }

    CUdeviceptr allocate(size_t bytes)
    {
        CUdeviceptr p = 0;
        if (!ok(cuMemAlloc(&p, std::max<size_t>(bytes, 16)), "cuMemAlloc"))
            std::exit(1);
        _buffers.push_back(p);
        return p;
    }
    CUdeviceptr upload(const void* data, size_t bytes)
    {
        const CUdeviceptr p = allocate(bytes);
        if (bytes != 0 && !ok(cuMemcpyHtoD(p, data, bytes), "cuMemcpyHtoD"))
            std::exit(1);
        return p;
    }
    template <typename T>
    CUdeviceptr upload(const std::vector<T>& values)
    {
        return upload(values.data(), values.size() * sizeof(T));
    }
    template <typename T>
    std::vector<T> download(CUdeviceptr from, size_t count)
    {
        std::vector<T> values(count);
        if (count != 0 && !ok(cuMemcpyDtoH(values.data(), from, count * sizeof(T)), "cuMemcpyDtoH"))
            std::exit(1);
        return values;
    }

    // A thread for each of count jobs; arguments point at the kernel's parameters, in order.
    void launch(const char* kernel, uint32_t count, std::vector<void*> arguments)
    {
        CUfunction function = nullptr;
        if (!ok(cuModuleGetFunction(&function, _module, kernel), kernel))
            std::exit(1);
        const unsigned block = 128;
        if (!ok(cuLaunchKernel(function, (count + block - 1) / block, 1, 1, block, 1, 1, 0, nullptr, arguments.data(),
                               nullptr),
                kernel) ||
            !ok(cuCtxSynchronize(), kernel))
            std::exit(1);
    }

private:
    static bool ok(CUresult result, const char* what)
    {
        if (result == CUDA_SUCCESS)
            return true;
        const char* text = nullptr;
        cuGetErrorString(result, &text);
        std::fprintf(stderr, "%s: %s\n", what, text ? text : "CUDA error");
        return false;
    }

    CUdevice _device = 0;
    CUcontext _context = nullptr;
    CUmodule _module = nullptr;
    std::vector<CUdeviceptr> _buffers;
};

// ---------------------------------------------------------------------------------------------
// Inputs: the same on every machine.

struct Random
{
    uint64_t state;
    explicit Random(uint64_t seed) : state(seed) {}
    uint32_t bits()
    {
        // SplitMix64.
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return uint32_t((z ^ (z >> 31)) >> 32);
    }
    float unit() { return float(bits() >> 8) * (1.0f / 16777216.0f); }
    float in(float lo, float hi) { return lo + (hi - lo) * unit(); }
    bool chance(float p) { return unit() < p; }
    void direction(float out[3])
    {
        const float z = in(-1.0f, 1.0f), phi = in(0.0f, 6.2831853f), r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        out[0] = r * std::cos(phi);
        out[1] = r * std::sin(phi);
        out[2] = z;
    }
};

// ---------------------------------------------------------------------------------------------
// Comparison.

// A different outcome, not a different number: another lobe sampled, a hit against a miss.
const double kOtherOutcome = 1e30;

// The share of jobs that may be left out as ill-conditioned (illConditioned).
const double kAllowedExcused = 0.02;

// How far two values are apart, relative to their size where that is above the floor.
double apart(float a, float b, double floor)
{
    if (std::isnan(a) || std::isnan(b))
        return std::isnan(a) && std::isnan(b) ? 0.0 : kOtherOutcome;
    if (std::isinf(a) || std::isinf(b))
        return a == b ? 0.0 : kOtherOutcome;
    return std::fabs(double(a) - double(b)) / std::max({std::fabs(double(a)), std::fabs(double(b)), floor});
}

// The other values a last bit or two away from v, or v itself. A 0 or a 1 stays: off, or all of it.
void nudge(Random& random, float* v, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        const int steps = v[i] == 0.0f || v[i] == 1.0f ? 0 : int(random.bits() % 5u) - 2;
        for (int s = 0; s < std::abs(steps); ++s)
            v[i] = std::nextafter(v[i], steps > 0 ? INFINITY : -INFINITY);
    }
}

// Whether the CPU's own result moves at least half as far as the GPU is from it, when what goes in
// changes by a last bit or two: difference(random) is how far one such change moves it.
template <typename Difference>
bool illConditioned(size_t job, double found, const Difference& difference)
{
    Random random(0x9e37u + job);
    for (int i = 0; i < 64; ++i)
        if (difference(random) >= 0.5 * found)
            return true;
    return false;
}

struct Tally
{
    const char* family;
    double tolerance;
    // Some jobs are ill-conditioned: the pdf of a nearly mirror-like lobe, or of a light that is a
    // sliver from where it is seen, is the inverse of a difference of nearly equal numbers, and
    // turns the last bit of a sine into a part in a thousand. So a small share of jobs may be
    // beyond the tolerance, by no more than looseTolerance; and in a few a comparison falls the
    // other way, which makes a different sample.
    double allowedFraction;
    double looseTolerance;
    size_t jobs = 0, beyond = 0, exact = 0, otherOutcome = 0, excused = 0;
    double worst = 0.0, worstBeyond = 0.0;
    std::vector<size_t> beyondJobs;  // the first few, for --verbose

    void add(size_t job, double difference, bool bitwise)
    {
        ++jobs;
        if (bitwise)
            ++exact;
        if (difference <= tolerance)
        {
            worst = std::max(worst, difference);
            return;
        }
        if (beyondJobs.size() < 8)
            beyondJobs.push_back(job);
        ++beyond;
        if (difference >= kOtherOutcome)
            ++otherOutcome;
        else
            worstBeyond = std::max(worstBeyond, difference);
    }
    // One beyond the tolerance that the CPU does not settle either (illConditioned).
    void excuse()
    {
        ++jobs;
        ++excused;
    }
    void report()
    {
        const double fraction = jobs ? double(beyond) / double(jobs) : 0.0;
        const bool pass = jobs != 0 && fraction <= allowedFraction && worstBeyond <= looseTolerance &&
                          double(excused) <= kAllowedExcused * double(jobs);
        std::printf("%-9s %6zu jobs, %6.2f%% bit-identical, largest difference %.1e (tolerance %.0e)", family, jobs,
                    jobs ? 100.0 * double(exact) / double(jobs) : 0.0, worst, tolerance);
        if (beyond != 0 || allowedFraction > 0.0)
            std::printf("; %zu beyond it (%.3f%%, allowed %.3f%%), largest %.1e (allowed %.0e), %zu with another "
                        "outcome",
                        beyond, 100.0 * fraction, 100.0 * allowedFraction, worstBeyond, looseTolerance, otherOutcome);
        if (gApproximate && allowedFraction > 0.0)
            std::printf("; %zu ill-conditioned (%.3f%%, allowed %.3f%%)", excused,
                        jobs ? 100.0 * double(excused) / double(jobs) : 0.0, 100.0 * kAllowedExcused);
        std::printf("  %s\n", pass ? "ok" : "FAIL");
        if (!pass)
            ++gFailures;
    }
};

// ---------------------------------------------------------------------------------------------
// The sampler: integers all the way, so every float is the same bit for bit.

void testRng(Gpu& gpu)
{
    Random random(1);
    // A key and a rank for each of the table's entries; any numbers do for comparing.
    std::vector<uint32_t> blueNoise(size_t(UCR_BN_TABLE_SIZE) * 2);
    for (uint32_t& v : blueNoise)
        v = random.bits();
    std::vector<ParityRngJob> jobs(20000);
    for (ParityRngJob& job : jobs)
    {
        job.x = random.bits() % 4096u;
        job.y = random.bits() % 4096u;
        // Past 2^16 samples the sampler starts another sequence.
        job.sample = random.chance(0.2f) ? random.bits() % 300000u : random.bits() % 4096u;
        job.seed = random.bits() % 8u;
    }
    uint32_t count = uint32_t(jobs.size());
    CUdeviceptr dJobs = gpu.upload(jobs), dBlue = gpu.upload(blueNoise);
    CUdeviceptr dOut = gpu.allocate(jobs.size() * sizeof(ParityRngResult));
    gpu.launch("parity_rng_kernel", count, {&dJobs, &dOut, &count, &dBlue});
    const std::vector<ParityRngResult> fromGpu = gpu.download<ParityRngResult>(dOut, jobs.size());

    Tally tally{"sampler", 0.0, 0.0, 0.0};
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const ParityRngResult cpu = parity_rng(jobs[i], blueNoise.data());
        const bool same = std::memcmp(&cpu, &fromGpu[i], sizeof(cpu)) == 0;
        tally.add(i, same ? 0.0 : 1.0, same);
    }
    tally.report();
}

// ---------------------------------------------------------------------------------------------
// BSDFs.

double apartBsdf(const ParityBsdfResult& a, const ParityBsdfResult& b)
{
    // Values far below anything that reaches a pixel are compared by their absolute size.
    const double floor = 1e-3;
    double worst = 0.0;
    for (int c = 0; c < 3; ++c)
    {
        worst = std::max(worst, apart(a.eval[c], b.eval[c], floor));
        worst = std::max(worst, apart(a.sampled[c], b.sampled[c], 1.0));
        worst = std::max(worst, apart(a.weight[c], b.weight[c], floor));
    }
    worst = std::max(worst, apart(a.pdf, b.pdf, floor));
    worst = std::max(worst, apart(a.samplePdf, b.samplePdf, floor));
    if (a.lobe != b.lobe)
        worst = kOtherOutcome;
    return worst;
}

void runBsdfFamily(Gpu& gpu, const char* family, const char* kernel, const std::vector<ParityBsdfJob>& jobs,
                   ParityBsdfResult (*onCpu)(ParityBsdfJob), double tolerance, double allowedFraction,
                   double looseTolerance)
{
    uint32_t count = uint32_t(jobs.size());
    CUdeviceptr dJobs = gpu.upload(jobs);
    CUdeviceptr dOut = gpu.allocate(jobs.size() * sizeof(ParityBsdfResult));
    gpu.launch(kernel, count, {&dJobs, &dOut, &count});
    const std::vector<ParityBsdfResult> fromGpu = gpu.download<ParityBsdfResult>(dOut, jobs.size());
    Tally tally{family, tolerance, allowedFraction, looseTolerance};
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const ParityBsdfResult cpu = onCpu(jobs[i]);
        const double found = apartBsdf(cpu, fromGpu[i]);
        const auto moves = [&](Random& random) {
            ParityBsdfJob job = jobs[i];
            nudge(random, job.p, std::size(job.p));
            nudge(random, job.wo, 3);
            nudge(random, job.wi, 3);
            nudge(random, job.n, 3);
            nudge(random, job.curve, 3);
            return apartBsdf(cpu, onCpu(job));
        };
        if (gApproximate && found > tolerance && illConditioned(i, found, moves))
            tally.excuse();
        else
            tally.add(i, found, std::memcmp(&cpu, &fromGpu[i], sizeof(cpu)) == 0);
    }
    tally.report();
    if (gVerbose)
        for (size_t i : tally.beyondJobs)
        {
            const ParityBsdfResult cpu = onCpu(jobs[i]), &g = fromGpu[i];
            std::printf("          job %zu  cpu: f (%g %g %g) pdf %g; sample (%g %g %g) pdf %g weight (%g %g %g) lobe %u\n"
                        "                  gpu: f (%g %g %g) pdf %g; sample (%g %g %g) pdf %g weight (%g %g %g) lobe %u\n",
                        i, cpu.eval[0], cpu.eval[1], cpu.eval[2], cpu.pdf, cpu.sampled[0], cpu.sampled[1],
                        cpu.sampled[2], cpu.samplePdf, cpu.weight[0], cpu.weight[1], cpu.weight[2], cpu.lobe,
                        g.eval[0], g.eval[1], g.eval[2], g.pdf, g.sampled[0], g.sampled[1], g.sampled[2],
                        g.samplePdf, g.weight[0], g.weight[1], g.weight[2], g.lobe);
        }
}

void testBsdf(Gpu& gpu)
{
    Random random(2);
    std::vector<ParityBsdfJob> jobs(60000);
    for (ParityBsdfJob& job : jobs)
    {
        std::memset(&job, 0, sizeof(job));
        float* p = job.p;
        const auto colour = [&](int at) {
            for (int c = 0; c < 3; ++c)
                p[at + c] = random.chance(0.3f) ? 1.0f : random.in(0.05f, 1.0f);
        };
        // Each feature off, fully on, or somewhere between, so every lobe and every mix of them
        // comes up.
        const auto weight = [&](float off, float full) {
            const float pick = random.unit();
            return pick < off ? 0.0f : (pick < off + full ? 1.0f : random.unit());
        };
        p[0] = random.chance(0.7f) ? 1.0f : random.unit();
        colour(1);
        p[4] = random.chance(0.5f) ? 0.0f : random.unit();
        p[5] = weight(0.5f, 0.25f);
        p[6] = weight(0.15f, 0.6f);
        colour(7);
        // Some mirrors: their lobes are delta.
        p[10] = random.chance(0.05f) ? 0.0f : random.in(0.02f, 1.0f);
        p[11] = random.chance(0.7f) ? 0.0f : random.unit();
        p[12] = random.in(1.1f, 2.5f);
        p[13] = weight(0.6f, 0.2f);
        colour(14);
        p[17] = random.in(0.02f, 1.0f);
        p[18] = random.in(1.2f, 2.0f);
        p[19] = random.unit();
        p[20] = weight(0.7f, 0.15f);
        colour(21);
        p[24] = random.in(0.05f, 1.0f);
        p[25] = weight(0.6f, 0.25f);
        colour(26);
        p[29] = weight(0.8f, 0.1f);
        p[30] = random.in(0.1f, 1.0f);
        p[31] = random.chance(0.85f) ? 0.0f : random.unit();
        job.flags = random.chance(0.2f) ? PARITY_BSDF_THIN_WALLED : 0u;
        random.direction(job.wo);
        // Mostly from above the surface; from below is the inside of a transmissive one.
        if (job.wo[2] < 0.0f && random.chance(0.8f))
            job.wo[2] = -job.wo[2];
        random.direction(job.wi);
        for (float& u : job.u)
            u = random.unit();
    }
    runBsdfFamily(gpu, "openpbr", "parity_bsdf_kernel", jobs, parity_bsdf, 1e-4, 2e-3, 5e-2);
}

void testHair(Gpu& gpu)
{
    Random random(3);
    std::vector<ParityBsdfJob> jobs(30000);
    for (ParityBsdfJob& job : jobs)
    {
        std::memset(&job, 0, sizeof(job));
        float* p = job.p;
        for (int c = 0; c < 9; ++c)
            p[UCR_HAIR_SLOT_TINT_R + c] = random.in(0.2f, 1.0f);
        p[UCR_HAIR_SLOT_IOR] = random.in(1.3f, 1.7f);
        for (int lobe = 0; lobe < 3; ++lobe)
        {
            p[UCR_HAIR_SLOT_ROUGHNESS_R + lobe * 2] = random.in(0.01f, 0.5f);
            p[UCR_HAIR_SLOT_ROUGHNESS_R + lobe * 2 + 1] = random.in(0.05f, 0.6f);
        }
        p[UCR_HAIR_SLOT_CUTICLE_ANGLE] = random.in(0.4f, 0.6f);
        for (int c = 0; c < 3; ++c)
            p[UCR_HAIR_SLOT_ABSORPTION + c] = random.in(0.0f, 3.0f);
        // A curve and a normal across it.
        random.direction(job.curve);
        float other[3];
        random.direction(other);
        const vec3 curve(job.curve[0], job.curve[1], job.curve[2]);
        const vec3 n = normalize(cross(curve, vec3(other[0], other[1], other[2])));
        job.n[0] = n.x;
        job.n[1] = n.y;
        job.n[2] = n.z;
        random.direction(job.wo);
        random.direction(job.wi);
        for (float& u : job.u)
            u = random.unit();
    }
    runBsdfFamily(gpu, "hair", "parity_hair_kernel", jobs, parity_hair, 1e-4, 5e-4, 1e-2);
}

// ---------------------------------------------------------------------------------------------
// Lights.

double apartLight(const ParityLightResult& a, const ParityLightResult& b)
{
    double worst = a.delta != b.delta || a.hit != b.hit ? kOtherOutcome : 0.0;
    for (int c = 0; c < 3; ++c)
    {
        worst = std::max(worst, apart(a.direction[c], b.direction[c], 1.0));
        worst = std::max(worst, apart(a.radiance[c], b.radiance[c], 1e-3));
        worst = std::max(worst, apart(a.hitRadiance[c], b.hitRadiance[c], 1e-3));
    }
    worst = std::max(worst, apart(a.distance, b.distance, 1e-3));
    worst = std::max(worst, apart(a.pdf, b.pdf, 1e-3));
    worst = std::max(worst, apart(a.hitT, b.hitT, 1e-3));
    return std::max(worst, apart(a.hitPdf, b.hitPdf, 1e-3));
}

void testLights(Gpu& gpu)
{
    Random random(4);
    std::vector<ParityLightJob> jobs(40000);
    for (ParityLightJob& job : jobs)
    {
        std::memset(&job, 0, sizeof(job));
        UcrLightGpu& light = job.light;
        light.type = random.bits() % 5u;  // every kind but the dome, which is a texture lookup
        for (float& v : light.position)
            v = random.in(-5.0f, 5.0f);
        // An orthonormal frame: the light's X, Y and -Z.
        float a[3], b[3];
        random.direction(a);
        random.direction(b);
        const vec3 x = normalize(vec3(a[0], a[1], a[2]));
        const vec3 z = normalize(cross(x, vec3(b[0], b[1], b[2])));
        const vec3 y = cross(z, x);
        for (int c = 0; c < 3; ++c)
        {
            light.axisU[c] = x[c];
            light.axisV[c] = y[c];
            light.normal[c] = -z[c];
            light.radiance[c] = random.in(0.1f, 20.0f);
            light.focusTint[c] = random.unit();
        }
        light.halfU = random.in(0.05f, 2.0f);
        light.halfV = random.in(0.05f, 2.0f);
        const float pi = 3.14159265f;
        switch (light.type)
        {
        case UCR_LIGHT_RECT: light.area = 4.0f * light.halfU * light.halfV; break;
        case UCR_LIGHT_DISK: light.area = pi * light.halfU * light.halfV; break;
        case UCR_LIGHT_SPHERE:
            if (random.chance(0.15f))
                light.halfU = 0.0f;  // a point light
            light.area = 4.0f * pi * light.halfU * light.halfU;
            break;
        case UCR_LIGHT_CYLINDER: light.area = 4.0f * pi * light.halfV * light.halfU; break;
        default: break;
        }
        light.coneAngle = light.coneSmoothStart = pi;
        light.diffuse = light.specular = 1.0f;
        if (light.type != UCR_LIGHT_DISTANT && random.chance(0.3f))
        {
            light.flags = UCR_LIGHT_SHAPED;
            light.focus = random.chance(0.5f) ? 0.0f : random.in(0.0f, 4.0f);
            light.coneAngle = random.chance(0.3f) ? pi : random.in(0.3f, 1.5f);
            light.coneSmoothStart = light.coneAngle * random.unit();
        }
        light.oneMinusCosHalfAngle = random.chance(0.3f) ? 0.0f : 1.0f - std::cos(random.in(0.002f, 0.2f));
        light.power = 1.0f;
        light.texture = UCR_LIGHT_NO_TEXTURE;
        light.emitter = UCR_NO_EMITTER;
        light.iesAngleScale = 0.0f;
        light.lightLinkMask = light.shadowLinkMask = UCR_LINK_ALL;

        for (float& v : job.p)
            v = random.in(-6.0f, 6.0f);
        job.u0 = random.unit();
        job.u1 = random.unit();
        // A ray towards somewhere on the light or just beside it, so hits and misses both come up.
        const float su = random.in(-1.3f, 1.3f) * light.halfU, sv = random.in(-1.3f, 1.3f) * light.halfV;
        vec3 towards(0.0f);
        for (int c = 0; c < 3; ++c)
            towards[c] = light.position[c] + su * light.axisU[c] + sv * light.axisV[c] - job.p[c];
        towards = normalize(towards);
        job.d[0] = towards.x;
        job.d[1] = towards.y;
        job.d[2] = towards.z;
    }
    uint32_t count = uint32_t(jobs.size());
    CUdeviceptr dJobs = gpu.upload(jobs);
    CUdeviceptr dOut = gpu.allocate(jobs.size() * sizeof(ParityLightResult));
    gpu.launch("parity_light_kernel", count, {&dJobs, &dOut, &count});
    const std::vector<ParityLightResult> fromGpu = gpu.download<ParityLightResult>(dOut, jobs.size());

    Tally tally{"lights", 1e-4, 3e-3, 2e-2};
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const ParityLightResult cpu = parity_light(jobs[i]), &g = fromGpu[i];
        const double found = apartLight(cpu, g);
        const auto moves = [&](Random& random) {
            ParityLightJob job = jobs[i];
            nudge(random, job.p, 3);
            nudge(random, job.d, 3);
            nudge(random, job.light.position, 3);
            nudge(random, job.light.axisU, 3);
            nudge(random, job.light.axisV, 3);
            nudge(random, job.light.normal, 3);
            nudge(random, &job.light.halfU, 1);
            nudge(random, &job.light.halfV, 1);
            return apartLight(cpu, parity_light(job));
        };
        if (gApproximate && found > tally.tolerance && illConditioned(i, found, moves))
            tally.excuse();
        else
            tally.add(i, found, std::memcmp(&cpu, &g, sizeof(cpu)) == 0);
    }
    tally.report();
    if (gVerbose)
        for (size_t i : tally.beyondJobs)
        {
            const ParityLightResult cpu = parity_light(jobs[i]), &g = fromGpu[i];
            std::printf("          job %zu type %u flags %u  cpu: sample d (%g %g %g) t %g L (%g %g %g) pdf %g; hit %u t %g "
                        "L (%g %g %g) pdf %g\n"
                        "                                 gpu: sample d (%g %g %g) t %g L (%g %g %g) pdf %g; hit %u t %g "
                        "L (%g %g %g) pdf %g\n",
                        i, jobs[i].light.type, jobs[i].light.flags, cpu.direction[0], cpu.direction[1],
                        cpu.direction[2], cpu.distance, cpu.radiance[0], cpu.radiance[1], cpu.radiance[2], cpu.pdf,
                        cpu.hit, cpu.hitT, cpu.hitRadiance[0], cpu.hitRadiance[1], cpu.hitRadiance[2], cpu.hitPdf,
                        g.direction[0], g.direction[1], g.direction[2], g.distance, g.radiance[0], g.radiance[1],
                        g.radiance[2], g.pdf, g.hit, g.hitT, g.hitRadiance[0], g.hitRadiance[1], g.hitRadiance[2],
                        g.hitPdf);
        }
}

// ---------------------------------------------------------------------------------------------
// Textures: every format, mip chains, every pair of address modes, a UDIM set.

size_t texelBytes(ucr::TextureImage::Format format)
{
    switch (format)
    {
    case ucr::TextureImage::Format::R8:
    case ucr::TextureImage::Format::R8Srgb: return 1;
    case ucr::TextureImage::Format::Rg8:
    case ucr::TextureImage::Format::R16Float: return 2;
    case ucr::TextureImage::Format::Rgba8:
    case ucr::TextureImage::Format::Rgba8Srgb:
    case ucr::TextureImage::Format::Rg16Float: return 4;
    case ucr::TextureImage::Format::Rgba16Float: return 8;
    case ucr::TextureImage::Format::Rgba32Float: return 16;
    }
    return 0;
}

uint16_t toHalf(float f)
{
    // Values in [0, 4) with ten bits of fraction: all the test needs.
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    if (f == 0.0f)
        return 0;
    const int exponent = int((bits >> 23) & 0xffu) - 127 + 15;
    return uint16_t((uint32_t(exponent) << 10) | ((bits >> 13) & 0x3ffu));
}

std::vector<uint8_t> randomTexels(Random& random, ucr::TextureImage::Format format, int width, int height)
{
    std::vector<uint8_t> bytes(size_t(width) * size_t(height) * texelBytes(format));
    switch (format)
    {
    case ucr::TextureImage::Format::R16Float:
    case ucr::TextureImage::Format::Rg16Float:
    case ucr::TextureImage::Format::Rgba16Float:
        for (size_t i = 0; i + 1 < bytes.size(); i += 2)
        {
            const uint16_t h = toHalf(random.in(0.0f, 3.5f));
            std::memcpy(&bytes[i], &h, 2);
        }
        break;
    case ucr::TextureImage::Format::Rgba32Float:
        for (size_t i = 0; i + 3 < bytes.size(); i += 4)
        {
            const float f = random.in(-2.0f, 50.0f);
            std::memcpy(&bytes[i], &f, 4);
        }
        break;
    default:
        for (uint8_t& b : bytes)
            b = uint8_t(random.bits());
        break;
    }
    return bytes;
}

void testTextures(Gpu& gpu)
{
    Random random(5);
    struct Shape
    {
        int width, height, levels;
    };
    const Shape shapes[] = {{37, 23, 5}, {64, 64, 7}, {16, 8, 1}, {1, 1, 1}, {5, 131, 3}};
    const ucr::TextureImage::Format formats[] = {
        ucr::TextureImage::Format::R8,          ucr::TextureImage::Format::R8Srgb,
        ucr::TextureImage::Format::Rg8,         ucr::TextureImage::Format::Rgba8,
        ucr::TextureImage::Format::Rgba8Srgb,   ucr::TextureImage::Format::R16Float,
        ucr::TextureImage::Format::Rg16Float,   ucr::TextureImage::Format::Rgba16Float,
        ucr::TextureImage::Format::Rgba32Float,
    };

    // The same texels three ways: as the CPU backend holds them, as buffers on the host, and as
    // buffers on the GPU.
    std::vector<ucr::CpuTexture> cpuImages;
    for (const ucr::TextureImage::Format format : formats)
        for (const Shape& shape : shapes)
        {
            ucr::CpuTexture image;
            image.width = shape.width;
            image.height = shape.height;
            image.format = format;
            image.pixels =
                std::make_shared<const std::vector<uint8_t>>(randomTexels(random, format, shape.width, shape.height));
            int w = shape.width, h = shape.height;
            for (int level = 1; level < shape.levels; ++level)
            {
                w = std::max(1, w / 2);
                h = std::max(1, h / 2);
                ucr::TextureImage::MipLevel mip;
                mip.width = w;
                mip.height = h;
                mip.pixels = randomTexels(random, format, w, h);
                image.mips.push_back(std::move(mip));
            }
            cpuImages.push_back(std::move(image));
        }

    std::vector<UcrTextureGpu> table;
    for (size_t i = 0; i < cpuImages.size(); ++i)
    {
        UcrTextureGpu entry = {};
        entry.handle = i;
        // One entry in nine has no texels.
        entry.flags = i % 9 == 4 ? 0u : UCR_TEXTURE_LOADED;
        table.push_back(entry);
    }
    // A UDIM set of twelve tiles: the first images, a row of ten and two above it.
    const uint32_t udimId = uint32_t(table.size());
    {
        UcrTextureGpu set = {};
        set.flags = UCR_TEXTURE_UDIM;
        set.udimFirst = 0;
        set.udimCount = 12;
        table.push_back(set);
    }

    std::vector<UcrTexelLevel> hostLevels, deviceLevels;
    std::vector<UcrTexelImage> hostImages(cpuImages.size()), deviceImages(cpuImages.size());
    std::vector<size_t> firstLevel;
    for (const ucr::CpuTexture& image : cpuImages)
    {
        firstLevel.push_back(hostLevels.size());
        for (int level = 0; level < image.levelCount(); ++level)
        {
            UcrTexelLevel host;
            host.texels = image.levelTexels(level);
            host.width = image.levelWidth(level);
            host.height = image.levelHeight(level);
            hostLevels.push_back(host);
            UcrTexelLevel device = host;
            const size_t bytes = size_t(host.width) * size_t(host.height) * texelBytes(image.format);
            device.texels = reinterpret_cast<const uint8_t*>(uintptr_t(gpu.upload(host.texels, bytes)));
            deviceLevels.push_back(device);
        }
    }
    const CUdeviceptr dLevels = gpu.upload(deviceLevels);
    for (size_t i = 0; i < cpuImages.size(); ++i)
    {
        hostImages[i].levels = hostLevels.data() + firstLevel[i];
        hostImages[i].format = uint32_t(cpuImages[i].format);
        hostImages[i].count = cpuImages[i].levelCount();
        deviceImages[i] = hostImages[i];
        deviceImages[i].levels =
            reinterpret_cast<const UcrTexelLevel*>(uintptr_t(dLevels + firstLevel[i] * sizeof(UcrTexelLevel)));
    }
    UcrBufferTextures hostTextures;
    hostTextures.table = table.data();
    hostTextures.count = uint32_t(table.size());
    hostTextures.images = hostImages.data();
    hostTextures.srgb = ucr::CpuTexture::srgbTable();
    UcrBufferTextures deviceTextures = hostTextures;
    deviceTextures.table = reinterpret_cast<const UcrTextureGpu*>(uintptr_t(gpu.upload(table)));
    deviceTextures.images = reinterpret_cast<const UcrTexelImage*>(uintptr_t(gpu.upload(deviceImages)));
    deviceTextures.srgb = reinterpret_cast<const float*>(uintptr_t(gpu.upload(hostTextures.srgb, 256 * sizeof(float))));

    std::vector<ParityTextureJob> jobs(60000);
    for (ParityTextureJob& job : jobs)
    {
        std::memset(&job, 0, sizeof(job));
        // Now and then the UDIM set, and an id past the table.
        const float pick = random.unit();
        job.id = pick < 0.1f ? udimId : (pick < 0.11f ? uint32_t(table.size()) + 3u : random.bits() % udimId);
        job.addrU = random.bits() % 4u;
        job.addrV = random.chance(0.5f) ? job.addrU : random.bits() % 4u;
        job.u = job.id == udimId ? random.in(-0.5f, 10.5f) : random.in(-2.5f, 3.5f);
        job.v = job.id == udimId ? random.in(-0.5f, 2.5f) : random.in(-2.5f, 3.5f);
        // Exactly on texel edges and on the image's edges too.
        if (random.chance(0.05f))
            job.u = float(int(random.in(-2.0f, 3.0f)));
        if (random.chance(0.05f))
            job.v = float(random.bits() % 9u) / 8.0f;
        if (random.chance(0.5f))
        {
            const float size = std::pow(10.0f, random.in(-4.0f, 0.0f));
            job.dUvDx[0] = random.in(-1.0f, 1.0f) * size;
            job.dUvDx[1] = random.in(-1.0f, 1.0f) * size;
            job.dUvDy[0] = random.in(-1.0f, 1.0f) * size;
            job.dUvDy[1] = random.in(-1.0f, 1.0f) * size;
            job.lodBias = random.chance(0.5f) ? 0.0f : random.in(-1.5f, 1.5f);
        }
    }
    jobs[0].u = NAN;
    jobs[1].v = INFINITY;

    uint32_t count = uint32_t(jobs.size());
    CUdeviceptr dJobs = gpu.upload(jobs), dTextures = gpu.upload(&deviceTextures, sizeof(deviceTextures));
    CUdeviceptr dOut = gpu.allocate(jobs.size() * sizeof(ParityTextureResult));
    gpu.launch("parity_texture_kernel", count, {&dJobs, &dOut, &count, &dTextures});
    const std::vector<ParityTextureResult> fromGpu = gpu.download<ParityTextureResult>(dOut, jobs.size());

    // The CPU backend's own sampler has to be the shared one to the bit: it is the same code.
    ucr::CpuTextures production{table.data(), uint32_t(table.size()), cpuImages.data()};
    Tally wrapper{"cpu tex", 0.0, 0.0, 0.0}, tally{"textures", 1e-5, 0.0, 0.0};
    size_t found = 0;
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const ParityTextureJob& job = jobs[i];
        const ParityTextureResult cpu = parity_texture(job, hostTextures);
        float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool has = production.sample(job.id, job.u, job.v, job.addrU, job.addrV,
                                           ucr_make_float2(job.dUvDx[0], job.dUvDx[1]),
                                           ucr_make_float2(job.dUvDy[0], job.dUvDy[1]), job.lodBias, out);
        const bool sameWrapper = has == (cpu.found != 0u) && (!has || std::memcmp(out, cpu.rgba, sizeof(out)) == 0);
        wrapper.add(i, sameWrapper ? 0.0 : 1.0, sameWrapper);
        found += cpu.found;

        const ParityTextureResult& g = fromGpu[i];
        double worst = cpu.found != g.found ? kOtherOutcome : 0.0;
        for (int c = 0; c < 4; ++c)
            worst = std::max(worst, apart(cpu.rgba[c], g.rgba[c], 1e-2));
        tally.add(i, worst, std::memcmp(&cpu, &g, sizeof(cpu)) == 0);
    }
    wrapper.report();
    tally.report();
    if (gVerbose)
        std::printf("          %zu of %zu lookups found texels\n", found, jobs.size());
}

// The same in the GPU's texture hardware (texture_objects.h), which OptiX renders with, on the arrays and
// samplers the device makes of an image. It blends texels and levels in steps of 1/256, so what a lookup
// may be off by is a share of what the texels differ by. At the centre of a texel there is nothing to blend,
// but it decodes sRGB with fewer bits than the CPU: off by less than half of what a byte's last step is, and
// to neither side on average.
void testTextureHardware(Gpu& gpu)
{
    Random random(6);
    struct Shape
    {
        int width, height;
    };
    const Shape shapes[] = {{37, 23}, {64, 64}, {16, 8}, {1, 1}, {5, 131}};
    const ucr::TextureImage::Format formats[] = {
        ucr::TextureImage::Format::R8,          ucr::TextureImage::Format::R8Srgb,
        ucr::TextureImage::Format::Rg8,         ucr::TextureImage::Format::Rgba8,
        ucr::TextureImage::Format::Rgba8Srgb,   ucr::TextureImage::Format::R16Float,
        ucr::TextureImage::Format::Rg16Float,   ucr::TextureImage::Format::Rgba16Float,
        ucr::TextureImage::Format::Rgba32Float,
    };

    std::vector<ucr::CpuTexture> cpuImages;
    std::vector<std::unique_ptr<ucr::optix::TextureArray>> arrays;
    std::vector<UcrTextureGpu> hostTable;
    std::vector<UcrTextureOptix> table;
    std::vector<double> range;  // of an image's values
    for (const ucr::TextureImage::Format format : formats)
        for (const Shape& shape : shapes)
        {
            ucr::TextureImage image;
            image.width = shape.width;
            image.height = shape.height;
            image.format = format;
            const auto texels =
                std::make_shared<const std::vector<uint8_t>>(randomTexels(random, format, shape.width, shape.height));
            image.reload = [texels] { return *texels; };
            cpuImages.push_back({texels, shape.width, shape.height, format, ucr::buildTextureMipChain(image)});
            arrays.push_back(std::make_unique<ucr::optix::TextureArray>());
            std::string why;
            if (!arrays.back()->create(image, *texels, &why))
            {
                std::fprintf(stderr, "%s\n", why.c_str());
                ++gFailures;
                return;
            }
            UcrTextureGpu host = {};
            host.handle = hostTable.size();
            host.flags = UCR_TEXTURE_LOADED;
            hostTable.push_back(host);
            UcrTextureOptix entry = {};
            entry.flags = host.flags;
            arrays.back()->describe(&entry);
            table.push_back(entry);
            range.push_back(format == ucr::TextureImage::Format::Rgba32Float ? 52.0
                            : format >= ucr::TextureImage::Format::R16Float  ? 4.0
                                                                             : 1.0);
        }
    const uint32_t udimId = uint32_t(table.size());
    {
        UcrTextureGpu host = {};
        host.flags = UCR_TEXTURE_UDIM;
        host.udimCount = 12;
        hostTable.push_back(host);
        UcrTextureOptix entry = {};
        entry.flags = host.flags;
        entry.udimCount = host.udimCount;
        table.push_back(entry);
        range.push_back(1.0);
    }

    std::vector<ParityTextureJob> jobs(60000);
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        ParityTextureJob& job = jobs[i];
        std::memset(&job, 0, sizeof(job));
        job.id = random.chance(0.1f) ? udimId : random.bits() % udimId;
        job.addrU = random.bits() % 4u;
        job.addrV = random.chance(0.5f) ? job.addrU : random.bits() % 4u;
        if (i % 2 == 0 && job.id != udimId)
        {
            // The centre of a texel, in some repeat of the image.
            const ucr::CpuTexture& image = cpuImages[job.id];
            const uint32_t x = random.bits() % uint32_t(image.width), y = random.bits() % uint32_t(image.height);
            job.u = (float(x) + 0.5f) / float(image.width) + float(int(random.bits() % 5u) - 2);
            job.v = (float(y) + 0.5f) / float(image.height) + float(int(random.bits() % 5u) - 2);
            continue;
        }
        job.u = job.id == udimId ? random.in(-0.5f, 10.5f) : random.in(-2.5f, 3.5f);
        job.v = job.id == udimId ? random.in(-0.5f, 2.5f) : random.in(-2.5f, 3.5f);
        if (random.chance(0.7f))
        {
            const float size = std::pow(10.0f, random.in(-3.0f, 0.5f));
            job.dUvDx[0] = random.in(-1.0f, 1.0f) * size;
            job.dUvDx[1] = random.in(-1.0f, 1.0f) * size;
            job.dUvDy[0] = random.in(-1.0f, 1.0f) * size;
            job.dUvDy[1] = random.in(-1.0f, 1.0f) * size;
            job.lodBias = random.chance(0.5f) ? 0.0f : random.in(-1.5f, 1.5f);
        }
    }
    jobs[1].u = NAN;
    jobs[3].v = INFINITY;

    UcrOptixTextures deviceTextures = {};
    deviceTextures.table = reinterpret_cast<const UcrTextureOptix*>(uintptr_t(gpu.upload(table)));
    deviceTextures.count = uint32_t(table.size());
    uint32_t count = uint32_t(jobs.size());
    CUdeviceptr dJobs = gpu.upload(jobs), dTextures = gpu.upload(&deviceTextures, sizeof(deviceTextures));
    CUdeviceptr dOut = gpu.allocate(jobs.size() * sizeof(ParityTextureResult));
    gpu.launch("parity_texture_hardware_kernel", count, {&dJobs, &dOut, &count, &dTextures});
    const std::vector<ParityTextureResult> fromGpu = gpu.download<ParityTextureResult>(dOut, jobs.size());

    ucr::CpuTextures production{hostTable.data(), uint32_t(hostTable.size()), cpuImages.data()};
    Tally centres{"texels", 1e-4, 0.0, 0.0}, srgb{"srgb", 0.5 * 2.28 / 255.0, 0.0, 0.0},
        blends{"blends", 1.0 / 100.0, 0.0, 0.0};
    double bias = 0.0;
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        const ParityTextureJob& job = jobs[i];
        float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool has = production.sample(job.id, job.u, job.v, job.addrU, job.addrV,
                                           ucr_make_float2(job.dUvDx[0], job.dUvDx[1]),
                                           ucr_make_float2(job.dUvDy[0], job.dUvDy[1]), job.lodBias, out);
        const ParityTextureResult& g = fromGpu[i];
        double worst = has != (g.found != 0u) ? kOtherOutcome : 0.0;
        for (int c = 0; c < 4; ++c)
            worst = std::max(worst, std::abs(double(out[c]) - double(g.rgba[c])) / range[job.id]);
        const bool centre = i % 2 == 0 && job.id != udimId;
        const bool decoded = centre && (cpuImages[job.id].format == ucr::TextureImage::Format::R8Srgb ||
                                        cpuImages[job.id].format == ucr::TextureImage::Format::Rgba8Srgb);
        if (decoded)
            bias += double(g.rgba[0]) - double(out[0]);
        (decoded ? srgb : centre ? centres : blends).add(i, worst, has && std::memcmp(out, g.rgba, sizeof(out)) == 0);
    }
    centres.report();
    srgb.report();
    blends.report();
    bias /= double(std::max<size_t>(srgb.jobs, 1));
    if (std::abs(bias) > 2e-4)
        ++gFailures;
    std::printf("          sRGB decoded in hardware is off by %.1e on average (allowed 2e-04)\n", bias);
}

// ---------------------------------------------------------------------------------------------
// Material programs: every MaterialX nodedef with numeric outputs that the oracle tests, its
// inputs fed through primvars so nothing folds away.

int testMaterials(Gpu& gpu, const std::string& libraries)
{
    mx::DocumentPtr library = mx::createDocument();
    try
    {
        mx::loadLibraries({"targets", "stdlib", "pbrlib", "bxdf", "cmlib"}, mx::FileSearchPath(libraries), library);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "cannot load MaterialX libraries: %s\n", e.what());
        return 2;
    }
    const ucr::MaterialCompiler compiler(library);

    // As material_oracle_test.mm: what depends on geometry, textures or time is left out.
    static const std::set<std::string> skipCategories = {
        "position", "normal", "tangent", "bitangent", "texcoord", "geomcolor",
        "geompropvalue", "geompropvalueuniform", "time", "frame",
        "transformpoint", "transformvector", "transformnormal",
        "image", "tiledimage", "triplanarprojection", "UsdUVTexture",
        "UsdPrimvarReader", "ambientocclusion", "curvature", "facingratio", "viewdirection",
        "randomfloat", "randomcolor", "geomname",
    };
    static const std::set<std::string> skipOutputTypes = {
        "surfaceshader", "displacementshader", "volumeshader", "lightshader", "material",
        "BSDF", "EDF", "VDF", "matrix33", "matrix44", "string", "filename"};

    std::vector<ParityMaterialJob> jobs;
    std::vector<std::string> labels;
    std::vector<UcrInstr> code;
    std::vector<float> constants, primvars;
    std::vector<ucr::CompiledMaterial> compiled;
    for (const mx::NodeDefPtr& def : library->getNodeDefs())
    {
        if (skipCategories.count(def->getNodeString()))
            continue;
        bool hasFile = false;
        for (const mx::InputPtr& in : def->getActiveInputs())
            hasFile = hasFile || in->getType() == "filename";
        if (hasFile)
            continue;
        const std::vector<mx::OutputPtr> outputs = def->getActiveOutputs();
        const std::map<std::string, InputSpec> inputs = chooseInputs(def);
        for (const mx::OutputPtr& output : outputs)
        {
            if (skipOutputTypes.count(output->getType()) || typeWidth(output->getType()) == 0)
                continue;
            std::map<std::string, Float4> values;
            const ucr::NetworkDesc network =
                buildProbeNetwork(def->getName(), output->getName(), output->getType(), inputs, true, &values);
            Resources resources;
            ucr::CompiledMaterial material;
            compiler.compile(network, resources, &material);
            if (!material.warnings.empty())
                continue;
            ParityMaterialJob job = {};
            job.codeOffset = uint32_t(code.size());
            job.codeCount = uint32_t(material.code.size());
            job.constOffset = uint32_t(constants.size());
            job.primvarOffset = uint32_t(primvars.size() / 4);
            job.primvarCount = uint32_t(resources.names.size());
            std::memcpy(job.initialSlots, material.slots, sizeof(job.initialSlots));
            code.insert(code.end(), material.code.begin(), material.code.end());
            constants.insert(constants.end(), material.constants.begin(), material.constants.end());
            for (const std::string& name : resources.names)
            {
                const auto it = values.find(name);
                const Float4 v = it != values.end() ? it->second : Float4{0, 0, 0, 0};
                primvars.insert(primvars.end(), {v.x, v.y, v.z, v.w});
            }
            jobs.push_back(job);
            labels.push_back(def->getName() + (outputs.size() > 1 ? "." + output->getName() : ""));
        }
    }
    if (jobs.empty())
    {
        std::fprintf(stderr, "no material cases\n");
        return 1;
    }

    uint32_t count = uint32_t(jobs.size());
    CUdeviceptr dJobs = gpu.upload(jobs), dCode = gpu.upload(code), dConstants = gpu.upload(constants);
    CUdeviceptr dPrimvars = gpu.upload(primvars);
    CUdeviceptr dOut = gpu.allocate(jobs.size() * UCR_SLOT_STORAGE * sizeof(float));
    gpu.launch("parity_material_kernel", count, {&dJobs, &dOut, &count, &dCode, &dConstants, &dPrimvars});
    const std::vector<float> fromGpu = gpu.download<float>(dOut, jobs.size() * UCR_SLOT_STORAGE);

    Tally tally{"materials", 1e-5, 0.0, 0.0};
    for (size_t i = 0; i < jobs.size(); ++i)
    {
        float cpu[UCR_SLOT_STORAGE];
        parity_material(jobs[i], code.data(), constants.data(), primvars.data(), cpu);
        const float* g = &fromGpu[i * UCR_SLOT_STORAGE];
        double worst = 0.0;
        for (int s = 0; s < int(UCR_SLOT_STORAGE); ++s)
            worst = std::max(worst, apart(cpu[s], g[s], 1e-2));
        if (worst > tally.tolerance)
            std::printf("  %s: differs by %.3e\n", labels[i].c_str(), worst);
        tally.add(i, worst, std::memcmp(cpu, g, sizeof(cpu)) == 0);
    }
    tally.report();
    return 0;
}

}  // namespace
}  // namespace ucr::parity

using namespace ucr::parity;

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: cuda_parity_test <MaterialX libraries folder> <cuda_parity_kernels.ptx> "
                             "[--approximate] [--verbose]\n");
        return 2;
    }
    for (int i = 3; i < argc; ++i)
    {
        gVerbose = gVerbose || std::string(argv[i]) == "--verbose";
        gApproximate = gApproximate || std::string(argv[i]) == "--approximate";
    }

    Gpu gpu;
    const int opened = gpu.open(argv[2]);
    if (opened == 77)
    {
        std::printf("skipped: no CUDA device\n");
        return 77;
    }
    if (opened != 0)
        return 1;

    testRng(gpu);
    testBsdf(gpu);
    testHair(gpu);
    testLights(gpu);
    testTextures(gpu);
    testTextureHardware(gpu);
    const int materials = testMaterials(gpu, argv[1]);
    if (materials != 0)
        return materials;

    if (gFailures != 0)
    {
        std::printf("%d families differ between CUDA and the CPU\n", gFailures);
        return 1;
    }
    std::printf("CUDA and the CPU agree\n");
    return 0;
}
