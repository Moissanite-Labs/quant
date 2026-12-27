// ane_runner.mm - High-precision CoreML / ANE tomography harness with MLComputePlan,
// MLState, IOSurface/CVPixelBuffer zero-copy, IOReport (AMC/SLC/PMP/SoC/IRQ), and AppleSMC telemetry.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#import <mach/mach_time.h>
#import <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <string>
#include <algorithm>
#include <atomic>
#include <thread>

// ============================================================================
// Mach timebase helper
// ============================================================================
static double g_ticks_to_us = 1.0 / 24.0;
static void init_timebase(void) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_ticks_to_us = ((double)tb.numer / (double)tb.denom) / 1000.0;
}
static inline uint64_t now_ticks(void) {
    return mach_continuous_time();
}

// ============================================================================
// AppleSMC Unprivileged Read-Only Client
// ============================================================================
typedef struct {
    uint32_t key;
    struct { uint8_t major, minor, build, reserved[1]; uint16_t release; } vers;
    struct { uint16_t version, length; uint32_t cpuPLimit, gpuPLimit, memPLimit; } pLimitData;
    struct { uint32_t dataSize, dataType; uint8_t dataAttributes; } keyInfo;
    uint8_t result;
    uint8_t status;
    uint8_t data8;
    uint32_t data32;
    uint8_t bytes[32];
} SMCKeyData_t;

static uint32_t smc_str2key(const char *s) {
    return ((uint32_t)(uint8_t)s[0] << 24) | ((uint32_t)(uint8_t)s[1] << 16) |
           ((uint32_t)(uint8_t)s[2] << 8)  | ((uint32_t)(uint8_t)s[3]);
}

struct SMCClient {
    io_connect_t conn = 0;
    bool open_ok = false;

    void open() {
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
        if (!svc) return;
        kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
        IOObjectRelease(svc);
        open_ok = (kr == KERN_SUCCESS);
    }
    void close() {
        if (open_ok && conn) {
            IOServiceClose(conn);
            conn = 0;
            open_ok = false;
        }
    }
    bool read_float(const char *keyStr, double *outVal) {
        if (!open_ok || strlen(keyStr) != 4) return false;
        SMCKeyData_t inS = {}, outS = {};
        uint32_t k = smc_str2key(keyStr);
        inS.key = k;
        inS.data8 = 9; // kSMCGetKeyInfo
        size_t outSz = sizeof(outS);
        if (IOConnectCallStructMethod(conn, 2, &inS, sizeof(inS), &outS, &outSz) != KERN_SUCCESS) return false;
        uint32_t sz = outS.keyInfo.dataSize;
        uint32_t dt = outS.keyInfo.dataType;
        if (sz == 0 || sz > 32) return false;

        memset(&inS, 0, sizeof(inS));
        memset(&outS, 0, sizeof(outS));
        inS.key = k;
        inS.keyInfo.dataSize = sz;
        inS.data8 = 5; // kSMCReadKey
        outSz = sizeof(outS);
        if (IOConnectCallStructMethod(conn, 2, &inS, sizeof(inS), &outS, &outSz) != KERN_SUCCESS || outS.result != 0)
            return false;

        uint32_t flt_type = smc_str2key("flt ");
        uint32_t sp78_type = smc_str2key("sp78");
        if (dt == flt_type && sz == 4) {
            float f = 0;
            memcpy(&f, outS.bytes, 4);
            if (!isfinite(f)) return false;
            *outVal = (double)f;
            return true;
        } else if (dt == sp78_type && sz == 2) {
            int16_t raw = (int16_t)(((uint16_t)outS.bytes[0] << 8) | outS.bytes[1]);
            *outVal = (double)raw / 256.0;
            return true;
        }
        return false;
    }
};

static const char *kSMCWatchKeys[] = {
    // ANE thermal sensors (known + adjacent)
    "Ta05", "Ta06", "Ta0D", "Ta0E", "Ta00", "Ta01", "Ta02", "Ta04", "Ta08", "Ta09", "Ta0A", "Ta0C",
    // Reference CPU/GPU/SoC thermal sensors
    "Tp00", "Tg04",
    // System & SoC power rails
    "PSTR", "PPBR", "PSVR", "PSVC", "PHPC", "PHPS", "PMVR", "PMVC", "PSDR", "PPMC", "PPSC", "PZC0", "PZC1", "PH0R", "PH1R", "PHPM",
    // Individual buck power keys
    "PP0b", "PP1b", "PP2b", "PP3b", "PP4b", "PP5b", "PP6b", "PP7b", "PP8b", "PP9b", "PPab",
    "PR0b", "PR1b", "PR2b", "PR3b", "PR4b", "PR5b", "PR6b", "PR8b", "PR9b", "PRab",
    // CLVR SPMI voltages (5 buses x 4 ch) - watch which jumps from ~0V when ANE wakes!
    "VC10", "VC11", "VC12", "VC13",
    "VC20", "VC21", "VC22", "VC23",
    "VC30", "VC31", "VC32", "VC33",
    "VC40", "VC41", "VC42", "VC43",
    "VC50", "VC51", "VC52", "VC53",
    // PMU buck voltages & currents
    "VP0b", "VP1b", "VP2b", "VP3b", "VP4b", "VP5b", "VP6b", "VP7b", "VP8b", "VP9b", "VPab",
    "IP0b", "IP1b", "IP2b", "IP3b", "IP4b", "IP5b", "IP6b", "IP7b", "IP8b", "IP9b", "IPab",
    "IPMC", "IPSC",
    NULL
};

static NSMutableDictionary *sample_smc_keys(SMCClient &smc, bool full_scan) {
    NSMutableDictionary *d = [NSMutableDictionary dictionary];
    if (!smc.open_ok) return d;
    for (int i = 0; kSMCWatchKeys[i] != NULL; i++) {
        const char *k = kSMCWatchKeys[i];
        if (!full_scan) {
            // Fast set during micro-sweeps
            if (!(k[0] == 'T' && (k[1] == 'a' || k[1] == 'p' || k[1] == 'g')) &&
                !(strcmp(k, "PSTR") == 0 || strcmp(k, "PSVR") == 0 || strcmp(k, "PSVC") == 0 ||
                  strcmp(k, "PHPC") == 0 || strcmp(k, "PHPS") == 0 || strcmp(k, "PMVR") == 0 ||
                  strcmp(k, "PSDR") == 0 || strcmp(k, "PPBR") == 0 ||
                  strncmp(k, "VC4", 3) == 0 || strncmp(k, "VC5", 3) == 0 ||
                  strncmp(k, "VC1", 3) == 0 || strncmp(k, "VC2", 3) == 0 || strncmp(k, "VC3", 3) == 0)) {
                continue;
            }
        }
        double v = 0;
        if (smc.read_float(k, &v)) {
            d[[NSString stringWithUTF8String:k]] = @(v);
        }
    }
    return d;
}

// ============================================================================
// libIOReport.dylib Dynamic Telemetry Client
// ============================================================================
typedef CFDictionaryRef (*IOReportCopyChannelsInGroup_fn)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void (*IOReportMergeChannels_fn)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef void* (*IOReportCreateSubscription_fn)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*IOReportCreateSamples_fn)(void*, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*IOReportCreateSamplesDelta_fn)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef void (*IOReportIterate_fn)(CFDictionaryRef, int (^)(CFDictionaryRef));
typedef CFStringRef (*IOReportChannelGetGroup_fn)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetSubGroup_fn)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetChannelName_fn)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetUnitLabel_fn)(CFDictionaryRef);
typedef int (*IOReportChannelGetFormat_fn)(CFDictionaryRef);
typedef int64_t (*IOReportSimpleGetIntegerValue_fn)(CFDictionaryRef, int32_t);
typedef int32_t (*IOReportStateGetCount_fn)(CFDictionaryRef);
typedef CFStringRef (*IOReportStateGetNameForIndex_fn)(CFDictionaryRef, int32_t);
typedef int64_t (*IOReportStateGetResidency_fn)(CFDictionaryRef, int32_t);

struct IOReportClient {
    void *lib = NULL;
    IOReportCopyChannelsInGroup_fn copyInGroup = NULL;
    IOReportMergeChannels_fn mergeCh = NULL;
    IOReportCreateSubscription_fn createSub = NULL;
    IOReportCreateSamples_fn createSamples = NULL;
    IOReportCreateSamplesDelta_fn createDelta = NULL;
    IOReportIterate_fn iterate = NULL;
    IOReportChannelGetGroup_fn getGroup = NULL;
    IOReportChannelGetSubGroup_fn getSubGroup = NULL;
    IOReportChannelGetChannelName_fn getName = NULL;
    IOReportChannelGetUnitLabel_fn getUnit = NULL;
    IOReportChannelGetFormat_fn getFormat = NULL;
    IOReportSimpleGetIntegerValue_fn getSimple = NULL;
    IOReportStateGetCount_fn getStateCount = NULL;
    IOReportStateGetNameForIndex_fn getStateName = NULL;
    IOReportStateGetResidency_fn getStateRes = NULL;

    void *sub = NULL;
    CFMutableDictionaryRef subCh = NULL;
    bool ok = false;

    void init() {
        lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
        if (!lib) return;
        copyInGroup = (IOReportCopyChannelsInGroup_fn)dlsym(lib, "IOReportCopyChannelsInGroup");
        mergeCh = (IOReportMergeChannels_fn)dlsym(lib, "IOReportMergeChannels");
        createSub = (IOReportCreateSubscription_fn)dlsym(lib, "IOReportCreateSubscription");
        createSamples = (IOReportCreateSamples_fn)dlsym(lib, "IOReportCreateSamples");
        createDelta = (IOReportCreateSamplesDelta_fn)dlsym(lib, "IOReportCreateSamplesDelta");
        iterate = (IOReportIterate_fn)dlsym(lib, "IOReportIterate");
        getGroup = (IOReportChannelGetGroup_fn)dlsym(lib, "IOReportChannelGetGroup");
        getSubGroup = (IOReportChannelGetSubGroup_fn)dlsym(lib, "IOReportChannelGetSubGroup");
        getName = (IOReportChannelGetChannelName_fn)dlsym(lib, "IOReportChannelGetChannelName");
        getUnit = (IOReportChannelGetUnitLabel_fn)dlsym(lib, "IOReportChannelGetUnitLabel");
        getFormat = (IOReportChannelGetFormat_fn)dlsym(lib, "IOReportChannelGetFormat");
        getSimple = (IOReportSimpleGetIntegerValue_fn)dlsym(lib, "IOReportSimpleGetIntegerValue");
        getStateCount = (IOReportStateGetCount_fn)dlsym(lib, "IOReportStateGetCount");
        getStateName = (IOReportStateGetNameForIndex_fn)dlsym(lib, "IOReportStateGetNameForIndex");
        getStateRes = (IOReportStateGetResidency_fn)dlsym(lib, "IOReportStateGetResidency");
        if (!copyInGroup || !mergeCh || !createSub || !createSamples || !createDelta || !iterate) return;

        NSArray<NSString *> *groups = @[
            @"AMC Stats",
            @"SoC Stats",
            @"PMP",
            @"Interrupt Statistics (by index)",
            @"GPU Stats",
            @"Energy Model"
        ];
        CFMutableDictionaryRef merged = NULL;
        for (NSString *g in groups) {
            CFDictionaryRef ch = copyInGroup((__bridge CFStringRef)g, NULL, 0, 0, 0);
            if (!ch) continue;
            if (!merged) {
                merged = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
            } else {
                mergeCh(merged, ch, NULL);
            }
            CFRelease(ch);
        }
        if (!merged) return;
        sub = createSub(NULL, merged, &subCh, 0, NULL);
        CFRelease(merged);
        ok = (sub != NULL && subCh != NULL);
    }

    CFDictionaryRef sample() {
        if (!ok) return NULL;
        return createSamples(sub, subCh, NULL);
    }

    NSDictionary *summarize_delta(CFDictionaryRef s1, CFDictionaryRef s2) {
        if (!ok || !s1 || !s2) return @{};
        CFDictionaryRef delta = createDelta(s1, s2, NULL);
        if (!delta) return @{};

        NSMutableDictionary *amc = [NSMutableDictionary dictionary];
        NSMutableDictionary *dsid = [NSMutableDictionary dictionary];
        NSMutableDictionary *soc = [NSMutableDictionary dictionary];
        NSMutableDictionary *pmp = [NSMutableDictionary dictionary];
        NSMutableDictionary *irq = [NSMutableDictionary dictionary];
        NSMutableDictionary *energy = [NSMutableDictionary dictionary];

        iterate(delta, ^int(CFDictionaryRef ch) {
            NSString *grp = getGroup(ch) ? (__bridge NSString *)getGroup(ch) : @"";
            NSString *sg = getSubGroup(ch) ? (__bridge NSString *)getSubGroup(ch) : @"";
            NSString *name = getName(ch) ? (__bridge NSString *)getName(ch) : @"";
            int fmt = getFormat ? getFormat(ch) : -1;

            if ([grp isEqualToString:@"AMC Stats"]) {
                if ([sg isEqualToString:@"Perf Counters"] && fmt == 1) {
                    NSString *n = [name stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                    if ([n hasPrefix:@"ANE0"] || [n hasPrefix:@"ANE1"] ||
                        [n hasPrefix:@"GFX"] || [n hasPrefix:@"PCPU"] || [n hasPrefix:@"ECPU"] ||
                        [n isEqualToString:@"DCS"] || [n isEqualToString:@"DCS RD"] || [n isEqualToString:@"DCS WR"]) {
                        amc[n] = @(getSimple(ch, 0));
                    }
                } else if ([sg isEqualToString:@"DSID Group Stats"] && fmt == 1) {
                    int64_t v = getSimple(ch, 0);
                    dsid[name] = @(v);
                }
            } else if ([grp isEqualToString:@"SoC Stats"]) {
                if (([sg isEqualToString:@"Cluster Power States"] &&
                     ([name isEqualToString:@"ANE0"] || [name isEqualToString:@"ANE1"] || [name isEqualToString:@"AFR"] ||
                      [name isEqualToString:@"PACC0"] || [name isEqualToString:@"PACC1"] || [name isEqualToString:@"EACC"])) ||
                    ([sg isEqualToString:@"Events"] &&
                     ([name containsString:@"ANE"] || [name hasPrefix:@"DCS_F"] || [name hasPrefix:@"AFR_"]))) {
                    if (fmt == 2) {
                        int sc = getStateCount(ch);
                        NSMutableDictionary *st = [NSMutableDictionary dictionary];
                        int64_t total_nonzero = 0;
                        for (int i = 0; i < sc && i < 32; i++) {
                            CFStringRef sn = getStateName(ch, i);
                            int64_t r = getStateRes(ch, i);
                            NSString *sk = sn ? (__bridge NSString *)sn : [NSString stringWithFormat:@"%d", i];
                            st[sk] = @(r);
                            total_nonzero += r;
                        }
                        if (total_nonzero > 0 || [name isEqualToString:@"ANE0"] || [name isEqualToString:@"ANE1"]) {
                            soc[[NSString stringWithFormat:@"%@/%@", sg, name]] = st;
                        }
                    }
                }
            } else if ([grp isEqualToString:@"PMP"]) {
                if ([name containsString:@"ANE"] || [sg containsString:@"ANE"] ||
                    ([sg isEqualToString:@"DCS BW"] && [name isEqualToString:@"RD+WR"]) ||
                    ([sg isEqualToString:@"DCS Floor"] && [name isEqualToString:@"DCS-BW"])) {
                    if (fmt == 2) {
                        int sc = getStateCount(ch);
                        NSMutableDictionary *st = [NSMutableDictionary dictionary];
                        int64_t any = 0;
                        for (int i = 0; i < sc && i < 32; i++) {
                            CFStringRef sn = getStateName(ch, i);
                            int64_t r = getStateRes(ch, i);
                            if (r != 0) {
                                NSString *sk = sn ? [(__bridge NSString *)sn stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]] : [NSString stringWithFormat:@"%d", i];
                                st[sk] = @(r);
                                any += r;
                            }
                        }
                        if (any != 0) {
                            pmp[[NSString stringWithFormat:@"%@/%@", sg, name]] = st;
                        }
                    }
                }
            } else if ([grp isEqualToString:@"Interrupt Statistics (by index)"]) {
                if ([sg containsString:@"ane0"] || [sg containsString:@"ane1"]) {
                    NSString *n = [name stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
                    if (fmt == 1) {
                        irq[[NSString stringWithFormat:@"%@/%@", sg, n]] = @(getSimple(ch, 0));
                    }
                }
            } else if ([grp isEqualToString:@"Energy Model"]) {
                if ([name isEqualToString:@"ANE0"] || [name isEqualToString:@"DCS0"] || [name isEqualToString:@"DRAM0"] ||
                    [name isEqualToString:@"GPU Energy"]) {
                    if (fmt == 1) energy[name] = @(getSimple(ch, 0));
                }
            } else if ([grp isEqualToString:@"GPU Stats"]) {
                if ([name isEqualToString:@"GPU Energy"] || [sg isEqualToString:@"GPU Performance States"]) {
                    if (fmt == 1) {
                        energy[[NSString stringWithFormat:@"GPU/%@", name]] = @(getSimple(ch, 0));
                    } else if (fmt == 2 && [name isEqualToString:@"GPUPH"]) {
                        int sc = getStateCount(ch);
                        NSMutableDictionary *st = [NSMutableDictionary dictionary];
                        for (int i = 0; i < sc && i < 16; i++) {
                            int64_t r = getStateRes(ch, i);
                            if (r != 0) {
                                CFStringRef sn = getStateName(ch, i);
                                st[sn ? (__bridge NSString *)sn : [NSString stringWithFormat:@"%d", i]] = @(r);
                            }
                        }
                        if (st.count > 0) soc[@"GPU/GPUPH"] = st;
                    }
                }
            }
            return 0;
        });

        CFRelease(delta);
        return @{
            @"amc": amc,
            @"dsid": dsid,
            @"soc": soc,
            @"pmp": pmp,
            @"irq": irq,
            @"energy": energy
        };
    }

    void close() {
        if (subCh) { CFRelease(subCh); subCh = NULL; }
    }
};

// ============================================================================
// MLComputePlan inspection helper
// ============================================================================
static NSString *device_name(id<MLComputeDeviceProtocol> dev) {
    if (!dev) return @"none";
    if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) return @"ANE";
    if ([dev isKindOfClass:[MLGPUComputeDevice class]]) return @"GPU";
    if ([dev isKindOfClass:[MLCPUComputeDevice class]]) return @"CPU";
    return NSStringFromClass([dev class]);
}

static NSDictionary *inspect_compute_plan(NSURL *compiledURL, MLModelConfiguration *cfg) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block MLComputePlan *plan = nil;
    __block NSError *planErr = nil;

    [MLComputePlan loadContentsOfURL:compiledURL configuration:cfg completionHandler:^(MLComputePlan * _Nullable cp, NSError * _Nullable err) {
        plan = cp;
        planErr = err;
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    if (!plan) {
        return @{@"error": planErr ? [planErr localizedDescription] : @"unknown"};
    }

    NSMutableDictionary *res = [NSMutableDictionary dictionary];
    NSMutableArray *opsList = [NSMutableArray array];
    int n_ane = 0, n_gpu = 0, n_cpu = 0, n_other = 0;
    double c_ane = 0, c_gpu = 0, c_cpu = 0, c_total = 0;
    NSInteger ane_cores = -1;

    MLModelStructure *st = plan.modelStructure;
    if (st.program) {
        res[@"type"] = @"MLProgram";
        NSDictionary<NSString *, MLModelStructureProgramFunction *> *funcs = st.program.functions;
        for (NSString *fname in funcs) {
            MLModelStructureProgramFunction *fn = funcs[fname];
            NSArray<MLModelStructureProgramOperation *> *ops = fn.block.operations;
            for (MLModelStructureProgramOperation *op in ops) {
                MLComputePlanDeviceUsage *du = [plan computeDeviceUsageForMLProgramOperation:op];
                MLComputePlanCost *cost = [plan estimatedCostOfMLProgramOperation:op];
                NSString *pref = du ? device_name(du.preferredComputeDevice) : @"none";
                double w = cost ? cost.weight : 0.0;

                NSMutableArray *supp = [NSMutableArray array];
                if (du) {
                    for (id<MLComputeDeviceProtocol> d in du.supportedComputeDevices) {
                        [supp addObject:device_name(d)];
                        if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                            ane_cores = ((MLNeuralEngineComputeDevice *)d).totalCoreCount;
                        }
                    }
                    if ([du.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                        ane_cores = ((MLNeuralEngineComputeDevice *)du.preferredComputeDevice).totalCoreCount;
                    }
                }

                // Skip pure const metadata ops from compute tally? Keep separate!
                bool is_const = [op.operatorName isEqualToString:@"const"];
                if (!is_const) {
                    if ([pref isEqualToString:@"ANE"]) { n_ane++; c_ane += w; }
                    else if ([pref isEqualToString:@"GPU"]) { n_gpu++; c_gpu += w; }
                    else if ([pref isEqualToString:@"CPU"]) { n_cpu++; c_cpu += w; }
                    else { n_other++; }
                    c_total += w;

                    if (opsList.count < 200) {
                        [opsList addObject:@{
                            @"fn": fname,
                            @"op": op.operatorName,
                            @"preferred": pref,
                            @"supported": supp,
                            @"cost": @(w)
                        }];
                    }
                }
            }
        }
    } else if (st.neuralNetwork) {
        res[@"type"] = @"NeuralNetwork";
        for (MLModelStructureNeuralNetworkLayer *layer in st.neuralNetwork.layers) {
            MLComputePlanDeviceUsage *du = [plan computeDeviceUsageForNeuralNetworkLayer:layer];
            NSString *pref = du ? device_name(du.preferredComputeDevice) : @"none";
            NSMutableArray *supp = [NSMutableArray array];
            if (du) {
                for (id<MLComputeDeviceProtocol> d in du.supportedComputeDevices) {
                    [supp addObject:device_name(d)];
                    if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                        ane_cores = ((MLNeuralEngineComputeDevice *)d).totalCoreCount;
                    }
                }
            }
            if ([pref isEqualToString:@"ANE"]) n_ane++;
            else if ([pref isEqualToString:@"GPU"]) n_gpu++;
            else if ([pref isEqualToString:@"CPU"]) n_cpu++;
            else n_other++;

            if (opsList.count < 200) {
                [opsList addObject:@{
                    @"name": layer.name,
                    @"op": layer.type,
                    @"preferred": pref,
                    @"supported": supp
                }];
            }
        }
    } else {
        res[@"type"] = @"other";
    }

    res[@"ane_total_cores"] = @(ane_cores);
    res[@"counts"] = @{@"ANE": @(n_ane), @"GPU": @(n_gpu), @"CPU": @(n_cpu), @"other": @(n_other)};
    res[@"cost_weights"] = @{@"ANE": @(c_ane), @"GPU": @(c_gpu), @"CPU": @(c_cpu), @"total": @(c_total)};
    res[@"ops"] = opsList;
    return res;
}

// ============================================================================
// Input creation helpers (MLMultiArray / IOSurface CVPixelBuffer)
// ============================================================================
static void fill_multiarray(MLMultiArray *arr, NSString *mode, NSString *binPath) {
    NSInteger count = arr.count;
    MLMultiArrayDataType dt = arr.dataType;

    if (binPath) {
        NSData *data = [NSData dataWithContentsOfFile:binPath];
        if (data) {
            size_t elemSize = (dt == MLMultiArrayDataTypeFloat16) ? 2 : 4;
            size_t copyBytes = MIN((size_t)data.length, (size_t)count * elemSize);
            [arr getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
                memcpy(mutableBytes, data.bytes, MIN(copyBytes, (size_t)size));
            }];
            return;
        }
    }

    // Deterministic non-constant values to avoid zero/constant compression shortcuts!
    [arr getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
        uint64_t state = 0x9e3779b97f4a7c15ULL;
        if (dt == MLMultiArrayDataTypeFloat16) {
            __fp16 *p = (__fp16 *)mutableBytes;
            for (NSInteger i = 0; i < count; i++) {
                float v = 0.0f;
                if ([mode isEqualToString:@"ones"]) v = 1.0f;
                else if ([mode isEqualToString:@"zero"]) v = 0.0f;
                else if ([mode isEqualToString:@"ramp"]) v = (float)((i % 64) - 32) * 0.03125f;
                else {
                    state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
                    uint32_t r = (uint32_t)((state * 0x2545F4914F6CDD1DULL) >> 32);
                    v = ((float)(r & 0xFFFF) / 32768.0f - 1.0f) * 0.5f;
                }
                p[i] = (__fp16)v;
            }
        } else if (dt == MLMultiArrayDataTypeFloat32) {
            float *p = (float *)mutableBytes;
            for (NSInteger i = 0; i < count; i++) {
                float v = 0.0f;
                if ([mode isEqualToString:@"ones"]) v = 1.0f;
                else if ([mode isEqualToString:@"zero"]) v = 0.0f;
                else if ([mode isEqualToString:@"ramp"]) v = (float)((i % 64) - 32) * 0.03125f;
                else {
                    state ^= state >> 12; state ^= state << 25; state ^= state >> 27;
                    uint32_t r = (uint32_t)((state * 0x2545F4914F6CDD1DULL) >> 32);
                    v = ((float)(r & 0xFFFF) / 32768.0f - 1.0f) * 0.5f;
                }
                p[i] = v;
            }
        } else if (dt == MLMultiArrayDataTypeInt32) {
            int32_t *p = (int32_t *)mutableBytes;
            for (NSInteger i = 0; i < count; i++) {
                p[i] = (int32_t)(i % 16);
            }
        }
    }];
}

static MLMultiArray *make_iosurface_multiarray(NSArray<NSNumber *> *shape, MLMultiArrayDataType dt, CVPixelBufferRef *outPB) {
    // CoreML supports IOSurface-backed MLMultiArray via CVPixelBuffer with kCVPixelFormatType_OneComponent16Half
    if (dt != MLMultiArrayDataTypeFloat16 || shape.count < 2) return nil;
    NSInteger lastDim = shape.lastObject.integerValue;
    NSInteger rows = 1;
    for (NSUInteger i = 0; i < shape.count - 1; i++) rows *= shape[i].integerValue;

    NSDictionary *attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
        (id)kCVPixelBufferBytesPerRowAlignmentKey: @64
    };
    CVPixelBufferRef pb = NULL;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, (size_t)lastDim, (size_t)rows,
                                      kCVPixelFormatType_OneComponent16Half,
                                      (__bridge CFDictionaryRef)attrs, &pb);
    if (cr != kCVReturnSuccess || !pb) return nil;
    MLMultiArray *arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
    if (!arr) {
        CVPixelBufferRelease(pb);
        return nil;
    }
    if (outPB) *outPB = pb;
    else CVPixelBufferRelease(pb);
    return arr;
}

// ============================================================================
// Statistics helper
// ============================================================================
static NSDictionary *latency_stats(std::vector<double> v) {
    if (v.empty()) return @{};
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    size_t n = v.size();
    auto pct = [&](double p) -> double {
        double idx = p * (double)(n - 1);
        size_t lo = (size_t)floor(idx);
        size_t hi = (size_t)ceil(idx);
        double f = idx - lo;
        return v[lo] * (1.0 - f) + v[hi] * f;
    };
    return @{
        @"n": @(n),
        @"min_us": @(v.front()),
        @"p10_us": @(pct(0.10)),
        @"p50_us": @(pct(0.50)),
        @"mean_us": @(sum / (double)n),
        @"p90_us": @(pct(0.90)),
        @"p99_us": @(pct(0.99)),
        @"max_us": @(v.back())
    };
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        init_timebase();

        NSString *modelPath = nil;
        NSString *unitsStr = @"cpuAndNE";
        NSString *inputMode = @"rand";
        NSString *dumpOutputPath = nil;
        NSString *dumpLatPath = nil;
        NSString *compileOutPath = nil;
        NSMutableDictionary<NSString *, NSString *> *inputBins = [NSMutableDictionary dictionary];
        bool doPlan = false;
        bool doTelemetry = false;
        bool fullSMC = false;
        bool stateful = false;
        bool useIOSurface = false;
        bool reuseOutput = false;
        bool benchHandoffGPU = false;
        bool compileOnly = false;
        bool fastSpec = false;
        int warmup = 5;
        int iters = 50;
        int minDurationMs = 0;
        int coldSleepMs = 0;
        int concurrent = 1; // >1 tests multi-request pipelined ANE dispatch!

        for (int i = 1; i < argc; i++) {
            NSString *a = [NSString stringWithUTF8String:argv[i]];
            if ([a isEqualToString:@"--model"] && i + 1 < argc) modelPath = [NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--units"] && i + 1 < argc) unitsStr = [NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--warmup"] && i + 1 < argc) warmup = atoi(argv[++i]);
            else if ([a isEqualToString:@"--iters"] && i + 1 < argc) iters = atoi(argv[++i]);
            else if ([a isEqualToString:@"--min-duration-ms"] && i + 1 < argc) minDurationMs = atoi(argv[++i]);
            else if ([a isEqualToString:@"--cold-sleep-ms"] && i + 1 < argc) coldSleepMs = atoi(argv[++i]);
            else if ([a isEqualToString:@"--concurrent"] && i + 1 < argc) concurrent = atoi(argv[++i]);
            else if ([a isEqualToString:@"--input-mode"] && i + 1 < argc) inputMode = [NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--input-bin"] && i + 1 < argc) {
                NSString *spec = [NSString stringWithUTF8String:argv[++i]];
                NSRange eq = [spec rangeOfString:@"="];
                if (eq.location != NSNotFound) {
                    inputBins[[spec substringToIndex:eq.location]] = [spec substringFromIndex:eq.location + 1];
                }
            }
            else if ([a isEqualToString:@"--dump-output"] && i + 1 < argc) dumpOutputPath = [NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--dump-latencies"] && i + 1 < argc) dumpLatPath = [NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--compile-out"] && i + 1 < argc) compileOutPath = [NSString stringWithUTF8String:argv[++i]];
            else if ([a isEqualToString:@"--plan"]) doPlan = true;
            else if ([a isEqualToString:@"--telemetry"]) doTelemetry = true;
            else if ([a isEqualToString:@"--full-smc"]) fullSMC = true;
            else if ([a isEqualToString:@"--stateful"]) stateful = true;
            else if ([a isEqualToString:@"--iosurface"]) useIOSurface = true;
            else if ([a isEqualToString:@"--reuse-output"]) reuseOutput = true;
            else if ([a isEqualToString:@"--gpu-handoff"]) benchHandoffGPU = true;
            else if ([a isEqualToString:@"--compile-only"]) compileOnly = true;
            else if ([a isEqualToString:@"--fast-spec"]) fastSpec = true;
        }

        if (!modelPath) {
            fprintf(stderr, "Usage: ane_runner --model <path> [--units all|cpuAndNE|cpuAndGPU|cpuOnly] [--plan] [--telemetry] [--full-smc] [--stateful] [--iosurface] [--reuse-output] [--gpu-handoff] [--warmup N] [--iters N] [--min-duration-ms M] [--cold-sleep-ms M] [--concurrent K] [--input-mode rand|ones|zero|ramp] [--input-bin name=path] [--dump-output path] [--dump-latencies path]\n");
            return 2;
        }

        NSMutableDictionary *result = [NSMutableDictionary dictionary];
        result[@"model"] = modelPath;
        result[@"units"] = unitsStr;

        NSURL *modelURL = [NSURL fileURLWithPath:modelPath];
        NSURL *compiledURL = modelURL;
        NSError *err = nil;
        bool tempCompiled = false;

        uint64_t t_compile0 = now_ticks();
        if (![modelPath hasSuffix:@".mlmodelc"]) {
            compiledURL = [MLModel compileModelAtURL:modelURL error:&err];
            if (!compiledURL) {
                fprintf(stderr, "Compile failed: %s\n", [[err description] UTF8String]);
                return 1;
            }
            if (compileOutPath) {
                NSFileManager *fm = [NSFileManager defaultManager];
                [fm removeItemAtPath:compileOutPath error:nil];
                [fm moveItemAtURL:compiledURL toURL:[NSURL fileURLWithPath:compileOutPath] error:&err];
                compiledURL = [NSURL fileURLWithPath:compileOutPath];
            } else {
                tempCompiled = true;
            }
        }
        double compile_ms = (double)(now_ticks() - t_compile0) * g_ticks_to_us / 1000.0;
        result[@"compile_ms"] = @(compile_ms);

        if (compileOnly) {
            NSData *j = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:nil];
            fwrite(j.bytes, 1, j.length, stdout);
            printf("\n");
            return 0;
        }

        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        if ([unitsStr isEqualToString:@"all"]) cfg.computeUnits = MLComputeUnitsAll;
        else if ([unitsStr isEqualToString:@"cpuAndNE"]) cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        else if ([unitsStr isEqualToString:@"cpuAndGPU"]) cfg.computeUnits = MLComputeUnitsCPUAndGPU;
        else if ([unitsStr isEqualToString:@"cpuOnly"]) cfg.computeUnits = MLComputeUnitsCPUOnly;
        else {
            fprintf(stderr, "Unknown --units: %s\n", [unitsStr UTF8String]);
            return 2;
        }
        if (fastSpec) {
            cfg.optimizationHints.specializationStrategy = MLSpecializationStrategyFastPrediction;
        }

        if (doPlan) {
            result[@"compute_plan"] = inspect_compute_plan(compiledURL, cfg);
        }

        uint64_t t_load0 = now_ticks();
        MLModel *model = [MLModel modelWithContentsOfURL:compiledURL configuration:cfg error:&err];
        double load_ms = (double)(now_ticks() - t_load0) * g_ticks_to_us / 1000.0;
        result[@"load_ms"] = @(load_ms);
        if (!model) {
            fprintf(stderr, "Load failed: %s\n", [[err description] UTF8String]);
            if (tempCompiled) [[NSFileManager defaultManager] removeItemAtURL:compiledURL error:nil];
            return 1;
        }

        // Build inputs
        NSMutableDictionary<NSString *, id> *inputDict = [NSMutableDictionary dictionary];
        std::vector<CVPixelBufferRef> heldPBs;
        NSDictionary<NSString *, MLFeatureDescription *> *inDescs = model.modelDescription.inputDescriptionsByName;
        for (NSString *name in inDescs) {
            MLFeatureDescription *fd = inDescs[name];
            if (fd.type == MLFeatureTypeMultiArray) {
                MLMultiArrayConstraint *c = fd.multiArrayConstraint;
                MLMultiArray *arr = nil;
                if (useIOSurface && c.dataType == MLMultiArrayDataTypeFloat16) {
                    CVPixelBufferRef pb = NULL;
                    arr = make_iosurface_multiarray(c.shape, c.dataType, &pb);
                    if (pb) heldPBs.push_back(pb);
                }
                if (!arr) {
                    arr = [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&err];
                }
                if (!arr) {
                    fprintf(stderr, "Failed to allocate input %s: %s\n", [name UTF8String], [[err description] UTF8String]);
                    return 1;
                }
                fill_multiarray(arr, inputMode, inputBins[name]);
                inputDict[name] = [MLFeatureValue featureValueWithMultiArray:arr];
            }
        }
        MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputDict error:&err];
        if (!provider) {
            fprintf(stderr, "Provider failed: %s\n", [[err description] UTF8String]);
            return 1;
        }

        // Optional output backings (IOSurface-backed MLMultiArray for zero-copy GPU handoff!)
        MLPredictionOptions *predOpts = [[MLPredictionOptions alloc] init];
        NSMutableDictionary<NSString *, id> *outBackings = [NSMutableDictionary dictionary];
        CVPixelBufferRef gpuHandoffPB = NULL;
        MLMultiArray *gpuHandoffArr = nil;
        if (reuseOutput || benchHandoffGPU) {
            NSDictionary<NSString *, MLFeatureDescription *> *outDescs = model.modelDescription.outputDescriptionsByName;
            for (NSString *name in outDescs) {
                MLFeatureDescription *fd = outDescs[name];
                if (fd.type == MLFeatureTypeMultiArray) {
                    MLMultiArrayConstraint *c = fd.multiArrayConstraint;
                    MLMultiArray *arr = nil;
                    if ((useIOSurface || benchHandoffGPU) && c.dataType == MLMultiArrayDataTypeFloat16) {
                        CVPixelBufferRef pb = NULL;
                        arr = make_iosurface_multiarray(c.shape, c.dataType, &pb);
                        if (pb) {
                            heldPBs.push_back(pb);
                            if (!gpuHandoffPB) { gpuHandoffPB = pb; gpuHandoffArr = arr; }
                        }
                    }
                    if (!arr) {
                        arr = [[MLMultiArray alloc] initWithShape:c.shape dataType:c.dataType error:&err];
                    }
                    if (arr) outBackings[name] = arr;
                }
            }
            if (outBackings.count > 0) predOpts.outputBackings = outBackings;
        }

        MLState *state = nil;
        if (stateful || model.modelDescription.stateDescriptionsByName.count > 0) {
            state = [model newState];
            result[@"stateful"] = @YES;
            result[@"state_names"] = [model.modelDescription.stateDescriptionsByName allKeys];
        } else {
            result[@"stateful"] = @NO;
        }

        // Optional Metal setup for ANE->GPU zero-copy handoff test
        id<MTLDevice> mtlDev = nil;
        id<MTLCommandQueue> mtlQ = nil;
        id<MTLComputePipelineState> mtlSumPSO = nil;
        id<MTLBuffer> mtlOutBuf = nil;
        if (benchHandoffGPU) {
            mtlDev = MTLCreateSystemDefaultDevice();
            mtlQ = [mtlDev newCommandQueue];
            NSString *msl = @"#include <metal_stdlib>\nusing namespace metal;\n"
                            @"kernel void touch_tex(texture2d<half, access::read> tex [[texture(0)]], device float *out [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {\n"
                            @"  if (gid.x == 0 && gid.y == 0) { out[0] = float(tex.read(uint2(0,0)).x) + float(tex.read(uint2(tex.get_width()-1, tex.get_height()-1)).x); }\n"
                            @"}\n";
            id<MTLLibrary> lib = [mtlDev newLibraryWithSource:msl options:nil error:&err];
            id<MTLFunction> fn = [lib newFunctionWithName:@"touch_tex"];
            mtlSumPSO = [mtlDev newComputePipelineStateWithFunction:fn error:&err];
            mtlOutBuf = [mtlDev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        }

        // Telemetry setup
        IOReportClient ior;
        SMCClient smc;
        NSDictionary *smcBefore = nil;
        NSMutableDictionary *smcPeak = [NSMutableDictionary dictionary];
        NSMutableDictionary *smcSum = [NSMutableDictionary dictionary];
        int smcSamples = 0;

        if (doTelemetry) {
            ior.init();
            smc.open();
            smcBefore = sample_smc_keys(smc, fullSMC);
        }

        // Helper to run 1 prediction
        auto run_one = [&](id<MLFeatureProvider> *outFeat) -> bool {
            NSError *e = nil;
            id<MLFeatureProvider> o = nil;
            if (state) {
                o = [model predictionFromFeatures:provider usingState:state options:predOpts error:&e];
            } else {
                o = [model predictionFromFeatures:provider options:predOpts error:&e];
            }
            if (!o) {
                fprintf(stderr, "Prediction failed: %s\n", [[e description] UTF8String]);
                return false;
            }
            if (outFeat) *outFeat = o;
            return true;
        };

        // First-call (cold) latency before warmup
        uint64_t t_first0 = now_ticks();
        id<MLFeatureProvider> lastOut = nil;
        if (iters > 0 || warmup > 0 || dumpOutputPath) {
            if (!run_one(&lastOut)) return 1;
        }
        double first_us = (double)(now_ticks() - t_first0) * g_ticks_to_us;
        result[@"first_call_us"] = @(first_us);

        for (int w = 1; w < warmup; w++) {
            if (!run_one(&lastOut)) return 1;
        }

        // Background SMC sampler thread during timed burst (50ms period)
        std::atomic<bool> stop_smc(false);
        std::thread smc_thr;
        if (doTelemetry && smc.open_ok) {
            smc_thr = std::thread([&]() {
                @autoreleasepool {
                    while (!stop_smc.load(std::memory_order_relaxed)) {
                        NSDictionary *snap = sample_smc_keys(smc, fullSMC);
                        for (NSString *k in snap) {
                            double v = [snap[k] doubleValue];
                            NSNumber *prevMax = smcPeak[k];
                            if (!prevMax || v > [prevMax doubleValue]) smcPeak[k] = @(v);
                            smcSum[k] = @([smcSum[k] doubleValue] + v);
                        }
                        smcSamples++;
                        usleep(50000);
                    }
                }
            });
        }

        // Timed burst
        CFDictionaryRef iorS1 = doTelemetry ? ior.sample() : NULL;
        uint64_t t_burst0 = now_ticks();
        std::vector<double> lats;
        std::vector<double> gpuHandoffLats;
        lats.reserve(std::max(iters, 64));
        int completed = 0;

        if (concurrent <= 1) {
            while (true) {
                if (coldSleepMs > 0) {
                    usleep((useconds_t)coldSleepMs * 1000);
                }
                uint64_t t0 = now_ticks();
                if (!run_one(&lastOut)) { stop_smc = true; if (smc_thr.joinable()) smc_thr.join(); return 1; }
                uint64_t t1 = now_ticks();
                lats.push_back((double)(t1 - t0) * g_ticks_to_us);

                if (benchHandoffGPU && gpuHandoffPB && mtlDev) {
                    uint64_t tg0 = now_ticks();
                    IOSurfaceRef surf = CVPixelBufferGetIOSurface(gpuHandoffPB);
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                                  width:IOSurfaceGetWidth(surf)
                                                                                                 height:IOSurfaceGetHeight(surf)
                                                                                              mipmapped:NO];
                    td.usage = MTLTextureUsageShaderRead;
                    id<MTLTexture> tex = [mtlDev newTextureWithDescriptor:td iosurface:surf plane:0];
                    id<MTLCommandBuffer> cb = [mtlQ commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:mtlSumPSO];
                    [enc setTexture:tex atIndex:0];
                    [enc setBuffer:mtlOutBuf offset:0 atIndex:0];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    uint64_t tg1 = now_ticks();
                    gpuHandoffLats.push_back((double)(tg1 - tg0) * g_ticks_to_us);
                }

                completed++;
                double elapsed_ms = (double)(now_ticks() - t_burst0) * g_ticks_to_us / 1000.0;
                if (completed >= iters && elapsed_ms >= (double)minDurationMs) break;
                if (elapsed_ms > 12000.0) break; // safety cap <= 12s!
            }
        } else {
            // Concurrent pipelined dispatch via dispatch_group across K threads
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_group_t grp = dispatch_group_create();
            std::atomic<int> totalDone(0);
            std::atomic<bool> failed(false);
            std::atomic<int> *pDone = &totalDone;
            std::atomic<bool> *pFailed = &failed;
            for (int k = 0; k < concurrent; k++) {
                dispatch_group_async(grp, q, ^{
                    @autoreleasepool {
                        int per = (iters + concurrent - 1) / concurrent;
                        for (int j = 0; j < per; j++) {
                            NSError *e = nil;
                            id<MLFeatureProvider> o = [model predictionFromFeatures:provider options:predOpts error:&e];
                            if (!o) { pFailed->store(true, std::memory_order_relaxed); break; }
                            pDone->fetch_add(1, std::memory_order_relaxed);
                            double el_ms = (double)(now_ticks() - t_burst0) * g_ticks_to_us / 1000.0;
                            if (el_ms > 12000.0) break;
                        }
                    }
                });
            }
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            completed = totalDone.load();
            if (failed.load()) fprintf(stderr, "Concurrent prediction failed!\n");
        }

        uint64_t t_burst1 = now_ticks();
        CFDictionaryRef iorS2 = doTelemetry ? ior.sample() : NULL;
        double burst_ms = (double)(t_burst1 - t_burst0) * g_ticks_to_us / 1000.0;

        if (doTelemetry && smc.open_ok) {
            stop_smc.store(true);
            if (smc_thr.joinable()) smc_thr.join();
        }
        NSDictionary *smcAfter = (doTelemetry && smc.open_ok) ? sample_smc_keys(smc, fullSMC) : nil;

        result[@"completed_iters"] = @(completed);
        result[@"concurrent"] = @(concurrent);
        result[@"burst_ms"] = @(burst_ms);
        result[@"throughput_ips"] = @(completed / (burst_ms / 1000.0));
        if (!lats.empty()) result[@"latency"] = latency_stats(lats);
        if (!gpuHandoffLats.empty()) result[@"gpu_handoff_latency"] = latency_stats(gpuHandoffLats);

        if (dumpLatPath && !lats.empty()) {
            FILE *fp = fopen([dumpLatPath UTF8String], "w");
            if (fp) {
                fprintf(fp, "iter,us\n");
                for (size_t i = 0; i < lats.size(); i++) fprintf(fp, "%zu,%.3f\n", i, lats[i]);
                fclose(fp);
            }
        }

        if (dumpOutputPath && lastOut) {
            // Dump first multiarray output raw bytes + print sample values
            for (NSString *fn in lastOut.featureNames) {
                MLFeatureValue *fv = [lastOut featureValueForName:fn];
                if (fv.type == MLFeatureTypeMultiArray && fv.multiArrayValue) {
                    MLMultiArray *ma = fv.multiArrayValue;
                    size_t elemSz = (ma.dataType == MLMultiArrayDataTypeFloat16) ? 2 : 4;
                    size_t nbytes = (size_t)ma.count * elemSz;
                    [ma getBytesWithHandler:^(const void *bytes, NSInteger size) {
                        NSData *d = [NSData dataWithBytes:bytes length:MIN((size_t)size, nbytes)];
                        [d writeToFile:dumpOutputPath atomically:YES];
                    }];
                    result[@"dumped_output_name"] = fn;
                    result[@"dumped_output_shape"] = ma.shape;
                    result[@"dumped_output_dtype"] = @(ma.dataType);
                    result[@"dumped_output_count"] = @(ma.count);
                    break;
                }
            }
        }

        if (doTelemetry) {
            if (iorS1 && iorS2) {
                result[@"ioreport"] = ior.summarize_delta(iorS1, iorS2);
            }
            if (iorS1) CFRelease(iorS1);
            if (iorS2) CFRelease(iorS2);
            ior.close();

            NSMutableDictionary *smcMean = [NSMutableDictionary dictionary];
            if (smcSamples > 0) {
                for (NSString *k in smcSum) {
                    smcMean[k] = @([smcSum[k] doubleValue] / (double)smcSamples);
                }
            }
            NSMutableDictionary *smcDelta = [NSMutableDictionary dictionary];
            for (NSString *k in smcAfter) {
                if (smcBefore[k]) {
                    smcDelta[k] = @([smcAfter[k] doubleValue] - [smcBefore[k] doubleValue]);
                }
            }
            result[@"smc"] = @{
                @"samples_during": @(smcSamples),
                @"before": smcBefore ?: @{},
                @"mean_during": smcMean,
                @"peak_during": smcPeak,
                @"after": smcAfter ?: @{},
                @"delta_after_minus_before": smcDelta
            };
            smc.close();
        }

        for (CVPixelBufferRef pb : heldPBs) CVPixelBufferRelease(pb);
        if (tempCompiled) [[NSFileManager defaultManager] removeItemAtURL:compiledURL error:nil];

        NSData *json = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&err];
        if (json) {
            fwrite(json.bytes, 1, json.length, stdout);
            printf("\n");
        } else {
            fprintf(stderr, "JSON serialization failed: %s\n", [[err description] UTF8String]);
            return 1;
        }
    }
    return 0;
}
