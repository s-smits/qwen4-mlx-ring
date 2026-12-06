/* Native Apple Neural Engine (ANE) offload bridge for Apple Silicon (M1+).
 *
 * Uses AppleNeuralEngine.framework (_ANEInMemoryModel + IOSurface) directly via ObjC runtime
 * with ARM64 NEON 8x8 tiled BF16 <-> FP16 IOSurface transposition and a USER_INTERACTIVE GCD
 * execution queue so ANE linear projections overlap concurrently with MLX Metal GPU work.
 *
 * Build:
 *   clang -O3 -mcpu=apple-m1 -fobjc-arc -shared -fPIC -framework Foundation -framework IOSurface -ldl \
 *         -o libane_bridge.dylib ane_bridge.m && codesign -s - --force libane_bridge.dylib
 */

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <arm_neon.h>
#import <dispatch/dispatch.h>
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *mdl;
    void *req;
    IOSurfaceRef ioIn;
    IOSurfaceRef ioOut;
    char tmpDir[256];
    int cin;
    int cout;
    int seq;
    dispatch_semaphore_t done_sem;
    int async_rc;
    uint16_t *pending_out_bf16;
    int pending_T;
} AneHandle;

static dispatch_queue_t g_ane_q = NULL;
static Class g_clsDesc = Nil;
static Class g_clsModel = Nil;
static Class g_clsReq = Nil;
static Class g_clsIO = Nil;

int ane_init(void) {
    static int inited = 0;
    if (inited) return 1;
    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    if (!h) return 0;
    g_clsDesc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_clsModel = NSClassFromString(@"_ANEInMemoryModel");
    g_clsReq = NSClassFromString(@"_ANERequest");
    g_clsIO = NSClassFromString(@"_ANEIOSurfaceObject");
    if (!g_clsDesc || !g_clsModel || !g_clsReq || !g_clsIO) return 0;
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, -1);
    g_ane_q = dispatch_queue_create("qwen4.ane.exec", attr);
    inited = 1;
    return 1;
}

static IOSurfaceRef make_surface(size_t bytes) {
    NSDictionary *props = @{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
        (id)kIOSurfacePixelFormat: @0,
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static NSData *make_fp16_blob(const uint16_t *w_f16, size_t nbytes) {
    size_t total = 128 + nbytes;
    uint8_t *buf = (uint8_t *)calloc(1, total);
    if (!buf) return nil;
    buf[0] = 1;
    buf[4] = 2;
    uint32_t magic = 0xDEADBEEF;
    uint32_t dt = 2;
    uint64_t sz = (uint64_t)nbytes;
    uint64_t doff = 128;
    memcpy(buf + 64, &magic, 4);
    memcpy(buf + 68, &dt, 4);
    memcpy(buf + 72, &sz, 8);
    memcpy(buf + 80, &doff, 8);
    memcpy(buf + 128, w_f16, nbytes);
    return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

void *ane_build_linear(int Cin, int Cout, int S, const uint16_t *w_f16) {
    if (!ane_init() || !w_f16 || Cin <= 0 || Cout <= 0 || S < 32 || (S & 31) != 0) return NULL;
    @autoreleasepool {
        size_t nbytes = (size_t)Cout * (size_t)Cin * 2;
        NSData *wblob = make_fp16_blob(w_f16, nbytes);
        if (!wblob) return NULL;

        NSString *mil = [NSString stringWithFormat:
            @"program(1.3)\n"
            @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
            @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
            @"{\"coremltools-version\", \"9.0\"}})]\n"
            @"{\n"
            @"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
            @"        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
            @"        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
            @"        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
            @"        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
            @"        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
            @"        tensor<fp16, [%d, %d, 1, 1]> W = const()[name=string(\"W\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string(\"c\")];\n"
            @"    } -> (y);\n"
            @"}\n",
            Cin, S, Cout, Cin, Cout, Cin, Cout, S];

        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *wdict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wblob}};
        id desc = ((id (*)(id, SEL, id, id, id))objc_msgSend)(
            (id)g_clsDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, wdict, nil);
        if (!desc) return NULL;
        id mdl = ((id (*)(id, SEL, id))objc_msgSend)((id)g_clsModel, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!mdl) return NULL;

        NSString *hexId = ((id (*)(id, SEL))objc_msgSend)(mdl, sel_registerName("hexStringIdentifier"));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wblob writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        NSError *err = nil;
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, sel_registerName("compileWithQoS:options:error:"), 21, @{}, &err);
        if (!ok) {
            [fm removeItemAtPath:tmpDir error:nil];
            return NULL;
        }
        ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
        if (!ok) {
            [fm removeItemAtPath:tmpDir error:nil];
            return NULL;
        }
        // Compiled weights are now loaded in ANE; remove staging temp files immediately.
        [fm removeItemAtPath:tmpDir error:nil];

        AneHandle *h = (AneHandle *)calloc(1, sizeof(AneHandle));
        if (!h) return NULL;
        h->ioIn = make_surface((size_t)Cin * (size_t)S * 2);
        h->ioOut = make_surface((size_t)Cout * (size_t)S * 2);
        IOSurfaceLock(h->ioIn, 0, NULL);
        memset(IOSurfaceGetBaseAddress(h->ioIn), 0, (size_t)Cin * (size_t)S * 2);
        IOSurfaceUnlock(h->ioIn, 0, NULL);

        id wIn = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)((id)g_clsIO, sel_registerName("objectWithIOSurface:"), h->ioIn);
        id wOut = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)((id)g_clsIO, sel_registerName("objectWithIOSurface:"), h->ioOut);
        id req = ((id (*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            (id)g_clsReq,
            sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);

        h->mdl = (void *)CFBridgingRetain(mdl);
        h->req = (void *)CFBridgingRetain(req);
        h->cin = Cin;
        h->cout = Cout;
        h->seq = S;
        h->done_sem = dispatch_semaphore_create(0);
        snprintf(h->tmpDir, sizeof(h->tmpDir), "%s", tmpDir.UTF8String);
        return (void *)h;
    }
}

void *ane_build_shared_expert(
    int Cin, int Ch, int S,
    const uint16_t *wg_f16, const uint16_t *wu_f16,
    const uint16_t *wd_f16, const uint16_t *ws_f16
) {
    if (!ane_init() || !wg_f16 || !wu_f16 || !wd_f16 || !ws_f16 || Cin <= 0 || Ch <= 0 || S < 32 || (S & 31) != 0) {
        return NULL;
    }
    @autoreleasepool {
        size_t sz[4] = {
            (size_t)Ch * (size_t)Cin * 2,
            (size_t)Ch * (size_t)Cin * 2,
            (size_t)Cin * (size_t)Ch * 2,
            (size_t)1 * (size_t)Cin * 2,
        };
        const uint16_t *ptrs[4] = { wg_f16, wu_f16, wd_f16, ws_f16 };
        uint64_t off[4];
        size_t pos = 64;
        for (int i = 0; i < 4; i++) {
            off[i] = pos;
            pos = ((pos + 64 + sz[i]) + 63) & ~(size_t)63;
        }
        uint8_t *buf = (uint8_t *)calloc(1, pos);
        if (!buf) return NULL;
        buf[0] = 1;
        buf[4] = 2;
        uint32_t magic = 0xDEADBEEF;
        uint32_t dt = 2;
        for (int i = 0; i < 4; i++) {
            uint64_t n = sz[i], d = off[i] + 64;
            memcpy(buf + off[i], &magic, 4);
            memcpy(buf + off[i] + 4, &dt, 4);
            memcpy(buf + off[i] + 8, &n, 8);
            memcpy(buf + off[i] + 16, &d, 8);
            memcpy(buf + d, ptrs[i], n);
        }
        NSData *wblob = [NSData dataWithBytesNoCopy:buf length:pos freeWhenDone:YES];

        NSString *mil = [NSString stringWithFormat:
            @"program(1.3)\n"
            @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
            @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
            @"{\"coremltools-version\", \"9.0\"}})]\n"
            @"{\n"
            @"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
            @"        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
            @"        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
            @"        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
            @"        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
            @"        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
            @"        tensor<fp16, [%d, %d, 1, 1]> Wg = const()[name=string(\"Wg\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            @"        tensor<fp16, [%d, %d, 1, 1]> Wu = const()[name=string(\"Wu\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            @"        tensor<fp16, [%d, %d, 1, 1]> Wd = const()[name=string(\"Wd\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            @"        tensor<fp16, [1, %d, 1, 1]> Ws = const()[name=string(\"Ws\"), val=tensor<fp16, [1, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> g0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wg, x=x)[name=string(\"g0\")];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> u0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wu, x=x)[name=string(\"u0\")];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> sg = silu(x=g0)[name=string(\"sg\")];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> mid = mul(x=sg, y=u0)[name=string(\"mid\")];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> d0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wd, x=mid)[name=string(\"d0\")];\n"
            @"        tensor<fp16, [1, 1, 1, %d]> sc0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Ws, x=x)[name=string(\"sc0\")];\n"
            @"        tensor<fp16, [1, 1, 1, %d]> sc1 = sigmoid(x=sc0)[name=string(\"sc1\")];\n"
            @"        tensor<fp16, [1, %d, 1, %d]> y = mul(x=d0, y=sc1)[name=string(\"y\")];\n"
            @"    } -> (y);\n"
            @"}\n",
            Cin, S,
            Ch, Cin, Ch, Cin, (unsigned long long)off[0],
            Ch, Cin, Ch, Cin, (unsigned long long)off[1],
            Cin, Ch, Cin, Ch, (unsigned long long)off[2],
            Cin, Cin, (unsigned long long)off[3],
            Ch, S, Ch, S, Ch, S, Ch, S, Cin, S, S, S, Cin, S];

        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *wdict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wblob}};
        id desc = ((id (*)(id, SEL, id, id, id))objc_msgSend)(
            (id)g_clsDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, wdict, nil);
        if (!desc) return NULL;
        id mdl = ((id (*)(id, SEL, id))objc_msgSend)((id)g_clsModel, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!mdl) return NULL;

        NSString *hexId = ((id (*)(id, SEL))objc_msgSend)(mdl, sel_registerName("hexStringIdentifier"));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wblob writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        NSError *err = nil;
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, sel_registerName("compileWithQoS:options:error:"), 21, @{}, &err);
        if (ok) {
            ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                mdl, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
        }
        [fm removeItemAtPath:tmpDir error:nil];
        if (!ok) return NULL;

        AneHandle *h = (AneHandle *)calloc(1, sizeof(AneHandle));
        if (!h) return NULL;
        h->ioIn = make_surface((size_t)Cin * (size_t)S * 2);
        h->ioOut = make_surface((size_t)Cin * (size_t)S * 2);
        IOSurfaceLock(h->ioIn, 0, NULL);
        memset(IOSurfaceGetBaseAddress(h->ioIn), 0, (size_t)Cin * (size_t)S * 2);
        IOSurfaceUnlock(h->ioIn, 0, NULL);

        id wIn = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)((id)g_clsIO, sel_registerName("objectWithIOSurface:"), h->ioIn);
        id wOut = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)((id)g_clsIO, sel_registerName("objectWithIOSurface:"), h->ioOut);
        id req = ((id (*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            (id)g_clsReq,
            sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);
        h->mdl = (void *)CFBridgingRetain(mdl);
        h->req = (void *)CFBridgingRetain(req);
        h->cin = Cin;
        h->cout = Cin;
        h->seq = S;
        h->done_sem = dispatch_semaphore_create(0);
        snprintf(h->tmpDir, sizeof(h->tmpDir), "%s", tmpDir.UTF8String);
        return (void *)h;
    }
}

static inline float16x8_t bf16x8_to_f16x8(uint16x8_t b) {
    uint32x4_t lo = vshll_n_u16(vget_low_u16(b), 16);
    uint32x4_t hi = vshll_n_u16(vget_high_u16(b), 16);
    return vcombine_f16(vcvt_f16_f32(vreinterpretq_f32_u32(lo)), vcvt_f16_f32(vreinterpretq_f32_u32(hi)));
}

static inline uint16x8_t f16x8_to_bf16x8(float16x8_t f) {
    uint32x4_t ulo = vreinterpretq_u32_f32(vcvt_f32_f16(vget_low_f16(f)));
    uint32x4_t uhi = vreinterpretq_u32_f32(vcvt_f32_f16(vget_high_f16(f)));
    uint32x4_t rlo = vaddq_u32(vaddq_u32(ulo, vdupq_n_u32(0x7FFFu)), vandq_u32(vshrq_n_u32(ulo, 16), vdupq_n_u32(1u)));
    uint32x4_t rhi = vaddq_u32(vaddq_u32(uhi, vdupq_n_u32(0x7FFFu)), vandq_u32(vshrq_n_u32(uhi, 16), vdupq_n_u32(1u)));
    return vcombine_u16(vshrn_n_u32(rlo, 16), vshrn_n_u32(rhi, 16));
}

static inline void transpose_8x8_u16(
    uint16x8_t *r0, uint16x8_t *r1, uint16x8_t *r2, uint16x8_t *r3,
    uint16x8_t *r4, uint16x8_t *r5, uint16x8_t *r6, uint16x8_t *r7
) {
    uint16x8_t t0 = vtrn1q_u16(*r0, *r1), t1 = vtrn2q_u16(*r0, *r1);
    uint16x8_t t2 = vtrn1q_u16(*r2, *r3), t3 = vtrn2q_u16(*r2, *r3);
    uint16x8_t t4 = vtrn1q_u16(*r4, *r5), t5 = vtrn2q_u16(*r4, *r5);
    uint16x8_t t6 = vtrn1q_u16(*r6, *r7), t7 = vtrn2q_u16(*r6, *r7);

    uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
    uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
    uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
    uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
    uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

    *r0 = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
    *r4 = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
    *r1 = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
    *r5 = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
    *r2 = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
    *r6 = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
    *r3 = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
    *r7 = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
}

static void write_bf16_to_iosurface(IOSurfaceRef surf, const uint16_t *in_bf16, int T, int C, int S) {
    IOSurfaceLock(surf, 0, NULL);
    uint16_t *dst = (uint16_t *)IOSurfaceGetBaseAddress(surf);
    if (T >= 8 && (C & 7) == 0 && (T & 7) == 0) {
        int nblocks = C / 8;
        void (^work)(size_t) = ^(size_t bi) {
            int c0 = (int)(bi * 8);
            for (int t0 = 0; t0 < T; t0 += 8) {
                uint16x8_t r0 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 0) * C + c0)));
                uint16x8_t r1 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 1) * C + c0)));
                uint16x8_t r2 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 2) * C + c0)));
                uint16x8_t r3 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 3) * C + c0)));
                uint16x8_t r4 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 4) * C + c0)));
                uint16x8_t r5 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 5) * C + c0)));
                uint16x8_t r6 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 6) * C + c0)));
                uint16x8_t r7 = vreinterpretq_u16_f16(bf16x8_to_f16x8(vld1q_u16(in_bf16 + (size_t)(t0 + 7) * C + c0)));
                transpose_8x8_u16(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                vst1q_u16(dst + (size_t)(c0 + 0) * S + t0, r0);
                vst1q_u16(dst + (size_t)(c0 + 1) * S + t0, r1);
                vst1q_u16(dst + (size_t)(c0 + 2) * S + t0, r2);
                vst1q_u16(dst + (size_t)(c0 + 3) * S + t0, r3);
                vst1q_u16(dst + (size_t)(c0 + 4) * S + t0, r4);
                vst1q_u16(dst + (size_t)(c0 + 5) * S + t0, r5);
                vst1q_u16(dst + (size_t)(c0 + 6) * S + t0, r6);
                vst1q_u16(dst + (size_t)(c0 + 7) * S + t0, r7);
            }
        };
        if ((size_t)T * (size_t)C >= 131072) {
            dispatch_apply((size_t)nblocks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
        } else {
            for (int bi = 0; bi < nblocks; bi++) work((size_t)bi);
        }
    } else {
        for (int t = 0; t < T; t++) {
            const uint16_t *row = in_bf16 + (size_t)t * C;
            for (int c = 0; c < C; c++) {
                uint32_t u = ((uint32_t)row[c]) << 16;
                float f; memcpy(&f, &u, 4);
                ((_Float16 *)dst)[(size_t)c * S + t] = (_Float16)f;
            }
        }
    }
    IOSurfaceUnlock(surf, 0, NULL);
}

static void read_iosurface_to_bf16(IOSurfaceRef surf, uint16_t *out_bf16, int T, int C, int S) {
    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, NULL);
    const uint16_t *src = (const uint16_t *)IOSurfaceGetBaseAddress(surf);
    if (T >= 8 && (C & 7) == 0 && (T & 7) == 0) {
        int nblocks = C / 8;
        void (^work)(size_t) = ^(size_t bi) {
            int c0 = (int)(bi * 8);
            for (int t0 = 0; t0 < T; t0 += 8) {
                uint16x8_t r0 = vld1q_u16(src + (size_t)(c0 + 0) * S + t0);
                uint16x8_t r1 = vld1q_u16(src + (size_t)(c0 + 1) * S + t0);
                uint16x8_t r2 = vld1q_u16(src + (size_t)(c0 + 2) * S + t0);
                uint16x8_t r3 = vld1q_u16(src + (size_t)(c0 + 3) * S + t0);
                uint16x8_t r4 = vld1q_u16(src + (size_t)(c0 + 4) * S + t0);
                uint16x8_t r5 = vld1q_u16(src + (size_t)(c0 + 5) * S + t0);
                uint16x8_t r6 = vld1q_u16(src + (size_t)(c0 + 6) * S + t0);
                uint16x8_t r7 = vld1q_u16(src + (size_t)(c0 + 7) * S + t0);
                transpose_8x8_u16(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                vst1q_u16(out_bf16 + (size_t)(t0 + 0) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r0)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 1) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r1)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 2) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r2)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 3) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r3)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 4) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r4)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 5) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r5)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 6) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r6)));
                vst1q_u16(out_bf16 + (size_t)(t0 + 7) * C + c0, f16x8_to_bf16x8(vreinterpretq_f16_u16(r7)));
            }
        };
        if ((size_t)T * (size_t)C >= 131072) {
            dispatch_apply((size_t)nblocks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
        } else {
            for (int bi = 0; bi < nblocks; bi++) work((size_t)bi);
        }
    } else {
        for (int t = 0; t < T; t++) {
            uint16_t *row = out_bf16 + (size_t)t * C;
            for (int c = 0; c < C; c++) {
                float f = (float)((const _Float16 *)src)[(size_t)c * S + t];
                uint32_t u; memcpy(&u, &f, 4);
                row[c] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
        }
    }
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, NULL);
}

int ane_eval_bf16_sync(void *vh, const uint16_t *in_bf16, uint16_t *out_bf16, int T) {
    AneHandle *h = (AneHandle *)vh;
    if (!h || T <= 0 || T > h->seq) return -1;
    write_bf16_to_iosurface(h->ioIn, in_bf16, T, h->cin, h->seq);
    NSError *err = nil;
    id mdl = (__bridge id)h->mdl;
    id req = (__bridge id)h->req;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        mdl, sel_registerName("evaluateWithQoS:options:request:error:"), 21, @{}, req, &err);
    if (!ok) return -2;
    read_iosurface_to_bf16(h->ioOut, out_bf16, T, h->cout, h->seq);
    return 0;
}

int ane_eval_bf16_async(void *vh, const uint16_t *in_bf16, uint16_t *out_bf16, int T) {
    AneHandle *h = (AneHandle *)vh;
    if (!h || T <= 0 || T > h->seq) return -1;
    write_bf16_to_iosurface(h->ioIn, in_bf16, T, h->cin, h->seq);
    h->pending_out_bf16 = out_bf16;
    h->pending_T = T;
    dispatch_async(g_ane_q, ^{
        NSError *err = nil;
        id mdl = (__bridge id)h->mdl;
        id req = (__bridge id)h->req;
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            mdl, sel_registerName("evaluateWithQoS:options:request:error:"), 21, @{}, req, &err);
        h->async_rc = ok ? 0 : -2;
        if (ok) {
            read_iosurface_to_bf16(h->ioOut, h->pending_out_bf16, h->pending_T, h->cout, h->seq);
        }
        dispatch_semaphore_signal(h->done_sem);
    });
    return 0;
}

int ane_wait(void *vh) {
    AneHandle *h = (AneHandle *)vh;
    if (!h) return -1;
    dispatch_semaphore_wait(h->done_sem, DISPATCH_TIME_FOREVER);
    return h->async_rc;
}

void ane_free(void *vh) {
    AneHandle *h = (AneHandle *)vh;
    if (!h) return;
    @autoreleasepool {
        NSError *err = nil;
        id mdl = (__bridge id)h->mdl;
        ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(mdl, sel_registerName("unloadWithQoS:error:"), 21, &err);
        CFRelease(h->mdl);
        CFRelease(h->req);
        CFRelease(h->ioIn);
        CFRelease(h->ioOut);
        if (h->tmpDir[0]) {
            [[NSFileManager defaultManager] removeItemAtPath:[NSString stringWithUTF8String:h->tmpDir] error:nil];
        }
        free(h);
    }
}

/* ---------------- Hardware-Native LUT4 + Per-Channel Scale Vocab Argmax Engine ---------------- */

static inline uint8_t quant_scalar_lut4(float v, const float mids[15]) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (v > mids[mid]) lo = mid + 1;
        else hi = mid;
    }
    return (uint8_t)lo;
}

void ane_quantize_lut4_f16(
    const uint16_t *w_f16, int rows, int cols, const float *lut16,
    uint8_t *out_idx, uint16_t *out_sc_f16
) {
    if (!w_f16 || !lut16 || !out_idx || !out_sc_f16 || rows <= 0 || cols <= 0 || (cols & 1) != 0) return;
    float mids[15];
    for (int i = 0; i < 15; i++) mids[i] = 0.5f * (lut16[i] + lut16[i + 1]);
    const float *mids_p = mids;
    int half_cols = cols >> 1;
    const _Float16 *wf = (const _Float16 *)w_f16;
    _Float16 *sf = (_Float16 *)out_sc_f16;

    dispatch_apply((size_t)rows, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t r) {
        const _Float16 *row = wf + r * (size_t)cols;
        double sum2 = 0.0;
        for (int c = 0; c < cols; c++) {
            float v = (float)row[c];
            sum2 += (double)v * (double)v;
        }
        float sc = (float)sqrt(sum2 / (double)cols) * 3.0f;
        if (sc < 1e-6f) sc = 1e-6f;
        _Float16 sc16 = (_Float16)sc;
        sf[r] = sc16;
        float inv_sc = 1.0f / (float)sc16;
        uint8_t *dst = out_idx + r * (size_t)half_cols;
        for (int k = 0; k < half_cols; k++) {
            uint8_t q0 = quant_scalar_lut4((float)row[2 * k] * inv_sc, mids_p);
            uint8_t q1 = quant_scalar_lut4((float)row[2 * k + 1] * inv_sc, mids_p);
            dst[k] = (uint8_t)(q0 | (uint8_t)(q1 << 4));
        }
    });
}

typedef struct {
    void *mdl;
    void *req;
    IOSurfaceRef ioIn;
    IOSurfaceRef ioOuts[16];
    int chunk_cout;
    int n_chunks;
    int row_offset;
} AneVocabPart;

typedef struct {
    AneVocabPart parts[4];
    int n_parts;
    int cin;
    int vocab_rows;
    int seq;
    int fast_path;
    dispatch_semaphore_t done_sem;
    atomic_int done_flag;
    int async_rc;
    int pending_B;
    int32_t out_ids_buf[32];
} AneVocabHandle;

static int compile_lut4_part(
    AneVocabPart *part, int cin, int chunk_cout, int n_chunks, int seq,
    int row_offset, int vocab_rows,
    const uint8_t *idx_all, const uint16_t *lut16_f16, const uint16_t *sc_all_f16
) {
    @autoreleasepool {
        if (n_chunks < 1 || n_chunks > 16) return 0;
        size_t row_idx_bytes = (size_t)cin / 2;
        size_t idx_bytes = (size_t)chunk_cout * row_idx_bytes;
        size_t sc_bytes = (size_t)chunk_cout * 2;
        size_t lut_bytes = 16 * 2;

        size_t pos = 64;
        uint64_t off_lut = pos; pos = ((pos + 64 + lut_bytes) + 63) & ~(size_t)63;
        uint64_t off_idx[16], off_sc[16];
        for (int k = 0; k < n_chunks; k++) {
            off_idx[k] = pos; pos = ((pos + 64 + idx_bytes) + 63) & ~(size_t)63;
            off_sc[k]  = pos; pos = ((pos + 64 + sc_bytes)  + 63) & ~(size_t)63;
        }
        uint8_t *buf = (uint8_t *)calloc(1, pos);
        if (!buf) return 0;
        buf[0] = 1;
        buf[4] = 2;
        uint32_t magic = 0xDEADBEEF;

        {
            uint32_t dt = 2; uint64_t sz = lut_bytes, d = off_lut + 64;
            memcpy(buf + off_lut, &magic, 4); memcpy(buf + off_lut + 4, &dt, 4);
            memcpy(buf + off_lut + 8, &sz, 8); memcpy(buf + off_lut + 16, &d, 8);
            memcpy(buf + d, lut16_f16, lut_bytes);
        }
        for (int k = 0; k < n_chunks; k++) {
            int r0 = row_offset + k * chunk_cout;
            int valid_rows = vocab_rows - r0;
            if (valid_rows < 0) valid_rows = 0;
            if (valid_rows > chunk_cout) valid_rows = chunk_cout;

            uint32_t dt = 8; uint64_t sz = idx_bytes, d = off_idx[k] + 64;
            memcpy(buf + off_idx[k], &magic, 4); memcpy(buf + off_idx[k] + 4, &dt, 4);
            memcpy(buf + off_idx[k] + 8, &sz, 8); memcpy(buf + off_idx[k] + 16, &d, 8);
            if (valid_rows > 0) {
                memcpy(buf + d, idx_all + (size_t)r0 * row_idx_bytes, (size_t)valid_rows * row_idx_bytes);
            }

            dt = 2; sz = sc_bytes; d = off_sc[k] + 64;
            memcpy(buf + off_sc[k], &magic, 4); memcpy(buf + off_sc[k] + 4, &dt, 4);
            memcpy(buf + off_sc[k] + 8, &sz, 8); memcpy(buf + off_sc[k] + 16, &d, 8);
            if (valid_rows > 0) {
                memcpy(buf + d, sc_all_f16 + (size_t)r0, (size_t)valid_rows * 2);
            }
        }
        NSData *wblob = [NSData dataWithBytesNoCopy:buf length:pos freeWhenDone:YES];

        NSMutableString *mil = [NSMutableString string];
        [mil appendFormat:
            @"program(1.3)\n"
            @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
            @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
            @"{\"coremltools-version\", \"9.0\"}})]\n"
            @"{\n"
            @"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
            @"        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
            @"        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
            @"        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
            @"        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
            @"        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
            @"        tensor<fp16, [1, 1, 1, 1, 16, 1]> lut = const()[name=string(\"lut\"), val=tensor<fp16, [1, 1, 1, 1, 16, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n",
            cin, seq, (unsigned long long)off_lut];
        NSMutableArray *rets = [NSMutableArray array];
        for (int k = 0; k < n_chunks; k++) {
            [mil appendFormat:
                @"        tensor<uint4, [%d, %d, 1, 1]> idx%d = const()[name=string(\"idx%d\"), val=tensor<uint4, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
                @"        tensor<fp16, [1, %d, 1, 1]> sc%d = const()[name=string(\"sc%d\"), val=tensor<fp16, [1, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
                @"        tensor<fp16, [%d, %d, 1, 1]> W%d = constexpr_lut_to_dense(indices=idx%d, lut=lut)[name=string(\"W%d\")];\n"
                @"        tensor<fp16, [1, %d, 1, %d]> c%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W%d, x=x)[name=string(\"c%d\")];\n"
                @"        tensor<fp16, [1, %d, 1, %d]> y%02d = mul(x=c%d, y=sc%d)[name=string(\"y%02d\")];\n",
                chunk_cout, cin, k, k, chunk_cout, cin, (unsigned long long)off_idx[k],
                chunk_cout, k, k, chunk_cout, (unsigned long long)off_sc[k],
                chunk_cout, cin, k, k, k,
                chunk_cout, seq, k, k, k,
                chunk_cout, seq, k, k, k, k];
            [rets addObject:[NSString stringWithFormat:@"y%02d", k]];
        }
        [mil appendFormat:@"    } -> (%@);\n}\n", [rets componentsJoinedByString:@", "]];

        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *wdict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wblob}};
        id desc = ((id (*)(id, SEL, id, id, id))objc_msgSend)(
            (id)g_clsDesc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, wdict, nil);
        if (!desc) return 0;
        id mdl = ((id (*)(id, SEL, id))objc_msgSend)((id)g_clsModel, sel_registerName("inMemoryModelWithDescriptor:"), desc);
        if (!mdl) return 0;

        NSString *hexId = ((id (*)(id, SEL))objc_msgSend)(mdl, sel_registerName("hexStringIdentifier"));
        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [wblob writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        NSError *err = nil;
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, sel_registerName("compileWithQoS:options:error:"), 21, @{}, &err);
        if (ok) {
            ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                mdl, sel_registerName("loadWithQoS:options:error:"), 21, @{}, &err);
        }
        [fm removeItemAtPath:tmpDir error:nil];
        if (!ok) return 0;

        part->ioIn = make_surface((size_t)cin * (size_t)seq * 2);
        IOSurfaceLock(part->ioIn, 0, NULL);
        memset(IOSurfaceGetBaseAddress(part->ioIn), 0, (size_t)cin * (size_t)seq * 2);
        IOSurfaceUnlock(part->ioIn, 0, NULL);

        id wIn = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)((id)g_clsIO, sel_registerName("objectWithIOSurface:"), part->ioIn);
        NSMutableArray *wOuts = [NSMutableArray array];
        NSMutableArray *oIdxs = [NSMutableArray array];
        for (int k = 0; k < n_chunks; k++) {
            part->ioOuts[k] = make_surface((size_t)chunk_cout * (size_t)seq * 2);
            [wOuts addObject:((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)((id)g_clsIO, sel_registerName("objectWithIOSurface:"), part->ioOuts[k])];
            [oIdxs addObject:@(k)];
        }
        id req = ((id (*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            (id)g_clsReq,
            sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:"),
            @[wIn], @[@0], wOuts, oIdxs, nil, nil, @0);
        part->mdl = (void *)CFBridgingRetain(mdl);
        part->req = (void *)CFBridgingRetain(req);
        part->chunk_cout = chunk_cout;
        part->n_chunks = n_chunks;
        part->row_offset = row_offset;
        return 1;
    }
}

static void free_vocab_part(AneVocabPart *p) {
    if (!p || !p->mdl) return;
    @autoreleasepool {
        NSError *err = nil;
        id mdl = (__bridge id)p->mdl;
        ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(mdl, sel_registerName("unloadWithQoS:error:"), 21, &err);
        CFRelease(p->mdl);
        CFRelease(p->req);
        CFRelease(p->ioIn);
        for (int k = 0; k < p->n_chunks; k++) {
            if (p->ioOuts[k]) CFRelease(p->ioOuts[k]);
        }
        memset(p, 0, sizeof(*p));
    }
}

void *ane_build_vocab_lut4(
    int Cin, int vocab_rows, const uint8_t *idx_packed,
    const uint16_t *lut16_f16, const uint16_t *sc_f16, int *out_fast_path
) {
    if (!ane_init() || !idx_packed || !lut16_f16 || !sc_f16 || Cin <= 0 || (Cin & 1) != 0 || vocab_rows <= 0) {
        return NULL;
    }
    AneVocabHandle *h = (AneVocabHandle *)calloc(1, sizeof(AneVocabHandle));
    if (!h) return NULL;
    h->cin = Cin;
    h->vocab_rows = vocab_rows;
    h->seq = 32;
    h->done_sem = dispatch_semaphore_create(0);
    atomic_init(&h->done_flag, 1);

    // 1) Try macOS 27+ single-conv full-vocab layout (1 x 248,320 = 7.35ms ANE, 0.8s compile).
    if ((vocab_rows & 15) == 0 && vocab_rows <= 262144) {
        if (compile_lut4_part(&h->parts[0], Cin, vocab_rows, 1, 32, 0, vocab_rows, idx_packed, lut16_f16, sc_f16)) {
            h->n_parts = 1;
            h->fast_path = 1;
            if (out_fast_path) *out_fast_path = 1;
            return (void *)h;
        }
    }

    // 2) Try macOS 27+ 2-part single-conv layout (e.g. 2 x 124,160 = 7.90ms pipelined).
    int half_rows = (vocab_rows + 1) / 2;
    if ((half_rows & 15) == 0 && half_rows <= 131072) {
        if (compile_lut4_part(&h->parts[0], Cin, half_rows, 1, 32, 0, vocab_rows, idx_packed, lut16_f16, sc_f16)) {
            if (compile_lut4_part(&h->parts[1], Cin, half_rows, 1, 32, half_rows, vocab_rows, idx_packed, lut16_f16, sc_f16)) {
                h->n_parts = 2;
                h->fast_path = 1;
                if (out_fast_path) *out_fast_path = 1;
                return (void *)h;
            }
            free_vocab_part(&h->parts[0]);
        }
    }

    // 3) Try macOS 15/26 single-dispatch 16-chunk layout (1 x 16x16,384 = 12.41ms ANE, 1 dispatch).
    int total_16k = (vocab_rows + 16383) / 16384;
    if (total_16k >= 1 && total_16k <= 16) {
        if (compile_lut4_part(&h->parts[0], Cin, 16384, total_16k, 32, 0, vocab_rows, idx_packed, lut16_f16, sc_f16)) {
            h->n_parts = 1;
            h->fast_path = 0;
            if (out_fast_path) *out_fast_path = 0;
            return (void *)h;
        }
    }

    // 4) Fallback for macOS 15/26: N parts of 8 x 16,384 (131,072 rows/part).
    int rows_per_part = 8 * 16384;
    int n_parts = (vocab_rows + rows_per_part - 1) / rows_per_part;
    if (n_parts > 4) {
        free(h);
        return NULL;
    }
    for (int p = 0; p < n_parts; p++) {
        int r0 = p * rows_per_part;
        int rem = vocab_rows - r0;
        int n_ch = (rem + 16383) / 16384;
        if (n_ch > 8) n_ch = 8;
        if (!compile_lut4_part(&h->parts[p], Cin, 16384, n_ch, 32, r0, vocab_rows, idx_packed, lut16_f16, sc_f16)) {
            for (int j = 0; j < p; j++) free_vocab_part(&h->parts[j]);
            free(h);
            return NULL;
        }
    }
    h->n_parts = n_parts;
    h->fast_path = 0;
    if (out_fast_path) *out_fast_path = 0;
    return (void *)h;
}

typedef struct {
    float v[32];
    int32_t idx[32];
} AneVocabBest;

static void scan_vocab_part_parallel(const AneVocabPart *pt, int vocab_rows, int seq, int n, AneVocabBest *out_b) {
    int n_slices = (pt->n_chunks >= 4) ? pt->n_chunks : 8;
    if (n_slices > 16) n_slices = 16;
    AneVocabBest locals[16];
    for (int s = 0; s < n_slices; s++) {
        for (int t = 0; t < n; t++) {
            locals[s].v[t] = -1e30f;
            locals[s].idx[t] = 0;
        }
    }
    AneVocabBest *locals_p = locals;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    if (pt->n_chunks >= 4) {
        dispatch_apply((size_t)pt->n_chunks, q, ^(size_t k) {
            int r_base = pt->row_offset + (int)k * pt->chunk_cout;
            int rows = vocab_rows - r_base;
            if (rows <= 0) return;
            if (rows > pt->chunk_cout) rows = pt->chunk_cout;
            IOSurfaceLock(pt->ioOuts[k], kIOSurfaceLockReadOnly, NULL);
            const _Float16 *src = (const _Float16 *)IOSurfaceGetBaseAddress(pt->ioOuts[k]);
            if (n == 2) {
                _Float16 bv0 = (_Float16)-65000.0f, bv1 = (_Float16)-65000.0f;
                int32_t bi0 = r_base, bi1 = r_base;
                for (int r = 0; r < rows; r++) {
                    const _Float16 *rp = src + (size_t)r * (size_t)seq;
                    _Float16 v0 = rp[0], v1 = rp[1];
                    if (v0 > bv0) { bv0 = v0; bi0 = r_base + r; }
                    if (v1 > bv1) { bv1 = v1; bi1 = r_base + r; }
                }
                locals_p[k].v[0] = (float)bv0; locals_p[k].idx[0] = bi0;
                locals_p[k].v[1] = (float)bv1; locals_p[k].idx[1] = bi1;
            } else if (n == 4) {
                _Float16 bv0 = (_Float16)-65000.0f, bv1 = (_Float16)-65000.0f;
                _Float16 bv2 = (_Float16)-65000.0f, bv3 = (_Float16)-65000.0f;
                int32_t bi0 = r_base, bi1 = r_base, bi2 = r_base, bi3 = r_base;
                for (int r = 0; r < rows; r++) {
                    const _Float16 *rp = src + (size_t)r * (size_t)seq;
                    _Float16 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
                    if (v0 > bv0) { bv0 = v0; bi0 = r_base + r; }
                    if (v1 > bv1) { bv1 = v1; bi1 = r_base + r; }
                    if (v2 > bv2) { bv2 = v2; bi2 = r_base + r; }
                    if (v3 > bv3) { bv3 = v3; bi3 = r_base + r; }
                }
                locals_p[k].v[0] = (float)bv0; locals_p[k].idx[0] = bi0;
                locals_p[k].v[1] = (float)bv1; locals_p[k].idx[1] = bi1;
                locals_p[k].v[2] = (float)bv2; locals_p[k].idx[2] = bi2;
                locals_p[k].v[3] = (float)bv3; locals_p[k].idx[3] = bi3;
            } else {
                _Float16 bv[32];
                int32_t bi[32];
                for (int t = 0; t < n; t++) { bv[t] = (_Float16)-65000.0f; bi[t] = r_base; }
                for (int r = 0; r < rows; r++) {
                    const _Float16 *rp = src + (size_t)r * (size_t)seq;
                    for (int t = 0; t < n; t++) {
                        _Float16 v = rp[t];
                        if (v > bv[t]) { bv[t] = v; bi[t] = r_base + r; }
                    }
                }
                for (int t = 0; t < n; t++) { locals_p[k].v[t] = (float)bv[t]; locals_p[k].idx[t] = bi[t]; }
            }
            IOSurfaceUnlock(pt->ioOuts[k], kIOSurfaceLockReadOnly, NULL);
        });
    } else {
        for (int k = 0; k < pt->n_chunks; k++) {
            int r_base = pt->row_offset + k * pt->chunk_cout;
            int rows = vocab_rows - r_base;
            if (rows <= 0) continue;
            if (rows > pt->chunk_cout) rows = pt->chunk_cout;
            IOSurfaceLock(pt->ioOuts[k], kIOSurfaceLockReadOnly, NULL);
            const _Float16 *src = (const _Float16 *)IOSurfaceGetBaseAddress(pt->ioOuts[k]);
            int per = (rows + n_slices - 1) / n_slices;
            dispatch_apply((size_t)n_slices, q, ^(size_t s) {
                int r0 = (int)s * per;
                int r1 = r0 + per;
                if (r1 > rows) r1 = rows;
                if (r0 >= r1) return;
                if (n == 2) {
                    _Float16 bv0 = (_Float16)-65000.0f, bv1 = (_Float16)-65000.0f;
                    int32_t bi0 = r_base + r0, bi1 = r_base + r0;
                    for (int r = r0; r < r1; r++) {
                        const _Float16 *rp = src + (size_t)r * (size_t)seq;
                        _Float16 v0 = rp[0], v1 = rp[1];
                        if (v0 > bv0) { bv0 = v0; bi0 = r_base + r; }
                        if (v1 > bv1) { bv1 = v1; bi1 = r_base + r; }
                    }
                    if ((float)bv0 > locals_p[s].v[0]) { locals_p[s].v[0] = (float)bv0; locals_p[s].idx[0] = bi0; }
                    if ((float)bv1 > locals_p[s].v[1]) { locals_p[s].v[1] = (float)bv1; locals_p[s].idx[1] = bi1; }
                } else if (n == 4) {
                    _Float16 bv0 = (_Float16)-65000.0f, bv1 = (_Float16)-65000.0f;
                    _Float16 bv2 = (_Float16)-65000.0f, bv3 = (_Float16)-65000.0f;
                    int32_t bi0 = r_base + r0, bi1 = r_base + r0, bi2 = r_base + r0, bi3 = r_base + r0;
                    for (int r = r0; r < r1; r++) {
                        const _Float16 *rp = src + (size_t)r * (size_t)seq;
                        _Float16 v0 = rp[0], v1 = rp[1], v2 = rp[2], v3 = rp[3];
                        if (v0 > bv0) { bv0 = v0; bi0 = r_base + r; }
                        if (v1 > bv1) { bv1 = v1; bi1 = r_base + r; }
                        if (v2 > bv2) { bv2 = v2; bi2 = r_base + r; }
                        if (v3 > bv3) { bv3 = v3; bi3 = r_base + r; }
                    }
                    if ((float)bv0 > locals_p[s].v[0]) { locals_p[s].v[0] = (float)bv0; locals_p[s].idx[0] = bi0; }
                    if ((float)bv1 > locals_p[s].v[1]) { locals_p[s].v[1] = (float)bv1; locals_p[s].idx[1] = bi1; }
                    if ((float)bv2 > locals_p[s].v[2]) { locals_p[s].v[2] = (float)bv2; locals_p[s].idx[2] = bi2; }
                    if ((float)bv3 > locals_p[s].v[3]) { locals_p[s].v[3] = (float)bv3; locals_p[s].idx[3] = bi3; }
                } else {
                    _Float16 bv[32];
                    int32_t bi[32];
                    for (int t = 0; t < n; t++) { bv[t] = (_Float16)-65000.0f; bi[t] = r_base + r0; }
                    for (int r = r0; r < r1; r++) {
                        const _Float16 *rp = src + (size_t)r * (size_t)seq;
                        for (int t = 0; t < n; t++) {
                            _Float16 v = rp[t];
                            if (v > bv[t]) { bv[t] = v; bi[t] = r_base + r; }
                        }
                    }
                    for (int t = 0; t < n; t++) {
                        if ((float)bv[t] > locals_p[s].v[t]) { locals_p[s].v[t] = (float)bv[t]; locals_p[s].idx[t] = bi[t]; }
                    }
                }
            });
            IOSurfaceUnlock(pt->ioOuts[k], kIOSurfaceLockReadOnly, NULL);
        }
    }

    for (int t = 0; t < n; t++) {
        out_b->v[t] = -1e30f;
        out_b->idx[t] = 0;
        for (int s = 0; s < n_slices; s++) {
            if (locals[s].v[t] > out_b->v[t]) {
                out_b->v[t] = locals[s].v[t];
                out_b->idx[t] = locals[s].idx[t];
            }
        }
    }
}

int ane_vocab_argmax_async(void *vh, const uint16_t *x_bf16, int B) {
    AneVocabHandle *h = (AneVocabHandle *)vh;
    if (!h || !x_bf16 || B <= 0 || B > h->seq) return -1;
    for (int p = 0; p < h->n_parts; p++) {
        write_bf16_to_iosurface(h->parts[p].ioIn, x_bf16, B, h->cin, h->seq);
    }
    h->pending_B = B;
    atomic_store_explicit(&h->done_flag, 0, memory_order_release);
    dispatch_async(g_ane_q, ^{
        @autoreleasepool {
            int rc = 0;
            int n = h->pending_B;
            int np = h->n_parts;
            AneVocabBest part_best[4];
            AneVocabBest *pb_p = part_best;
            dispatch_group_t grp = dispatch_group_create();
            dispatch_queue_t scan_q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

            for (int p = 0; p < np; p++) {
                AneVocabPart *pt = &h->parts[p];
                id mdl = (__bridge id)pt->mdl;
                id req = (__bridge id)pt->req;
                NSError *err = nil;
                BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                    mdl, sel_registerName("evaluateWithQoS:options:request:error:"), 21, @{}, req, &err);
                if (!ok) {
                    rc = -2;
                    break;
                }
                if (p + 1 < np) {
                    int pp = p;
                    dispatch_group_async(grp, scan_q, ^{
                        scan_vocab_part_parallel(&h->parts[pp], h->vocab_rows, h->seq, n, &pb_p[pp]);
                    });
                } else {
                    scan_vocab_part_parallel(pt, h->vocab_rows, h->seq, n, &pb_p[p]);
                }
            }
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);

            if (rc == 0) {
                for (int t = 0; t < n; t++) {
                    float bv = -1e30f;
                    int32_t bi = 0;
                    for (int p = 0; p < np; p++) {
                        if (part_best[p].v[t] > bv) {
                            bv = part_best[p].v[t];
                            bi = part_best[p].idx[t];
                        }
                    }
                    h->out_ids_buf[t] = bi;
                }
            }
            h->async_rc = rc;
            atomic_store_explicit(&h->done_flag, 1, memory_order_release);
            dispatch_semaphore_signal(h->done_sem);
        }
    });
    return 0;
}

int ane_vocab_poll(void *vh) {
    AneVocabHandle *h = (AneVocabHandle *)vh;
    if (!h) return 1;
    return atomic_load_explicit(&h->done_flag, memory_order_acquire);
}

int ane_vocab_wait(void *vh, int32_t *out_ids, int B) {
    AneVocabHandle *h = (AneVocabHandle *)vh;
    if (!h) return -1;
    dispatch_semaphore_wait(h->done_sem, DISPATCH_TIME_FOREVER);
    if (h->async_rc == 0 && out_ids && B > 0) {
        int n = B < h->pending_B ? B : h->pending_B;
        memcpy(out_ids, h->out_ids_buf, (size_t)n * sizeof(int32_t));
    }
    return h->async_rc;
}

void ane_vocab_free(void *vh) {
    AneVocabHandle *h = (AneVocabHandle *)vh;
    if (!h) return;
    for (int p = 0; p < h->n_parts; p++) {
        free_vocab_part(&h->parts[p]);
    }
    free(h);
}
