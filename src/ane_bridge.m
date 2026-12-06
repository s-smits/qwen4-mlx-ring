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
