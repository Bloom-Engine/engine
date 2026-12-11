// Loaded with DYLD_INSERT_LIBRARIES into any build: the GPU's start and end of every command buffer, in order of commit,
// and the memory at the end, written to $GPUTRACE. With GPUTRACE_ALONE each is waited for before the next,
// with GPUTRACE_FRAME each submission.
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <mach/mach.h>
#include <stdlib.h>
#include <stdatomic.h>
#define MAX 2000000
typedef struct { double start, end; char label[40]; } Row;
static Row *rows; static _Atomic int count; static BOOL alone, byFrame; static void (*commitBefore)(id, SEL);
static id<MTLDevice> device; static unsigned long long peakGpu, peakFoot;
// GPUTRACE_PASSES: a file that gets, for every pass, the GPU's time in its vertex and in its fragment (or compute) part
typedef struct { char label[40]; id<MTLCounterSampleBuffer> buffer; int at; unsigned kind; } Pass;
static Pass *passes; static _Atomic int passCount; static id<MTLCounterSampleBuffer> sampleBuffers[512]; static _Atomic int nextSample; static id<MTLCounterSet> stamps;
static id (*renderBefore)(id, SEL, id), (*computeDescBefore)(id, SEL, id), (*computeTypeBefore)(id, SEL, NSUInteger); static void (*setLabelBefore)(id, SEL, id);
#define PER 4096
static int take(id<MTLDevice> d, id<MTLCounterSampleBuffer> *b) { int at = atomic_fetch_add(&nextSample, 4); int n = at / PER; if (n >= 512) return -1;
  @synchronized (stamps) { if (!sampleBuffers[n]) { MTLCounterSampleBufferDescriptor *x = [MTLCounterSampleBufferDescriptor new]; x.counterSet = stamps; x.storageMode = MTLStorageModeShared; x.sampleCount = PER; NSError *e = nil;
    sampleBuffers[n] = [d newCounterSampleBufferWithDescriptor:x error:&e]; if (!sampleBuffers[n]) { fprintf(stderr, "gputrace: %s\n", e.description.UTF8String); return -1; } } }
  *b = sampleBuffers[n]; return at % PER; }
static char passKey;
static id noted(id encoder, id<MTLCounterSampleBuffer> b, int at, unsigned kind) { int n = passCount++; if (n < MAX) { passes[n].buffer = b; passes[n].at = at; passes[n].kind = kind; objc_setAssociatedObject(encoder, &passKey, @(n + 1), OBJC_ASSOCIATION_RETAIN); } return encoder; }
static id renderNow(id self, SEL cmd, MTLRenderPassDescriptor *d) { id<MTLCounterSampleBuffer> b; int at = take([self device], &b); if (at < 0) return renderBefore(self, cmd, d);
  MTLRenderPassDescriptor *c = [d copy]; c.sampleBufferAttachments[0].sampleBuffer = b; c.sampleBufferAttachments[0].startOfVertexSampleIndex = at; c.sampleBufferAttachments[0].endOfVertexSampleIndex = at + 1;
  c.sampleBufferAttachments[0].startOfFragmentSampleIndex = at + 2; c.sampleBufferAttachments[0].endOfFragmentSampleIndex = at + 3; return noted(renderBefore(self, cmd, c), b, at, 0); }
static id computeDescNow(id self, SEL cmd, MTLComputePassDescriptor *d) { id<MTLCounterSampleBuffer> b; int at = take([self device], &b); if (at < 0) return computeDescBefore(self, cmd, d);
  MTLComputePassDescriptor *c = [d copy]; c.sampleBufferAttachments[0].sampleBuffer = b; c.sampleBufferAttachments[0].startOfEncoderSampleIndex = at; c.sampleBufferAttachments[0].endOfEncoderSampleIndex = at + 1; return noted(computeDescBefore(self, cmd, c), b, at, 1); }
static id computeTypeNow(id self, SEL cmd, NSUInteger type) { MTLComputePassDescriptor *d = [MTLComputePassDescriptor new]; d.dispatchType = type; return computeDescNow(self, @selector(computeCommandEncoderWithDescriptor:), d); }
static void setLabelNow(id self, SEL cmd, NSString *l) { NSNumber *n = objc_getAssociatedObject(self, &passKey); if (n && l) strlcpy(passes[n.intValue - 1].label, l.UTF8String, 40); setLabelBefore(self, cmd, l); }
static IMP swap(Class c, SEL s, IMP to) { for (; c; c = class_getSuperclass(c)) { unsigned n; Method *m = class_copyMethodList(c, &n); IMP old = NULL; for (unsigned i = 0; i < n; i++) if (method_getName(m[i]) == s) { old = method_setImplementation(m[i], to); break; } free(m); if (old) return old; } return NULL; }
static void passesAtEnd(void) { FILE *f = fopen(getenv("GPUTRACE_PASSES"), "w"); if (!f) return; NSData *data[512] = {0};
  for (int i = 0; i < passCount && i < MAX; i++) { Pass *p = passes + i; int n = -1; for (int k = 0; k < 512 && sampleBuffers[k]; k++) if (sampleBuffers[k] == p->buffer) { n = k; break; } if (n < 0) continue;
    if (!data[n]) data[n] = [p->buffer resolveCounterRange:NSMakeRange(0, PER)]; const MTLCounterResultTimestamp *t = (const MTLCounterResultTimestamp *)data[n].bytes + p->at;
    if (p->kind) fprintf(f, "%s\tc\t%llu\t%llu\t0\t0\n", p->label, t[0].timestamp, t[1].timestamp); else fprintf(f, "%s\tr\t%llu\t%llu\t%llu\t%llu\n", p->label, t[0].timestamp, t[1].timestamp, t[2].timestamp, t[3].timestamp); } fclose(f); }
static unsigned long long footprint(void) { task_vm_info_data_t i; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &n); return i.phys_footprint; }
static BOOL last(id<MTLCommandBuffer> c) { return YES; }
static BOOL native; static id<MTLCommandQueue> fillQueue; static id<MTLComputePipelineState> fillState; static id<MTLBuffer> fillBuffer;
// GPUTRACE_FILL=<rounds>: work after each frame, so that the GPU does not idle and lower its clock
static void fill(id<MTLDevice> d) { static int n = -1; if (n < 0) { n = atoi(getenv("GPUTRACE_FILL") ?: "0"); if (n) { fillQueue = [d newCommandQueue]; fillBuffer = [d newBufferWithLength:1 << 20 options:MTLResourceStorageModePrivate]; NSError *e = nil;
    id<MTLLibrary> l = [d newLibraryWithSource:@"kernel void f(device float *b [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) { float x = i; for (uint k = 0; k < n; k++) x = metal::sin(x) + k; b[i] = x; }" options:nil error:&e];
    fillState = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"f"] error:&e]; } }
  if (!n) return; id<MTLCommandBuffer> c = [fillQueue commandBuffer]; c.label = @"fill"; id<MTLComputeCommandEncoder> x = [c computeCommandEncoder]; x.label = @"fill"; [x setComputePipelineState:fillState]; [x setBuffer:fillBuffer offset:0 atIndex:0]; unsigned k = n; [x setBytes:&k length:4 atIndex:1];
  [x dispatchThreads:MTLSizeMake(1 << 18, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; [x endEncoding]; [c commit]; [c waitUntilCompleted]; }
static void commitNow(id<MTLCommandBuffer> self, SEL cmd) {
  if ([self.label isEqual:@"fill"]) { commitBefore(self, cmd); return; }
  int n = count++;
  if (n < MAX) { Row *r = rows + n; strlcpy(r->label, self.label.UTF8String ?: "-", sizeof r->label);
    [self addCompletedHandler:^(id<MTLCommandBuffer> c) { r->start = c.GPUStartTime; r->end = c.GPUEndTime; }]; }
  if ([self.label isEqual:@"writes"]) native = YES;
  if (n % 64 == 0) { device = self.device; unsigned long long g = device.currentAllocatedSize, f = footprint(); if (g > peakGpu) peakGpu = g; if (f > peakFoot) peakFoot = f; }
  commitBefore(self, cmd); if (alone) [self waitUntilCompleted];
  // the last of a submission: wgpu's Signal, or anything of the native backend's but the writes
  if (byFrame) { NSString *l = self.label; if (![l isEqual:@"writes"] && (native || [l isEqual:@"(wgpu internal) Signal"])) { [self waitUntilCompleted]; if (!native || last(self)) fill(self.device); } }
}
static void atEnd(void) { FILE *f = fopen(getenv("GPUTRACE"), "w"); if (!f) return;
  fprintf(f, "memory\t%llu\t%llu\n", peakGpu, peakFoot);
  for (int i = 0; i < count && i < MAX; i++) fprintf(f, "%.9f\t%.9f\t%s\n", rows[i].start, rows[i].end, rows[i].label); fclose(f); }
__attribute__((constructor)) static void start(void) { if (!getenv("GPUTRACE")) return; @autoreleasepool {
  rows = calloc(MAX, sizeof(Row)); alone = getenv("GPUTRACE_ALONE") != NULL; byFrame = getenv("GPUTRACE_FRAME") != NULL;
  id<MTLCommandBuffer> one = [[MTLCreateSystemDefaultDevice() newCommandQueue] commandBuffer];
  for (Class c = [one class]; c; c = class_getSuperclass(c)) { unsigned n; Method *m = class_copyMethodList(c, &n); BOOL has = NO;
    for (unsigned i = 0; i < n; i++) if (method_getName(m[i]) == @selector(commit)) { commitBefore = (void *)method_setImplementation(m[i], (IMP)commitNow); has = YES; break; }
    free(m); if (has) break; }
  if (getenv("GPUTRACE_PASSES")) { passes = calloc(MAX, sizeof(Pass)); id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    for (id<MTLCounterSet> set in d.counterSets) if ([set.name isEqual:MTLCommonCounterSetTimestamp]) stamps = set;
    id<MTLTexture> t = [d newTextureWithDescriptor:({ MTLTextureDescriptor *x = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO]; x.usage = MTLTextureUsageRenderTarget; x.storageMode = MTLStorageModePrivate; x; })];
    MTLRenderPassDescriptor *r = [MTLRenderPassDescriptor new]; r.colorAttachments[0].texture = t; id<MTLRenderCommandEncoder> re = [one renderCommandEncoderWithDescriptor:r]; [re endEncoding]; id<MTLComputeCommandEncoder> ce = [one computeCommandEncoder]; [ce endEncoding];
    setLabelBefore = (void *)swap([re class], @selector(setLabel:), (IMP)setLabelNow); if ([ce class] != [re class]) { IMP o = swap([ce class], @selector(setLabel:), (IMP)setLabelNow); if (o && o != (IMP)setLabelNow) setLabelBefore = (void *)o; }
    renderBefore = (void *)swap([one class], @selector(renderCommandEncoderWithDescriptor:), (IMP)renderNow); computeDescBefore = (void *)swap([one class], @selector(computeCommandEncoderWithDescriptor:), (IMP)computeDescNow); computeTypeBefore = (void *)swap([one class], @selector(computeCommandEncoderWithDispatchType:), (IMP)computeTypeNow);
    fprintf(stderr, "gputrace: %p %p %p %p\n", renderBefore, computeDescBefore, computeTypeBefore, setLabelBefore); atexit(passesAtEnd); }
  atexit(atEnd); } }
