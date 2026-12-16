// An ANE output is retained by both its request and a no-copy Metal buffer.
// No slot is written twice until the preceding GPU sequence is synchronized.
#include <Python.h>
#import <Metal/Metal.h>
#include "ffn_standard.m"
#include "ffn_prefix.h"
#include "ffn_energy.h"

enum { AttentionBytes = Tokens*sizeof(_Float16), QKVBytes = 3*AttentionBytes, SlotCount=2*TrainWindows };
// The compact bank is physically smaller, never a slice of a QKV allocation.
static IOSurfaceRef slots[SlotCount];
static void *requests[TrainWindows];
static id<MTLBuffer> shared[SlotCount];
static bool used[TrainWindows];

static int allocate_slots(int first, size_t bytes) {
    @autoreleasepool {
        id<MTLDevice> device=MTLCreateSystemDefaultDevice();
        if (!device) return -1;
        for (int i=first;i<first+TrainWindows;i++) {
            require_ok(!slots[i],"Duplicate slot bank");
            IOSurfaceRef s=slots[i]=make_surface(bytes);
            require_ok(s && IOSurfaceGetAllocSize(s)==bytes,"Unexpected ANE output allocation");
            void *base=IOSurfaceGetBaseAddress(s);
            IOSurfaceRef keeper=(IOSurfaceRef)CFRetain(s);
            shared[i]=[device newBufferWithBytesNoCopy:base length:bytes
                          options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                              (void)p; (void)n; CFRelease(keeper);
                          }];
            if (!shared[i]) { CFRelease(keeper); return -2; }
            if (shared[i].contents!=base || shared[i].length!=bytes) return -3;
            if (first) continue;
            Kern view=*prefix_kernel;
            view.ioOut=s;
            requests[i]=make_request(&view,view.ioIn);
            require_ok(requests[i]!=NULL,"Missing output request");
        }
        return TrainWindows;
    }
}

int nf_slots_init(void) {
    return allocate_slots(0,QKVBytes);
}

size_t nf_sdpa_slots(void) {
    require_ok(allocate_slots(TrainWindows,AttentionBytes)==TrainWindows,"Missing SDPA output slots");
    size_t bytes=0;
    for (int i=TrainWindows;i<SlotCount;i++) bytes+=IOSurfaceGetAllocSize(slots[i]);
    return bytes;
}

// DLPack legacy capsule ABI. kDLMetal=8, kDLFloat=2, shape C-contiguous.
// The managed tensor retains its own reference until MLX releases the data.
typedef struct {
    void *data;
    struct { int32_t type,index; } device;
    int32_t ndim;
    struct { uint8_t code,bits; uint16_t lanes; } dtype;
    int64_t *shape,*strides;
    uint64_t byte_offset;
} NFDLTensor;
typedef struct NFManaged {
    NFDLTensor tensor;
    void *owner;
    void (*drop)(struct NFManaged *);
    int64_t dims[3], strides[3];
} NFManaged;

static void nf_drop(NFManaged *p) {
    CFRelease(p->owner);
    free(p);
}

static void nf_capsule_drop(PyObject *capsule) {
    if (PyCapsule_IsValid(capsule,"dltensor"))
        nf_drop(PyCapsule_GetPointer(capsule,"dltensor"));
}

// Called via PyDLL, with the Python GIL held.
PyObject *nf_slot_capsule(int index, int metal) {
    require_ok(index>=0 && index<SlotCount && shared[index],"Missing shared slot");
    NFManaged *d=checked_zero(sizeof(*d));
    d->owner=(void *)CFBridgingRetain(shared[index]);
    d->dims[0]=index<TrainWindows?3:1; d->dims[1]=DIM; d->dims[2]=SEQ;
    d->strides[0]=Tokens; d->strides[1]=SEQ; d->strides[2]=1;
    d->tensor=(NFDLTensor){metal?d->owner:shared[index].contents,{metal?8:1,0},3,
                           {2,16,1},d->dims,d->strides,0};
    d->drop=nf_drop;
    PyObject *cap=PyCapsule_New(d,"dltensor",nf_capsule_drop);
    if (!cap) nf_drop(d);
    return cap;
}

int nf_alias(PyObject *array, int index) {
    require_ok(index>=0 && index<SlotCount && shared[index],"Bad slot");
    Py_buffer b;
    if (PyObject_GetBuffer(array,&b,PyBUF_STRIDES|PyBUF_FORMAT)) return -1;
    int same=b.buf==shared[index].contents && b.buf==IOSurfaceGetBaseAddress(slots[index]) &&
             b.len==(index<TrainWindows?QKVBytes:AttentionBytes) &&
             b.itemsize==2 && PyBuffer_IsContiguous(&b,'C');
    PyBuffer_Release(&b);
    return same;
}

void nf_slots_reset(void) {
    memset(used,0,sizeof(used));
}

void nf_project_slot(int i, double *times) {
    @autoreleasepool {
        require_ok(i>=0 && i<TrainWindows && !used[i],"QKV output is still in use");
        double t=ms();
        nf_prefix_input(i);
        Kern dispatch=*prefix_kernel;
        dispatch.request=requests[i];
        dispatch.ioOut=slots[i];
        double ready=ms();
        evaluate(&dispatch);
        double done=ms();
        used[i]=true;
        prefix_calls++;
        times[0]=ready-t;
        times[1]=done-ready;
    }
}

void nf_read_slot(int i, void *out, size_t bytes) {
    require_ok(i>=0 && i<SlotCount && slots[i] && used[i%TrainWindows],"Uninitialized output slot");
    int channels=i<TrainWindows?3*DIM:DIM;
    size_t expected=channels*SEQ*sizeof(_Float16);
    if (bytes==2*expected) io_read_fp16(slots[i],out,0,channels,SEQ);
    else {
        require_ok(bytes==expected,"Invalid output size");
        require_ok(!IOSurfaceLock(slots[i],kIOSurfaceLockReadOnly,NULL),"QKV copy lock");
        memcpy(out,IOSurfaceGetBaseAddress(slots[i]),expected);
        IOSurfaceUnlock(slots[i],kIOSurfaceLockReadOnly,NULL);
    }
}

// Extra held-out windows for comparing public backends, outside timing.
double nf_predictions(const uint16_t *ids, uint16_t *pred, int *correct) {
    for (int t=0;t<=SEQ;t++) require_ok(ids[t]<VOCAB,"Bad held-out token");
    model_forward(model,work,run,ids,SEQ,false);
    for (int t=0;t<SEQ;t++) {
        float peak;
        vDSP_Length best;
        vDSP_maxvi(work->logits+t*VOCAB,1,&peak,&best,VOCAB);
        require_ok(isfinite(peak) && best<VOCAB,"Invalid prediction");
        pred[t]=(uint16_t)best;
    }
    Score result=classify(model,work,ids+1,false);
    *correct=result.correct;
    return result.nll;
}

void nf_apple_answers(const char *tokenizer, const char *label) {
    @autoreleasepool {
        NFTokenizer tok={0};
        require_ok(nf_tokenizer_load(&tok,tokenizer,VOCAB),"Cannot load tokenizer");
        Run *single[]={run,NULL};
        run->mode=label;
        questions(model,work,single,&tok,batch);
        run->mode="mlx_gpu";
        nf_tokenizer_free(&tok);
    }
}

void nf_slots_close(void) {
    @autoreleasepool {
        for (int i=0;i<SlotCount;i++) {
            if (!slots[i]) continue;
            if (i<TrainWindows) CFRelease(requests[i]);
            shared[i]=nil;
            CFRelease(slots[i]);
            slots[i]=NULL;
        }
    }
}

#include "ffn_input.h"
