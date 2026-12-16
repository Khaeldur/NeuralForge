// Read cumulative system counters only. No process or user information.
#import <Foundation/Foundation.h>
#include <dlfcn.h>

static CFDictionaryRef (*energyGroup)(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t);
static CFTypeRef (*energySubscribe)(CFTypeRef,CFMutableDictionaryRef,CFMutableDictionaryRef*,uint64_t,CFTypeRef);
static CFDictionaryRef (*energySample)(CFTypeRef,CFMutableDictionaryRef,CFTypeRef);
static CFDictionaryRef (*energyDelta)(CFDictionaryRef,CFDictionaryRef,CFTypeRef);
static CFStringRef (*energyName)(CFDictionaryRef);
static CFStringRef (*energyUnit)(CFDictionaryRef);
static int64_t (*energyValue)(CFDictionaryRef,int);
static CFTypeRef subscription;
static CFMutableDictionaryRef group, subscribed;
static CFDictionaryRef initialSample;
static uint64_t beforeTime;

int nf_energy_open(void) {
    void *lib=dlopen("/usr/lib/libIOReport.dylib",RTLD_NOW|RTLD_LOCAL);
    if (!lib) return -1;
#define READ_FN(dest, name) if (!(dest=dlsym(lib,#name))) return -2
    READ_FN(energyGroup,IOReportCopyChannelsInGroup);
    READ_FN(energySubscribe,IOReportCreateSubscription);
    READ_FN(energySample,IOReportCreateSamples);
    READ_FN(energyDelta,IOReportCreateSamplesDelta);
    READ_FN(energyName,IOReportChannelGetChannelName);
    READ_FN(energyUnit,IOReportChannelGetUnitLabel);
    READ_FN(energyValue,IOReportSimpleGetIntegerValue);
#undef READ_FN
    CFDictionaryRef src=energyGroup(CFSTR("Energy Model"),NULL,0,0,0);
    if (!src) return -3;
    group=CFDictionaryCreateMutableCopy(NULL,0,src);
    CFRelease(src);
    subscription=energySubscribe(NULL,group,&subscribed,0,NULL);
    return subscription?0:-4;
}

int nf_energy_begin(void) {
    if (!subscription || initialSample) return -1;
    initialSample=energySample(subscription,group,NULL);
    beforeTime=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    return initialSample?0:-2;
}

int nf_energy_end(char *out, size_t capacity) {
    @autoreleasepool {
        if (!initialSample) return -1;
        uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        CFDictionaryRef final=energySample(subscription,group,NULL);
        if (!final) return -2;
        NSDictionary *delta=CFBridgingRelease(energyDelta(initialSample,final,NULL));
        CFRelease(initialSample); initialSample=NULL;
        CFRelease(final);
        NSArray *channels=delta[@"IOReportChannels"];
        if (!channels.count) return -3;
        NSMutableArray *values=[NSMutableArray array];
        for (NSDictionary *row in channels) {
            CFDictionaryRef ch=(__bridge CFDictionaryRef)row;
            NSString *key=(__bridge NSString *)energyName(ch);
            NSString *unit=(__bridge NSString *)energyUnit(ch);
            if (!key || !unit) continue;
            [values addObject:@[key,unit,@(energyValue(ch,0))]];
        }
        NSDictionary *result=@{@"ns":@(now-beforeTime),@"channels":values};
        NSData *bytes=[NSJSONSerialization dataWithJSONObject:result options:0 error:nil];
        if (!bytes || bytes.length>=capacity) return -4;
        memcpy(out,bytes.bytes,bytes.length); out[bytes.length]=0;
        return 0;
    }
}

void nf_energy_close(void) {
    if (initialSample) CFRelease(initialSample);
    if (subscription) CFRelease(subscription);
    if (subscribed) CFRelease(subscribed);
    if (group) CFRelease(group);
    subscription=NULL; subscribed=NULL; group=NULL; initialSample=NULL;
}
