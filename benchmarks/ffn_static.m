// The CLI and dynamic prototype declare incompatible model types and macros.
// Keep the actual CLI MIL generator in a separate translation unit.
#include <stories_mil.h>

NSString *static_ffn_program(int dim, int hidden, int seq) {
    model_config_defaults();
    if (DIM != dim || HIDDEN != hidden || SEQ != seq) return nil;
    return gen_ffn_fwd_taps();
}

NSString *static_ffn_backward_program(int dim, int hidden, int seq) {
    model_config_defaults();
    if (DIM != dim || HIDDEN != hidden || SEQ != seq) return nil;
    return gen_ffn_bwd();
}

NSDictionary *static_backward_blobs(const float *w1, const float *w2, const float *w3) {
    return @{
        @"@model_path/weights/w2t.bin": @{@"offset": @0, @"data": build_blob_t(w2,DIM,HIDDEN)},
        @"@model_path/weights/w1t.bin": @{@"offset": @0, @"data": build_blob_t(w1,HIDDEN,DIM)},
        @"@model_path/weights/w3t.bin": @{@"offset": @0, @"data": build_blob_t(w3,HIDDEN,DIM)}
    };
}
