#pragma once
// Six balanced rounds: all permutations for triples, AB and BA thrice for pairs.
typedef enum { CapStudy, DW13Study, DW2Study, DHStudy, HStudy, GateStudy, SplitGateStudy,
               PackedGateStudy, SumStudy, DXStudy, DYStudy, SharedDYStudy, DYScaleStudy, DYPeakStudy,
               DYReadStudy, DYBandStudy, DayStudy } TimingStudy;
static int time_stability(double process_start, TimingStudy study) {
    bool compare_dw=study!=CapStudy;
    bool split_output=study==SplitGateStudy || study==PackedGateStudy;
    bool compare_gate=study==GateStudy || split_output;
    bool shared_dy=study==SharedDYStudy;
    bool days=study==DayStudy;
    bool compare_band=study==DYBandStudy || days;
    bool compare_read=study==DYReadStudy || compare_band;
    bool compare_peak=study==DYPeakStudy || compare_read;
    bool compare_scale=study==DYScaleStudy || compare_peak;
    bool compare_dy=study==DYStudy || shared_dy || compare_scale;
    bool compare_dx=study==DXStudy || compare_dy;
    bool compare_sum=study==SumStudy || compare_dx;
    int nvariants=compare_gate || shared_dy || compare_scale ? 2 : 3;
    bool shared_dh=study==HStudy || compare_gate || compare_sum;
    bool gate16=study==DHStudy || shared_dh;
    bool direct=study==DW2Study || gate16;
    static const int order[][3] = {
        {0,1,2}, {1,2,0}, {2,0,1},
        {0,2,1}, {2,1,0}, {1,0,2}
    };
    static const ScaleMode caps[] = {Boost,Two,Bands};
    static const char *cap_names[] = {"boost","two","bands"};
    static const char *dw_names[] = {"separate","stacked","direct"};
    static const char *dw2_names[] = {"transpose","direct2","gate16"};
    static const char *dh_names[] = {"gate16","copy16","shared16"};
    static const char *h_names[] = {"shared16","hcopy16","hshared16"};
    static const char *sum_names[] = {"gpacked16","sum16","first16"};
    static const char *dx_names[] = {"first16","dx16","dxfirst16"};
    static const char *dy_names[] = {"dxfirst16","dycopy16","dydual16"};
    static const char *shared_dy_names[] = {"dxfirst16","dyshared16"};
    static const char *scale_names[] = {"dyshared16","dyscale16"};
    static const char *peak_names[] = {"dyscale16","dypeak16"};
    static const char *band_names[] = {"dyread16","dyband16"};
    static const char *read_names[] = {"dypeak16","dyread16"};
    const char *gate_names[] = {"hshared16",study==PackedGateStudy ? "gpacked16" :
                                            study==SplitGateStudy ? "gsplit16" : "gshared16"};
    const char *const *labels=days ? day_modes : compare_band ? band_names : compare_read ? read_names : compare_peak ? peak_names :
                        compare_scale ? scale_names : shared_dy ? shared_dy_names :
                        compare_dy ? dy_names : compare_dx ? dx_names :
                        compare_sum ? sum_names : compare_gate ? gate_names :
                        study==HStudy ? h_names : study==DHStudy ? dh_names :
                        study==DW2Study ? dw2_names : compare_dw ? dw_names : cap_names;
    enum { Rounds=sizeof(order)/sizeof(*order), Trials=sizeof(trials)/sizeof(*trials) };
    StabilityBuffers *s=alloc_stability_buffers(days || !compare_dy,true);
    Data *data=malloc(sizeof(*data));
    require_ok(s && data,"Timing allocation failed");
    Chain c={.layout=direct ? DirectDW : SeparateDW,
             .dw2_layout=compare_sum ? PackedGateDW2 : gate16 ? Gate16DW2 : TransposedDW2,
             .dh_layout=shared_dh ? SharedDH16 : RoundTripDH,
             .weight_sum=compare_dx ? FirstGroupSum : StagedSum,
             .activation_sum=compare_dy ? FirstGroupDX : StagedDX,
             .dy_layout=compare_scale ? SharedDY16 : SeparateDY,
             .fuse_dy_scale=compare_peak,
             .reuse_dy_peak=compare_read,.read_dy_source=compare_band,
             .back={.h_layout=compare_gate || compare_sum ? SharedH16 : RoundTripH}};
    if (days) c=band_config(day_modes[0]);
    double start=ms();
    init_chain(&c);
    double base_setup=ms()-start, stage_ms=0, warmup=0;
    Chain variants[]={c,c,c};
    typedef struct { Grad grad; Weights dw; } Snapshot;
    Snapshot *first=NULL;
    int exact=0, exact_groups=0;
    if (days) {
        variants[1]=band_config(day_modes[1]);
        init_chain(&variants[1]);
    } else if (compare_band) {
        variants[1].fuse_dy_split=true;
    } else if (compare_read) {
        variants[1].read_dy_source=true;
    } else if (compare_peak) {
        variants[1].reuse_dy_peak=true;
    } else if (compare_scale) {
        // One set of four ANE programs, identical bound surfaces and staged weights.
        variants[1].fuse_dy_scale=true;
    } else if (shared_dy) {
        double load=ms();
        variants[1].dy_layout=SharedDY16;
        variants[1].back=shared_h_plan(c.forward,DIM+2*HIDDEN,c.back.first->ioOut,c.dw2->ioIn);
        fprintf(stderr,"dyshared16_extra_setup_ms=%.6f\n",ms()-load);
    } else if (compare_dy) {
        variants[1].dy_layout=CopyDY16;
        variants[2].dy_layout=DualWriteDY16;
    } else if (compare_dx) {
        variants[1].activation_sum=DirectDX;
        variants[2].activation_sum=FirstGroupDX;
    } else if (compare_sum) {
        // All three share the same four ANE programs and output surfaces.
        variants[1].weight_sum=DirectSum;
        variants[2].weight_sum=FirstGroupSum;
        variants[1].product=variants[2].product=NULL;
    } else if (compare_gate) {
        double load=ms();
        if (split_output) {
            variants[1].dw2_layout=study==PackedGateStudy ? PackedGateDW2 : SplitGateDW2;
            init_activation_chain(&variants[1],&c);
        } else {
            variants[1].dw2_layout=SharedGateDW2;
            variants[1].dw2=compile_dw2(SharedGateDW2,c.forward->ioOut);
        }
        fprintf(stderr,"%s_extra_setup_ms=%.6f\n",labels[1],ms()-load);
    } else if (study==HStudy) {
        double load=ms();
        variants[1].back.h_layout=CopyH16;
        variants[2].back=shared_h_plan(c.forward,DIM+3*HIDDEN,c.back.first->ioOut,NULL);
        fprintf(stderr,"hshared16_extra_setup_ms=%.6f\n",ms()-load);
    } else if (study==DHStudy) {
        double load=ms();
        variants[1].dh_layout=CopyDH16;
        variants[2].dh_layout=SharedDH16;
        variants[2].dw13=compile_shared_dw13(c.back.first);
        fprintf(stderr,"shared16_extra_setup_ms=%.6f\n",ms()-load);
    } else if (study==DW2Study) {
        // Direct and gate16 only differ in how the same surface is filled.
        // The two variants share one program and the same output layout.
        double load=ms();
        variants[1].dw2_layout=DirectDW2;
        variants[2].dw2_layout=Gate16DW2;
        variants[1].dw2=variants[2].dw2=compile_dw2(DirectDW2,c.forward->ioOut);
        fprintf(stderr,"direct2_and_gate16_extra_setup_ms=%.6f\n",ms()-load);
    } else if (study==DW13Study) {
        for (int v=1; v<3; ++v) {
            double load=ms();
            variants[v].layout=v==1 ? StackedDW : DirectDW;
            variants[v].dw13=compile_dw13(variants[v].layout);
            fprintf(stderr,"%s extra_setup_ms=%.6f\n",labels[v],ms()-load);
        }
    }
    if (compare_dw) {
        first=malloc(sizeof(*first));
        require_ok(first!=NULL,"Snapshot allocation failed");
    }
    double setup=ms()-start;
    int compiled=days ? 8 : shared_dy ? 5 : compare_sum ? 4 : study==SplitGateStudy ? 7 : study==PackedGateStudy ? 6 :
                 direct ? 5 : compare_dw ? 6 : 4;
    require_ok(g_compile_count==compiled,"Unexpected setup count");
    int passed[3]={0}, count[3]={0};
    double totals[3]={0};
    if (compare_dw) {
        fprintf(stderr,"shared_and_%s_setup_ms=%.6f\n",labels[0],base_setup);
        if (days) printf("grad_setup_ms,");
        if (compare_band)
            printf("dy_split_input_ms,dy_fused_splits,dy_group_bytes,dy_group_scratch_bytes,");
        if (compare_read)
            printf("dy_initial_copy_ms,dy_remainder_copy_ms,dy_initial_copy_bytes,dy_remainder_copy_bytes,dy_splits,");
        if (compare_peak)
            printf("dy_peak_scans,dy_select_ms,dy_prep_input_ms,");
        if (compare_scale)
            printf("dy_scale_ms,dy_scale_input_ms,dy_scale_bytes,dy_fused_elements,");
        if (compare_dy)
            printf("dw2_input_ms,dy_converted,dy_copy_bytes,");
        if (compare_dx)
            printf("act_zero_ms,dx_stage_ms,dx_sum_ms,act_zero_bytes,dx_staged_bytes,dx_direct_elements,");
        if (compare_sum)
            printf("dw_zero_ms,dw_stage_ms,dw13_sum_ms,dw2_sum_ms,dw_scratch_bytes,dw_staged_bytes,dw_direct_elements,");
        if (compare_gate || compare_sum)
            printf("gate_copy_bytes,");
        if (shared_dh)
            printf("h_stage_ms,back_input_ms,back_ane_ms,h_converted,h_copy_bytes,");
        if (gate16)
            printf("dh_read_ms,dh_write_ms,dh_final_ms,dh_converted,dh_copy_bytes,");
        if (direct)
            printf("dw2_calls,dw2_ms,dw2_ane_ms,gate_ms,dw2_transposes,dw2_transpose_ms,");
        printf("dw13_calls,dw13_ms,dw13_ane_ms,");
    }
    puts("round,position,calls,forward_ms,forward_ane_ms,prep_ms,grad_ane_ms,io_other_ms,"
         "accumulate_ms,total_ms," STABILITY_COLUMNS);
    for (int pair=0; pair<Pairs; ++pair) {
        uint32_t seed=42+pair;
        generate(data,seed);
        for (int set=0; set<2; ++set) {
            const Weights *w=&data->weights[set];
            start=ms();
            stage_chain(c,w,&s->b);
            if (shared_dy) stage(variants[1].back,Fused,w);
            if (split_output || days) stage_chain(variants[1],w,&s->b);
            if (study==HStudy) stage(variants[2].back,Fused,w);
            stage_ms+=ms()-start;
            if (!pair && !set) {
                for (int j=0; j<Trials; ++j) if (trials[j].pattern==Mixed) {
                    make_trial(data,seed,trials[j],s);
                    start=ms();
                    for (int i=0; i<2; ++i) for (int k=0; k<nvariants; ++k) @autoreleasepool {
                        float factors[MaxPasses]={0};
                        int v=nvariants==2 ? (i+k)%2 : order[i][k];
                        StabilityTime ignored;
                        stability_ane(variants[v],data->rms,compare_dw ? Bands : caps[v],s,factors,&ignored);
                    }
                    warmup=ms()-start;
                }
            }
            for (int j=0; j<Trials; ++j) {
                Trial trial=trials[j];
                Support mask=make_trial(data,seed,trial,s);
                stability_reference(w,data->rms,s);
                for (int r=0; r<Rounds; ++r) {
                    // Balance the starting variant across inputs and weight sets.
                    int permutation=(r+j+2*pair+set)%Rounds;
                    int first_passes=0, first_splits=0;
                    float first_peaks[MaxPasses], first_factors[MaxPasses];
                    for (int k=0; k<nvariants; ++k) @autoreleasepool {
                        int v=nvariants==2 ? (permutation+k)%2 : order[permutation][k];
                        ScaleMode mode=compare_dw ? Bands : caps[v];
                        float factors[MaxPasses]={0};
                        StabilityTime t={0};
                        int passes=stability_ane(variants[v],data->rms,mode,s,factors,&t);
                        double other=t.total-t.forward-t.prep-t.grad_eval-t.accumulate;
                        require_ok(other>=0 && t.forward>=t.forward_eval && t.grad_eval>0,
                                   "Invalid timing breakdown");
                        require_ok(g_compile_count==compiled,"Unexpected recompilation");
                        if (compare_dw) {
                            // Compare the actual unscaled FP32 outputs outside the timed interval.
                            if (!k) {
                                memcpy(&first->grad,&s->out,sizeof(Grad));
                                memcpy(&first->dw,&s->b.sum,sizeof(Weights));
                            } else if (!memcmp(&first->grad,&s->out,sizeof(Grad)) &&
                                       !memcmp(&first->dw,&s->b.sum,sizeof(Weights))) {
                                ++exact;
                            }
                            // RoundTripH interleaves h1/h3 and dy. Aggregate all input
                            // work, and leave the unavailable dy-only timers empty.
                            if (days) printf("%.6f,",t.prep+t.back_input+t.dw2_input);
                            bool mixed=days && v==0;
                            if (mixed) printf(",%d,%zu,%zu,",t.fused_splits,t.dy_group_bytes,t.dy_group_scratch_bytes);
                            else if (compare_band)
                                printf("%.6f,%d,%zu,%zu,",t.split_input,t.fused_splits,
                                       t.dy_group_bytes,t.dy_group_scratch_bytes);
                            if (compare_read) {
                                if (!k) first_splits=t.dy_splits;
                                else require_ok(first_splits==t.dy_splits,"Direct dy changed the split count");
                                printf("%.6f,%.6f,%zu,%zu,%d,",t.dy_initial_copy,t.dy_remainder_copy,
                                       t.dy_initial_copy_bytes,t.dy_remainder_copy_bytes,t.dy_splits);
                            }
                            if (compare_peak) {
                                // Compare the actual FP32 values outside the timed interval.
                                if (!k) {
                                    first_passes=passes;
                                    memcpy(first_peaks,t.scale_peaks,sizeof(first_peaks));
                                    memcpy(first_factors,factors,sizeof(first_factors));
                                } else {
                                    require_ok(first_passes==passes &&
                                               !memcmp(first_peaks,t.scale_peaks,sizeof(first_peaks)) &&
                                               !memcmp(first_factors,factors,sizeof(first_factors)),
                                               "Group peak or scale mismatch");
                                    exact_groups+=passes;
                                }
                                if (mixed) printf("%d,%.6f,,",t.dy_peak_scans,t.dy_select);
                                else printf("%d,%.6f,%.6f,",t.dy_peak_scans,t.dy_select,t.dy_prep_input);
                            }
                            if (mixed) printf("%.6f,,%zu,%zu,",t.dy_scale,t.dy_scale_bytes,t.dy_fused_elements);
                            else if (compare_scale)
                                printf("%.6f,%.6f,%zu,%zu,",t.dy_scale,t.dy_scale_input,
                                       t.dy_scale_bytes,t.dy_fused_elements);
                            if (compare_dy)
                                printf("%.6f,%zu,%zu,",t.dw2_input,t.dy_converted,t.dy_copy_bytes);
                            if (compare_dx)
                                printf("%.6f,%.6f,%.6f,%zu,%zu,%zu,",t.act_zero,t.dx_stage,t.dx_sum,
                                       t.act_zero_bytes,t.dx_staged_bytes,t.dx_direct_elements);
                            if (compare_sum)
                                printf("%.6f,%.6f,%.6f,%.6f,%zu,%zu,%zu,",t.dw_zero,t.dw_stage,
                                       t.dw13_sum,t.dw2_sum,t.dw_scratch_bytes,t.dw_staged_bytes,t.dw_direct_elements);
                            if (compare_gate || compare_sum)
                                printf("%zu,",t.gate_copy_bytes);
                            if (shared_dh)
                                printf("%.6f,%.6f,%.6f,%zu,%zu,",t.h_stage,t.back_input,t.back_eval,
                                       t.h_converted,t.h_copy_bytes);
                            if (gate16)
                                printf("%.6f,%.6f,%.6f,%zu,%zu,",t.dh_read,t.dh_write,t.dh_final,
                                       t.dh_converted,t.dh_copy_bytes);
                            if (direct)
                                printf("%d,%.6f,%.6f,%.6f,%d,%.6f,",t.dw2_calls,t.dw2,t.dw2_eval,
                                       t.gate,t.transposes,t.transpose);
                            printf("%d,%.6f,%.6f,",t.dw13_calls,t.dw13,t.dw13_eval);
                        }
                        printf("%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,",
                               r+1,k+1,t.calls,t.forward,t.forward_eval,t.prep,t.grad_eval,
                               other,t.accumulate,t.total);
                        printf("%s,%u,%c,%s,%d",labels[v],seed,'A'+set,trial.name,passes);
                        for (int p=0; p<MaxPasses; ++p) printf(",%.9g",factors[p]);
                        passed[v]+=stability_check(trial,&mask,s);
                        ++count[v];
                        totals[v]+=t.total;
                    }
                }
            }
            require_ok(fflush(stdout)==0,"Result write failed");
            fprintf(stderr,"seed=%u set=%c measured=%d\n",seed,'A'+set,
                    count[0]*nvariants);
        }
    }
    start=ms();
    if (days) {
        release_chain(variants[1]);
    } else if (shared_dy) {
        free_kern(variants[1].back.first);
    } else if (study==HStudy) {
        free_kern(variants[2].back.first);
    } else if (study==DHStudy) {
        free_kern(variants[2].dw13);
    } else if (split_output) {
        release_activation_chain(variants[1],&c);
    } else if (study==DW2Study || compare_gate) {
        free_kern(variants[1].dw2);
    } else if (study==DW13Study) {
        free_kern(variants[1].dw13);
        free_kern(variants[2].dw13);
    }
    release_chain(c);
    double release=ms()-start;
    free(first); free(s->part); free(s); free(data);
    fprintf(stderr,"compiles=%d setup_ms=%.6f stage_ms=%.6f release_ms=%.6f warmup_ms=%.6f"
                   " program_ms=%.6f\n",g_compile_count,setup,stage_ms,release,warmup,ms()-process_start);
    for (int m=0; m<nvariants; ++m)
        fprintf(stderr,"%s passed=%d samples=%d total_ms=%.6f\n",
                labels[m],passed[m],count[m],totals[m]);
    if (compare_dw) {
        int comparisons=count[0]*(nvariants-1);
        if (compare_peak) fprintf(stderr,"bitwise_equal_peaks_and_scales=%d\n",exact_groups);
        fprintf(stderr,"bitwise_equal=%d comparisons=%d\n",exact,comparisons);
        if (gate16 && exact!=comparisons) return EXIT_FAILURE;
        for (int v=0; v<nvariants; ++v)
            if (passed[v]!=Rounds*Trials*2*Pairs) return EXIT_FAILURE;
        return EXIT_SUCCESS;
    }
    // The lower caps are accuracy controls. The four-group policy must pass.
    return passed[2]==Rounds*Trials*2*Pairs ? EXIT_SUCCESS : EXIT_FAILURE;
}
