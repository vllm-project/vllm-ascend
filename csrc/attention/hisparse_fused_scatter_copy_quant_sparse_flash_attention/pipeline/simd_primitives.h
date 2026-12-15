// Ascend C primitives derived from the DSL 0.8.4 reference.
#pragma once
#include "c_api_compat.h"
namespace copy_sfa_pipeline { namespace simd {
__simd_vf__ inline void DequantFirst16(__ubuf__ float* buf76, __ubuf__ uint8_t* buf77, __ubuf__ bfloat16_t* buf78, __ubuf__ bfloat16_t* buf79)
{
    vector_bool vmask;
    uint32_t rem81 = 64;
    vector_bool mask80 = asc_update_mask_b32(rem81);
    uint32_t rem83 = 128;
    vector_bool mask82 = asc_update_mask_b16(rem83);
    uint32_t rem85 = 64;
    vector_bool mask84 = asc_update_mask_b16(rem85);
    uint32_t rem87 = 256;
    vector_bool mask86 = asc_update_mask_b8(rem87);
    for (int32_t i88 = 0; i88 < 16; i88 = (int32_t)((uint32_t)i88 + (uint32_t)1)) {
        int32_t t89 = i88 * 168;
        int32_t t90 = t89 + 160;
        int32_t t91 = t90;
        vector_float v92;
asc_loadalign_brc(v92, buf76 + t91);
        int32_t t93 = i88 * 672;
        int32_t t94 = t93;
        vector_uint16_t v95;
        asc_loadalign_unpack(*( vector_uint8_t*)&v95, (__ubuf__ uint8_t*) (buf77 + t94));
        vector_fp8_e4m3fn_t &r96 = (vector_fp8_e4m3fn_t &)v95;
        vector_float v97;
        asc_e4m32float(v97, *(vector_fp8_e4m3fn_t*)&r96, mask86
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v98;
        asc_e4m32float_v3(v98, r96, mask86);
        vector_float v99;
        asc_mul(v99, v97, v92, mask80);
        vector_float v100;
        asc_mul(v100, v98, v92, mask80);
        vector_bfloat16_t v101;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v101, v99, mask80);
        vector_bfloat16_t v102;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v102, v100, mask80);
        vector_bfloat16_t v103;
        asc_add(v103, v101, v102, mask82);
        int32_t t104 = i88 * 16;
        int32_t t105 = t104;
        asc_storealign(buf78 + t105, v103, (uint16_t)17, (uint16_t)0, mask82);
        int32_t t106 = t89 + 161;
        int32_t t107 = t106;
        vector_float v108;
asc_loadalign_brc(v108, buf76 + t107);
        int32_t t109 = t93 + 128;
        int32_t t110 = t109;
        vector_uint16_t v111;
        asc_loadalign_unpack(*( vector_uint8_t*)&v111, (__ubuf__ uint8_t*) (buf77 + t110));
        vector_fp8_e4m3fn_t &r112 = (vector_fp8_e4m3fn_t &)v111;
        vector_float v113;
        asc_e4m32float(v113, *(vector_fp8_e4m3fn_t*)&r112, mask86
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v114;
        asc_e4m32float_v3(v114, r112, mask86);
        vector_float v115;
        asc_mul(v115, v113, v108, mask80);
        vector_float v116;
        asc_mul(v116, v114, v108, mask80);
        vector_bfloat16_t v117;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v117, v115, mask80);
        vector_bfloat16_t v118;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v118, v116, mask80);
        vector_bfloat16_t v119;
        asc_add(v119, v117, v118, mask82);
        int32_t t120 = t104 + 2176;
        int32_t t121 = t120;
        asc_storealign(buf78 + t121, v119, (uint16_t)17, (uint16_t)0, mask82);
        int32_t t122 = t89 + 162;
        int32_t t123 = t122;
        vector_float v124;
asc_loadalign_brc(v124, buf76 + t123);
        int32_t t125 = t93 + 256;
        int32_t t126 = t125;
        vector_uint16_t v127;
        asc_loadalign_unpack(*( vector_uint8_t*)&v127, (__ubuf__ uint8_t*) (buf77 + t126));
        vector_fp8_e4m3fn_t &r128 = (vector_fp8_e4m3fn_t &)v127;
        vector_float v129;
        asc_e4m32float(v129, *(vector_fp8_e4m3fn_t*)&r128, mask86
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v130;
        asc_e4m32float_v3(v130, r128, mask86);
        vector_float v131;
        asc_mul(v131, v129, v124, mask80);
        vector_float v132;
        asc_mul(v132, v130, v124, mask80);
        vector_bfloat16_t v133;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v133, v131, mask80);
        vector_bfloat16_t v134;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v134, v132, mask80);
        vector_bfloat16_t v135;
        asc_add(v135, v133, v134, mask82);
        int32_t t136 = t104 + 4352;
        int32_t t137 = t136;
        asc_storealign(buf78 + t137, v135, (uint16_t)17, (uint16_t)0, mask82);
        int32_t t138 = t89 + 163;
        int32_t t139 = t138;
        vector_float v140;
asc_loadalign_brc(v140, buf76 + t139);
        int32_t t141 = t93 + 384;
        int32_t t142 = t141;
        vector_uint16_t v143;
        asc_loadalign_unpack(*( vector_uint8_t*)&v143, (__ubuf__ uint8_t*) (buf77 + t142));
        vector_fp8_e4m3fn_t &r144 = (vector_fp8_e4m3fn_t &)v143;
        vector_float v145;
        asc_e4m32float(v145, *(vector_fp8_e4m3fn_t*)&r144, mask86
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v146;
        asc_e4m32float_v3(v146, r144, mask86);
        vector_float v147;
        asc_mul(v147, v145, v140, mask80);
        vector_float v148;
        asc_mul(v148, v146, v140, mask80);
        vector_bfloat16_t v149;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v149, v147, mask80);
        vector_bfloat16_t v150;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v150, v148, mask80);
        vector_bfloat16_t v151;
        asc_add(v151, v149, v150, mask82);
        int32_t t152 = t104 + 6528;
        int32_t t153 = t152;
        asc_storealign(buf78 + t153, v151, (uint16_t)17, (uint16_t)0, mask82);
        int32_t t154 = i88 * 336;
        int32_t t155 = t154 + 256;
        int32_t t156 = t155;
        vector_bfloat16_t v157;
        asc_loadalign(v157, buf79 + t156, (uint16_t)1, (uint16_t)0, mask84);
        int32_t t158 = t104 + 8704;
        int32_t t159 = t158;
        asc_storealign(buf78 + t159, v157, (uint16_t)17, (uint16_t)0, mask84);
    }
}

__simd_vf__ inline void DequantSecond16(__ubuf__ float* buf160, __ubuf__ uint8_t* buf161, __ubuf__ bfloat16_t* buf162, __ubuf__ bfloat16_t* buf163)
{
    vector_bool vmask;
    uint32_t rem165 = 64;
    vector_bool mask164 = asc_update_mask_b32(rem165);
    uint32_t rem167 = 128;
    vector_bool mask166 = asc_update_mask_b16(rem167);
    uint32_t rem169 = 64;
    vector_bool mask168 = asc_update_mask_b16(rem169);
    uint32_t rem171 = 256;
    vector_bool mask170 = asc_update_mask_b8(rem171);
    for (int32_t i172 = 0; i172 < 16; i172 = (int32_t)((uint32_t)i172 + (uint32_t)1)) {
        int32_t t173 = i172 * 168;
        int32_t t174 = t173 + 160;
        int32_t t175 = t174;
        int32_t t176 = (int32_t)((uint32_t)t175 + (uint32_t)2688);
        vector_float v177;
asc_loadalign_brc(v177, buf160 + t176);
        int32_t t178 = i172 * 672;
        int32_t t179 = t178;
        int32_t t180 = (int32_t)((uint32_t)t179 + (uint32_t)10752);
        vector_uint16_t v181;
        asc_loadalign_unpack(*( vector_uint8_t*)&v181, (__ubuf__ uint8_t*) (buf161 + t180));
        vector_fp8_e4m3fn_t &r182 = (vector_fp8_e4m3fn_t &)v181;
        vector_float v183;
        asc_e4m32float(v183, *(vector_fp8_e4m3fn_t*)&r182, mask170
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v184;
        asc_e4m32float_v3(v184, r182, mask170);
        vector_float v185;
        asc_mul(v185, v183, v177, mask164);
        vector_float v186;
        asc_mul(v186, v184, v177, mask164);
        vector_bfloat16_t v187;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v187, v185, mask164);
        vector_bfloat16_t v188;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v188, v186, mask164);
        vector_bfloat16_t v189;
        asc_add(v189, v187, v188, mask166);
        int32_t t190 = i172 * 16;
        int32_t t191 = t190;
        asc_storealign(buf162 + t191, v189, (uint16_t)17, (uint16_t)0, mask166);
        int32_t t192 = t173 + 161;
        int32_t t193 = t192;
        int32_t t194 = (int32_t)((uint32_t)t193 + (uint32_t)2688);
        vector_float v195;
asc_loadalign_brc(v195, buf160 + t194);
        int32_t t196 = t178 + 128;
        int32_t t197 = t196;
        int32_t t198 = (int32_t)((uint32_t)t197 + (uint32_t)10752);
        vector_uint16_t v199;
        asc_loadalign_unpack(*( vector_uint8_t*)&v199, (__ubuf__ uint8_t*) (buf161 + t198));
        vector_fp8_e4m3fn_t &r200 = (vector_fp8_e4m3fn_t &)v199;
        vector_float v201;
        asc_e4m32float(v201, *(vector_fp8_e4m3fn_t*)&r200, mask170
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v202;
        asc_e4m32float_v3(v202, r200, mask170);
        vector_float v203;
        asc_mul(v203, v201, v195, mask164);
        vector_float v204;
        asc_mul(v204, v202, v195, mask164);
        vector_bfloat16_t v205;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v205, v203, mask164);
        vector_bfloat16_t v206;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v206, v204, mask164);
        vector_bfloat16_t v207;
        asc_add(v207, v205, v206, mask166);
        int32_t t208 = t190 + 2176;
        int32_t t209 = t208;
        asc_storealign(buf162 + t209, v207, (uint16_t)17, (uint16_t)0, mask166);
        int32_t t210 = t173 + 162;
        int32_t t211 = t210;
        int32_t t212 = (int32_t)((uint32_t)t211 + (uint32_t)2688);
        vector_float v213;
asc_loadalign_brc(v213, buf160 + t212);
        int32_t t214 = t178 + 256;
        int32_t t215 = t214;
        int32_t t216 = (int32_t)((uint32_t)t215 + (uint32_t)10752);
        vector_uint16_t v217;
        asc_loadalign_unpack(*( vector_uint8_t*)&v217, (__ubuf__ uint8_t*) (buf161 + t216));
        vector_fp8_e4m3fn_t &r218 = (vector_fp8_e4m3fn_t &)v217;
        vector_float v219;
        asc_e4m32float(v219, *(vector_fp8_e4m3fn_t*)&r218, mask170
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v220;
        asc_e4m32float_v3(v220, r218, mask170);
        vector_float v221;
        asc_mul(v221, v219, v213, mask164);
        vector_float v222;
        asc_mul(v222, v220, v213, mask164);
        vector_bfloat16_t v223;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v223, v221, mask164);
        vector_bfloat16_t v224;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v224, v222, mask164);
        vector_bfloat16_t v225;
        asc_add(v225, v223, v224, mask166);
        int32_t t226 = t190 + 4352;
        int32_t t227 = t226;
        asc_storealign(buf162 + t227, v225, (uint16_t)17, (uint16_t)0, mask166);
        int32_t t228 = t173 + 163;
        int32_t t229 = t228;
        int32_t t230 = (int32_t)((uint32_t)t229 + (uint32_t)2688);
        vector_float v231;
asc_loadalign_brc(v231, buf160 + t230);
        int32_t t232 = t178 + 384;
        int32_t t233 = t232;
        int32_t t234 = (int32_t)((uint32_t)t233 + (uint32_t)10752);
        vector_uint16_t v235;
        asc_loadalign_unpack(*( vector_uint8_t*)&v235, (__ubuf__ uint8_t*) (buf161 + t234));
        vector_fp8_e4m3fn_t &r236 = (vector_fp8_e4m3fn_t &)v235;
        vector_float v237;
        asc_e4m32float(v237, *(vector_fp8_e4m3fn_t*)&r236, mask170
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
, ASC_DISPERSE_FIRST_QUARTER
#endif
);
        vector_float v238;
        asc_e4m32float_v3(v238, r236, mask170);
        vector_float v239;
        asc_mul(v239, v237, v231, mask164);
        vector_float v240;
        asc_mul(v240, v238, v231, mask164);
        vector_bfloat16_t v241;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v241, v239, mask164);
        vector_bfloat16_t v242;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v242, v240, mask164);
        vector_bfloat16_t v243;
        asc_add(v243, v241, v242, mask166);
        int32_t t244 = t190 + 6528;
        int32_t t245 = t244;
        asc_storealign(buf162 + t245, v243, (uint16_t)17, (uint16_t)0, mask166);
        int32_t t246 = i172 * 336;
        int32_t t247 = t246 + 256;
        int32_t t248 = t247;
        int32_t t249 = (int32_t)((uint32_t)t248 + (uint32_t)5376);
        vector_bfloat16_t v250;
        asc_loadalign(v250, buf163 + t249, (uint16_t)1, (uint16_t)0, mask168);
        int32_t t251 = t190 + 8704;
        int32_t t252 = t251;
        asc_storealign(buf162 + t252, v250, (uint16_t)17, (uint16_t)0, mask168);
    }
}

__simd_vf__ inline void SoftmaxFirst(__ubuf__ float* buf253, __ubuf__ float* buf254, __ubuf__ float* buf255, float arg256, __ubuf__ bfloat16_t* buf257)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf253;
    vector_store_unalign _sua_buf255;
    float c258 = -3.40282347E+38f;
    vector_bool mask259 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask260 = asc_create_mask_b16(PAT_ALL);
    uint32_t rem262 = 64;
    vector_bool mask261 = asc_update_mask_b32(rem262);
    uint32_t rem264 = 2;
    vector_bool mask263 = asc_update_mask_b32(rem264);
    cannbotdsl_92::cannbotdsl_squeeze_store_init();
    #pragma unroll 1
    for (int32_t i265 = 0; i265 < 32; i265 = (int32_t)((uint32_t)i265 + (uint32_t)1)) {
        int32_t t266 = i265 * 128;
        int32_t t267 = t266;
        vector_float v268;
        vector_float v269;
        asc_loadalign_deintlv(v268, v269, (__ubuf__ float*)(buf254 + t267));
        vector_float v270;
        asc_reduce_max(v270, v268, mask259);
        vector_float v271;
        asc_reduce_max(v271, v269, mask259);
        vector_float v272;
        asc_max(v272, v270, v271, mask259);
        vector_float v273;
        asc_duplicate(v273, v272, mask259);
        vector_float v274;
        asc_duplicate_scalar(v274, c258);
        vector_float v275;
        asc_max(v275, v273, v274, mask259);
        vector_float v276;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf253 + 0, v276, _sua_buf253, v275, mask263);
    }
    for (int32_t i277 = 0; i277 < 1; i277 = (int32_t)((uint32_t)i277 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf253 + 0, _sua_buf253);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i278 = 0; i278 < 1; i278 = (int32_t)((uint32_t)i278 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_init();
    }
    #pragma unroll 1
    for (int32_t i279 = 0; i279 < 32; i279 = (int32_t)((uint32_t)i279 + (uint32_t)1)) {
        int32_t t280 = i279 * 128;
        int32_t t281 = t280;
        vector_float v282;
        vector_float v283;
        asc_loadalign_deintlv(v282, v283, (__ubuf__ float*)(buf254 + t281));
        int32_t t284 = i279 * 2;
        int32_t t285 = t284;
        vector_float v286;
asc_loadalign_brc(v286, buf253 + t285);
        vector_float v287;
        asc_mul_scalar(v287, v286, arg256, mask259);
        vector_float v288;
        asc_mul_scalar(v288, v282, arg256, mask259);
        vector_float v289;
        asc_exp_sub(v289, v288, v287, mask259);
        vector_float v290;
        asc_mul_scalar(v290, v283, arg256, mask259);
        vector_float v291;
        asc_exp_sub(v291, v290, v287, mask259);
        vector_float v292;
        asc_reduce_sum(v292, v289, mask259);
        vector_float v293;
        asc_reduce_sum(v293, v291, mask259);
        vector_float v294;
        asc_add(v294, v292, v293, mask259);
        vector_float v295;
        asc_duplicate(v295, v294, mask259);
        vector_float v296;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf255 + 0, v296, _sua_buf255, v295, mask263);
        vector_bfloat16_t v297;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v297, v289, mask259);
        vector_bfloat16_t v298;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v298, v291, mask259);
        vector_bfloat16_t v299;
        asc_add(v299, v297, v298, mask260);
        int32_t t300 = i279 * 16;
        int32_t t301 = t300;
        asc_storealign(buf257 + t301, v299, (uint16_t)33, (uint16_t)0, mask260);
    }
    for (int32_t i302 = 0; i302 < 1; i302 = (int32_t)((uint32_t)i302 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf255 + 0, _sua_buf255);
    }
}

__simd_vf__ inline void SoftmaxNext(__ubuf__ float* buf303, __ubuf__ float* buf304, float arg305, __ubuf__ float* buf306, __ubuf__ float* buf307, __ubuf__ bfloat16_t* buf308)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf303;
    vector_store_unalign _sua_buf304;
    vector_bool mask309 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask310 = asc_create_mask_b16(PAT_ALL);
    uint32_t rem312 = 64;
    vector_bool mask311 = asc_update_mask_b32(rem312);
    uint32_t rem314 = 2;
    vector_bool mask313 = asc_update_mask_b32(rem314);
    vector_float v315;
    asc_loadalign(v315, buf303 + 0);
    asc_mem_bar(VLD_VST);
    vector_float v316;
    asc_loadalign(v316, buf304 + 0);
    vector_float v317;
    asc_mul_scalar(v317, v315, arg305, mask311);
    cannbotdsl_92::cannbotdsl_squeeze_store_init();
    #pragma unroll 1
    for (int32_t i318 = 0; i318 < 32; i318 = (int32_t)((uint32_t)i318 + (uint32_t)1)) {
        int32_t t319 = i318 * 128;
        int32_t t320 = t319;
        vector_float v321;
        vector_float v322;
        asc_loadalign_deintlv(v321, v322, (__ubuf__ float*)(buf306 + t320));
        vector_float v323;
        asc_reduce_max(v323, v321, mask309);
        vector_float v324;
        asc_reduce_max(v324, v322, mask309);
        vector_float v325;
        asc_max(v325, v323, v324, mask309);
        vector_float v326;
        asc_duplicate(v326, v325, mask309);
        int32_t t327 = i318 * 2;
        int32_t t328 = t327;
        vector_float v329;
asc_loadalign_brc(v329, buf303 + t328);
        vector_float v330;
        asc_max(v330, v326, v329, mask309);
        vector_float v331;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf303 + 0, v331, _sua_buf303, v330, mask313);
    }
    for (int32_t i332 = 0; i332 < 1; i332 = (int32_t)((uint32_t)i332 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf303 + 0, _sua_buf303);
    }
    asc_mem_bar(VST_VLD);
    vector_float v333;
    asc_loadalign(v333, buf303 + 0);
    vector_float v334;
    asc_mul_scalar(v334, v333, arg305, mask311);
    vector_float v335;
    asc_exp_sub(v335, v317, v334, mask311);
    asc_storealign(buf307 + 0, v335, mask311);
    cannbotdsl_92::cannbotdsl_squeeze_store_init();
    #pragma unroll 1
    for (int32_t i336 = 0; i336 < 32; i336 = (int32_t)((uint32_t)i336 + (uint32_t)1)) {
        int32_t t337 = i336 * 128;
        int32_t t338 = t337;
        vector_float v339;
        vector_float v340;
        asc_loadalign_deintlv(v339, v340, (__ubuf__ float*)(buf306 + t338));
        int32_t t341 = i336 * 2;
        int32_t t342 = t341;
        vector_float v343;
asc_loadalign_brc(v343, buf303 + t342);
        vector_float v344;
        asc_mul_scalar(v344, v343, arg305, mask309);
        vector_float v345;
        asc_mul_scalar(v345, v339, arg305, mask309);
        vector_float v346;
        asc_exp_sub(v346, v345, v344, mask309);
        vector_float v347;
        asc_mul_scalar(v347, v340, arg305, mask309);
        vector_float v348;
        asc_exp_sub(v348, v347, v344, mask309);
        vector_float v349;
        asc_reduce_sum(v349, v346, mask309);
        vector_float v350;
        asc_reduce_sum(v350, v348, mask309);
        vector_float v351;
        asc_add(v351, v349, v350, mask309);
        vector_float v352;
        asc_duplicate(v352, v351, mask309);
        vector_float v353;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf304 + 0, v353, _sua_buf304, v352, mask313);
        vector_bfloat16_t v354;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v354, v346, mask309);
        vector_bfloat16_t v355;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v355, v348, mask309);
        vector_bfloat16_t v356;
        asc_add(v356, v354, v355, mask310);
        int32_t t357 = i336 * 16;
        int32_t t358 = t357;
        asc_storealign(buf308 + t358, v356, (uint16_t)33, (uint16_t)0, mask310);
    }
    for (int32_t i359 = 0; i359 < 1; i359 = (int32_t)((uint32_t)i359 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf304 + 0, _sua_buf304);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i360 = 0; i360 < 1; i360 = (int32_t)((uint32_t)i360 + (uint32_t)1)) {
        vector_float v361;
        asc_loadalign(v361, buf304 + 0);
        asc_madd(v316, v335, v361, mask311);
        asc_storealign(buf304 + 0, v316, mask311);
    }
}

__simd_vf__ inline void SoftmaxFirstMasked(int32_t arg362, __ubuf__ float* buf363, __ubuf__ float* buf364, __ubuf__ float* buf365, float arg366, __ubuf__ bfloat16_t* buf367)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf363;
    vector_store_unalign _sua_buf365;
    float c368 = -3.40282347E+38f;
    vector_bool mask369 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask370 = asc_create_mask_b16(PAT_ALL);
    uint32_t rem372 = 64;
    vector_bool mask371 = asc_update_mask_b32(rem372);
    uint32_t rem374 = 2;
    vector_bool mask373 = asc_update_mask_b32(rem374);
    vector_uint32_t v375;
    asc_duplicate_scalar(v375, -8388608);
    vector_float &r376 = (vector_float &)v375;
    vector_int32_t v377;
    asc_arange(v377, 0);
    vector_int32_t v378;
    asc_mul_scalar(v378, v377, 2, mask369);
    vector_int32_t v379;
    asc_add_scalar(v379, v378, 1, mask369);
    vector_bool m380;
    asc_ge_scalar(m380, v378, arg362, mask369);
    vector_bool m381;
    asc_ge_scalar(m381, v379, arg362, mask369);
    cannbotdsl_92::cannbotdsl_squeeze_store_init();
    #pragma unroll 1
    for (int32_t i382 = 0; i382 < 32; i382 = (int32_t)((uint32_t)i382 + (uint32_t)1)) {
        int32_t t383 = i382 * 128;
        int32_t t384 = t383;
        vector_float v385;
        vector_float v386;
        asc_loadalign_deintlv(v385, v386, (__ubuf__ float*)(buf364 + t384));
        vector_float v387;
        asc_select(v387, r376, v385, m380);
        vector_float v388;
        asc_select(v388, r376, v386, m381);
        vector_float v389;
        asc_reduce_max(v389, v387, mask369);
        vector_float v390;
        asc_reduce_max(v390, v388, mask369);
        vector_float v391;
        asc_max(v391, v389, v390, mask369);
        vector_float v392;
        asc_duplicate(v392, v391, mask369);
        vector_float v393;
        asc_duplicate_scalar(v393, c368);
        vector_float v394;
        asc_max(v394, v392, v393, mask369);
        vector_float v395;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf363 + 0, v395, _sua_buf363, v394, mask373);
    }
    for (int32_t i396 = 0; i396 < 1; i396 = (int32_t)((uint32_t)i396 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf363 + 0, _sua_buf363);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i397 = 0; i397 < 1; i397 = (int32_t)((uint32_t)i397 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_init();
    }
    #pragma unroll 1
    for (int32_t i398 = 0; i398 < 32; i398 = (int32_t)((uint32_t)i398 + (uint32_t)1)) {
        int32_t t399 = i398 * 128;
        int32_t t400 = t399;
        vector_float v401;
        vector_float v402;
        asc_loadalign_deintlv(v401, v402, (__ubuf__ float*)(buf364 + t400));
        vector_float v403;
        asc_select(v403, r376, v401, m380);
        vector_float v404;
        asc_select(v404, r376, v402, m381);
        int32_t t405 = i398 * 2;
        int32_t t406 = t405;
        vector_float v407;
asc_loadalign_brc(v407, buf363 + t406);
        vector_float v408;
        asc_mul_scalar(v408, v407, arg366, mask369);
        vector_float v409;
        asc_mul_scalar(v409, v403, arg366, mask369);
        vector_float v410;
        asc_exp_sub(v410, v409, v408, mask369);
        vector_float v411;
        asc_mul_scalar(v411, v404, arg366, mask369);
        vector_float v412;
        asc_exp_sub(v412, v411, v408, mask369);
        vector_float v413;
        asc_reduce_sum(v413, v410, mask369);
        vector_float v414;
        asc_reduce_sum(v414, v412, mask369);
        vector_float v415;
        asc_add(v415, v413, v414, mask369);
        vector_float v416;
        asc_duplicate(v416, v415, mask369);
        vector_float v417;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf365 + 0, v417, _sua_buf365, v416, mask373);
        vector_bfloat16_t v418;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v418, v410, mask369);
        vector_bfloat16_t v419;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v419, v412, mask369);
        vector_bfloat16_t v420;
        asc_add(v420, v418, v419, mask370);
        int32_t t421 = i398 * 16;
        int32_t t422 = t421;
        asc_storealign(buf367 + t422, v420, (uint16_t)33, (uint16_t)0, mask370);
    }
    for (int32_t i423 = 0; i423 < 1; i423 = (int32_t)((uint32_t)i423 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf365 + 0, _sua_buf365);
    }
}

__simd_vf__ inline void SoftmaxNextMasked(__ubuf__ float* buf424, __ubuf__ float* buf425, float arg426, int32_t arg427, __ubuf__ float* buf428, __ubuf__ float* buf429, __ubuf__ bfloat16_t* buf430)
{
    vector_bool vmask;
    vector_store_unalign _sua_buf424;
    vector_store_unalign _sua_buf425;
    vector_bool mask431 = asc_create_mask_b32(PAT_ALL);
    vector_bool mask432 = asc_create_mask_b16(PAT_ALL);
    uint32_t rem434 = 64;
    vector_bool mask433 = asc_update_mask_b32(rem434);
    uint32_t rem436 = 2;
    vector_bool mask435 = asc_update_mask_b32(rem436);
    vector_float v437;
    asc_loadalign(v437, buf424 + 0);
    asc_mem_bar(VLD_VST);
    vector_float v438;
    asc_loadalign(v438, buf425 + 0);
    vector_float v439;
    asc_mul_scalar(v439, v437, arg426, mask433);
    vector_uint32_t v440;
    asc_duplicate_scalar(v440, -8388608);
    vector_float &r441 = (vector_float &)v440;
    vector_int32_t v442;
    asc_arange(v442, 0);
    vector_int32_t v443;
    asc_mul_scalar(v443, v442, 2, mask431);
    vector_int32_t v444;
    asc_add_scalar(v444, v443, 1, mask431);
    vector_bool m445;
    asc_ge_scalar(m445, v443, arg427, mask431);
    vector_bool m446;
    asc_ge_scalar(m446, v444, arg427, mask431);
    cannbotdsl_92::cannbotdsl_squeeze_store_init();
    #pragma unroll 1
    for (int32_t i447 = 0; i447 < 32; i447 = (int32_t)((uint32_t)i447 + (uint32_t)1)) {
        int32_t t448 = i447 * 128;
        int32_t t449 = t448;
        vector_float v450;
        vector_float v451;
        asc_loadalign_deintlv(v450, v451, (__ubuf__ float*)(buf428 + t449));
        vector_float v452;
        asc_select(v452, r441, v450, m445);
        vector_float v453;
        asc_select(v453, r441, v451, m446);
        vector_float v454;
        asc_reduce_max(v454, v452, mask431);
        vector_float v455;
        asc_reduce_max(v455, v453, mask431);
        vector_float v456;
        asc_max(v456, v454, v455, mask431);
        vector_float v457;
        asc_duplicate(v457, v456, mask431);
        int32_t t458 = i447 * 2;
        int32_t t459 = t458;
        vector_float v460;
asc_loadalign_brc(v460, buf424 + t459);
        vector_float v461;
        asc_max(v461, v457, v460, mask431);
        vector_float v462;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf424 + 0, v462, _sua_buf424, v461, mask435);
    }
    for (int32_t i463 = 0; i463 < 1; i463 = (int32_t)((uint32_t)i463 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf424 + 0, _sua_buf424);
    }
    asc_mem_bar(VST_VLD);
    vector_float v464;
    asc_loadalign(v464, buf424 + 0);
    vector_float v465;
    asc_mul_scalar(v465, v464, arg426, mask433);
    vector_float v466;
    asc_exp_sub(v466, v439, v465, mask433);
    asc_storealign(buf429 + 0, v466, mask433);
    cannbotdsl_92::cannbotdsl_squeeze_store_init();
    #pragma unroll 1
    for (int32_t i467 = 0; i467 < 32; i467 = (int32_t)((uint32_t)i467 + (uint32_t)1)) {
        int32_t t468 = i467 * 128;
        int32_t t469 = t468;
        vector_float v470;
        vector_float v471;
        asc_loadalign_deintlv(v470, v471, (__ubuf__ float*)(buf428 + t469));
        vector_float v472;
        asc_select(v472, r441, v470, m445);
        vector_float v473;
        asc_select(v473, r441, v471, m446);
        int32_t t474 = i467 * 2;
        int32_t t475 = t474;
        vector_float v476;
asc_loadalign_brc(v476, buf424 + t475);
        vector_float v477;
        asc_mul_scalar(v477, v476, arg426, mask431);
        vector_float v478;
        asc_mul_scalar(v478, v472, arg426, mask431);
        vector_float v479;
        asc_exp_sub(v479, v478, v477, mask431);
        vector_float v480;
        asc_mul_scalar(v480, v473, arg426, mask431);
        vector_float v481;
        asc_exp_sub(v481, v480, v477, mask431);
        vector_float v482;
        asc_reduce_sum(v482, v479, mask431);
        vector_float v483;
        asc_reduce_sum(v483, v481, mask431);
        vector_float v484;
        asc_add(v484, v482, v483, mask431);
        vector_float v485;
        asc_duplicate(v485, v484, mask431);
        vector_float v486;
        cannbotdsl_92::cannbotdsl_squeeze_store(buf425 + 0, v486, _sua_buf425, v485, mask435);
        vector_bfloat16_t v487;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v487, v479, mask431);
        vector_bfloat16_t v488;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<true>(v488, v481, mask431);
        vector_bfloat16_t v489;
        asc_add(v489, v487, v488, mask432);
        int32_t t490 = i467 * 16;
        int32_t t491 = t490;
        asc_storealign(buf430 + t491, v489, (uint16_t)33, (uint16_t)0, mask432);
    }
    for (int32_t i492 = 0; i492 < 1; i492 = (int32_t)((uint32_t)i492 + (uint32_t)1)) {
        cannbotdsl_92::cannbotdsl_squeeze_store_finalize(buf425 + 0, _sua_buf425);
    }
    asc_mem_bar(VST_VLD);
    for (int32_t i493 = 0; i493 < 1; i493 = (int32_t)((uint32_t)i493 + (uint32_t)1)) {
        vector_float v494;
        asc_loadalign(v494, buf425 + 0);
        asc_madd(v438, v466, v494, mask433);
        asc_storealign(buf425 + 0, v438, mask433);
    }
}

__simd_vf__ inline void FinalizeStatistics(__ubuf__ float* buf495, __ubuf__ float* buf496, float arg497)
{
    vector_bool vmask;
    for (int32_t i498 = 0; i498 < 1; i498 = (int32_t)((uint32_t)i498 + (uint32_t)1)) {
        uint32_t rem500 = 32;
        vector_bool mask499 = asc_update_mask_b32(rem500);
        vector_float v501;
        asc_loadalign(v501, buf495 + 0);
        vector_float v502;
        asc_loadalign(v502, buf496 + 0);
        vector_float v503;
        vector_float v504;
        asc_deintlv(v503, v504, v501, v501);
        vector_float v505;
        vector_float v506;
        asc_deintlv(v505, v506, v502, v502);
        vector_float v507;
        asc_mul_scalar(v507, v503, arg497, mask499);
        asc_storealign(buf495 + 0, v507, mask499);
        asc_storealign(buf496 + 0, v505, mask499);
    }
}

__simd_vf__ inline void TouchAccumulator(__ubuf__ float* buf685)
{
    vector_bool vmask;
    for (int32_t i686 = 0; i686 < 1; i686 = (int32_t)((uint32_t)i686 + (uint32_t)1)) {
        uint32_t rem688 = 1;
        vector_bool mask687 = asc_update_mask_b32(rem688);
        vector_float v689;
        asc_loadalign(v689, buf685 + 0);
        asc_storealign(buf685 + 0, v689, mask687);
    }
}

__simd_vf__ inline void NormalizeOutput(__ubuf__ float* buf695, __ubuf__ float* buf696, __ubuf__ bfloat16_t* buf697)
{
    vector_bool vmask;
    float c698 = 1.0f;
    vector_bool mask699 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i700 = 0; i700 < 32; i700 = (int32_t)((uint32_t)i700 + (uint32_t)1)) {
        vector_float v701;
        asc_duplicate_scalar(v701, c698);
        int32_t t702 = i700;
        vector_float v703;
asc_loadalign_brc(v703, buf695 + t702);
        vector_float v704;
        asc_div(v704, v701, v703, mask699);
        int32_t t705 = i700 * 256;
        int32_t t706 = t705;
        vector_float v707;
        asc_loadalign(v707, buf696 + t706);
        vector_float v708;
        asc_mul(v708, v707, v704, mask699);
        vector_bfloat16_t v709;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v709, v708, mask699);
        int32_t t710 = i700 * 512;
        int32_t t711 = t710;
        int32_t t712 = (int32_t)((uint32_t)t711 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf697 + t712), *(vector_uint32_t*)&v709, mask699);
        int32_t t713 = t705 + 64;
        int32_t t714 = t713;
        vector_float v715;
        asc_loadalign(v715, buf696 + t714);
        vector_float v716;
        asc_mul(v716, v715, v704, mask699);
        vector_bfloat16_t v717;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v717, v716, mask699);
        int32_t t718 = t710 + 64;
        int32_t t719 = t718;
        int32_t t720 = (int32_t)((uint32_t)t719 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf697 + t720), *(vector_uint32_t*)&v717, mask699);
        int32_t t721 = t705 + 128;
        int32_t t722 = t721;
        vector_float v723;
        asc_loadalign(v723, buf696 + t722);
        vector_float v724;
        asc_mul(v724, v723, v704, mask699);
        vector_bfloat16_t v725;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v725, v724, mask699);
        int32_t t726 = t710 + 128;
        int32_t t727 = t726;
        int32_t t728 = (int32_t)((uint32_t)t727 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf697 + t728), *(vector_uint32_t*)&v725, mask699);
        int32_t t729 = t705 + 192;
        int32_t t730 = t729;
        vector_float v731;
        asc_loadalign(v731, buf696 + t730);
        vector_float v732;
        asc_mul(v732, v731, v704, mask699);
        vector_bfloat16_t v733;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v733, v732, mask699);
        int32_t t734 = t710 + 192;
        int32_t t735 = t734;
        int32_t t736 = (int32_t)((uint32_t)t735 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf697 + t736), *(vector_uint32_t*)&v733, mask699);
    }
}

__simd_vf__ inline void UpdateFinalOutput(__ubuf__ float* buf737, __ubuf__ float* buf738, __ubuf__ float* buf739, __ubuf__ float* buf740, __ubuf__ bfloat16_t* buf741)
{
    vector_bool vmask;
    float c742 = 1.0f;
    vector_bool mask743 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i744 = 0; i744 < 32; i744 = (int32_t)((uint32_t)i744 + (uint32_t)1)) {
        int32_t t745 = i744 * 2;
        int32_t t746 = t745;
        vector_float v747;
asc_loadalign_brc(v747, buf737 + t746);
        vector_float v748;
        asc_duplicate_scalar(v748, c742);
        int32_t t749 = i744;
        vector_float v750;
asc_loadalign_brc(v750, buf738 + t749);
        vector_float v751;
        asc_div(v751, v748, v750, mask743);
        int32_t t752 = i744 * 256;
        int32_t t753 = t752;
        vector_float v754;
        asc_loadalign(v754, buf739 + t753);
        int32_t t755 = (int32_t)((uint32_t)t753 + (uint32_t)8192);
        vector_float v756;
        asc_loadalign(v756, buf740 + t755);
        asc_madd(v754, v747, v756, mask743);
        vector_float v757;
        asc_mul(v757, v754, v751, mask743);
        vector_bfloat16_t v758;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v758, v757, mask743);
        int32_t t759 = i744 * 512;
        int32_t t760 = t759;
        int32_t t761 = (int32_t)((uint32_t)t760 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf741 + t761), *(vector_uint32_t*)&v758, mask743);
        int32_t t762 = t752 + 64;
        int32_t t763 = t762;
        vector_float v764;
        asc_loadalign(v764, buf739 + t763);
        int32_t t765 = (int32_t)((uint32_t)t763 + (uint32_t)8192);
        vector_float v766;
        asc_loadalign(v766, buf740 + t765);
        asc_madd(v764, v747, v766, mask743);
        vector_float v767;
        asc_mul(v767, v764, v751, mask743);
        vector_bfloat16_t v768;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v768, v767, mask743);
        int32_t t769 = t759 + 64;
        int32_t t770 = t769;
        int32_t t771 = (int32_t)((uint32_t)t770 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf741 + t771), *(vector_uint32_t*)&v768, mask743);
        int32_t t772 = t752 + 128;
        int32_t t773 = t772;
        vector_float v774;
        asc_loadalign(v774, buf739 + t773);
        int32_t t775 = (int32_t)((uint32_t)t773 + (uint32_t)8192);
        vector_float v776;
        asc_loadalign(v776, buf740 + t775);
        asc_madd(v774, v747, v776, mask743);
        vector_float v777;
        asc_mul(v777, v774, v751, mask743);
        vector_bfloat16_t v778;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v778, v777, mask743);
        int32_t t779 = t759 + 128;
        int32_t t780 = t779;
        int32_t t781 = (int32_t)((uint32_t)t780 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf741 + t781), *(vector_uint32_t*)&v778, mask743);
        int32_t t782 = t752 + 192;
        int32_t t783 = t782;
        vector_float v784;
        asc_loadalign(v784, buf739 + t783);
        int32_t t785 = (int32_t)((uint32_t)t783 + (uint32_t)8192);
        vector_float v786;
        asc_loadalign(v786, buf740 + t785);
        asc_madd(v784, v747, v786, mask743);
        vector_float v787;
        asc_mul(v787, v784, v751, mask743);
        vector_bfloat16_t v788;
        cannbotdsl_92::cannbotdsl_float2bfloat16_rn<false>(v788, v787, mask743);
        int32_t t789 = t759 + 192;
        int32_t t790 = t789;
        int32_t t791 = (int32_t)((uint32_t)t790 + (uint32_t)16384);
        asc_storealign_pack((__ubuf__ uint32_t*)(buf741 + t791), *(vector_uint32_t*)&v788, mask743);
    }
}

__simd_vf__ inline void UpdateOutput(__ubuf__ float* buf889, __ubuf__ float* buf890, __ubuf__ float* buf891)
{
    vector_bool vmask;
    vector_bool mask892 = asc_create_mask_b32(PAT_ALL);
    for (int32_t i893 = 0; i893 < 32; i893 = (int32_t)((uint32_t)i893 + (uint32_t)1)) {
        int32_t t894 = i893 * 2;
        int32_t t895 = t894;
        vector_float v896;
asc_loadalign_brc(v896, buf889 + t895);
        int32_t t897 = i893 * 256;
        int32_t t898 = t897;
        vector_float v899;
        asc_loadalign(v899, buf890 + t898);
        int32_t t900 = (int32_t)((uint32_t)t898 + (uint32_t)8192);
        vector_float v901;
        asc_loadalign(v901, buf891 + t900);
        asc_madd(v899, v896, v901, mask892);
        asc_storealign(buf890 + t898, v899, mask892);
        int32_t t902 = t897 + 64;
        int32_t t903 = t902;
        vector_float v904;
        asc_loadalign(v904, buf890 + t903);
        int32_t t905 = (int32_t)((uint32_t)t903 + (uint32_t)8192);
        vector_float v906;
        asc_loadalign(v906, buf891 + t905);
        asc_madd(v904, v896, v906, mask892);
        asc_storealign(buf890 + t903, v904, mask892);
        int32_t t907 = t897 + 128;
        int32_t t908 = t907;
        vector_float v909;
        asc_loadalign(v909, buf890 + t908);
        int32_t t910 = (int32_t)((uint32_t)t908 + (uint32_t)8192);
        vector_float v911;
        asc_loadalign(v911, buf891 + t910);
        asc_madd(v909, v896, v911, mask892);
        asc_storealign(buf890 + t908, v909, mask892);
        int32_t t912 = t897 + 192;
        int32_t t913 = t912;
        vector_float v914;
        asc_loadalign(v914, buf890 + t913);
        int32_t t915 = (int32_t)((uint32_t)t913 + (uint32_t)8192);
        vector_float v916;
        asc_loadalign(v916, buf891 + t915);
        asc_madd(v914, v896, v916, mask892);
        asc_storealign(buf890 + t913, v914, mask892);
    }
}

__simd_vf__ inline void ZeroOutputRow(__ubuf__ bfloat16_t* buf3552)
{
    vector_bool vmask;
    bfloat16_t c3553 = __builtin_bit_cast(bfloat16_t, (uint16_t)0);
    uint32_t rem3555 = 128;
    vector_bool mask3554 = asc_update_mask_b16(rem3555);
    vector_bfloat16_t v3556;
    asc_duplicate_scalar(v3556, c3553, mask3554);
    for (int32_t i3557 = 0; i3557 < 512; i3557 = (int32_t)((uint32_t)i3557 + (uint32_t)128)) {
        int32_t t3558 = i3557;
        asc_storealign(buf3552 + t3558, v3556, mask3554);
    }
}

}}  // namespace copy_sfa_pipeline::simd
