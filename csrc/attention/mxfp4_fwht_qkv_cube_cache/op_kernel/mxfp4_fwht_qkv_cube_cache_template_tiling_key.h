// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

#define MXFP4_TILE_64 0
#define MXFP4_TILE_128 1
#define MXFP4_TILE_32 3
#define MXFP4_CACHE_NZ 0
#define MXFP4_CACHE_BBND 1
#define MXFP4_CACHE_BNBD 2

ASCENDC_TPL_ARGS_DECL(Mxfp4FwhtQkvCubeCache,
                      ASCENDC_TPL_UINT_DECL(TILE_SIZE, 2, ASCENDC_TPL_UI_LIST, MXFP4_TILE_64, MXFP4_TILE_128,
                                            MXFP4_TILE_32),
                      ASCENDC_TPL_UINT_DECL(CACHE_MODE, 2, ASCENDC_TPL_UI_LIST, MXFP4_CACHE_NZ, MXFP4_CACHE_BBND,
                                            MXFP4_CACHE_BNBD),
                      ASCENDC_TPL_BOOL_DECL(WRITE_V_SCALE, 0, 1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TILE_SIZE, ASCENDC_TPL_UI_LIST, MXFP4_TILE_64, MXFP4_TILE_128,
                                                          MXFP4_TILE_32),
                                     ASCENDC_TPL_UINT_SEL(CACHE_MODE, ASCENDC_TPL_UI_LIST, MXFP4_CACHE_NZ,
                                                          MXFP4_CACHE_BBND, MXFP4_CACHE_BNBD),
                                     ASCENDC_TPL_BOOL_SEL(WRITE_V_SCALE, 0, 1)));
