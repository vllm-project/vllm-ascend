// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(Mxfp4FwhtSimdOut, ASCENDC_TPL_BOOL_DECL(INVERSE, 0, 1), ASCENDC_TPL_BOOL_DECL(SINGLE_TILE, 0, 1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(INVERSE, 0, 1), ASCENDC_TPL_BOOL_SEL(SINGLE_TILE, 0, 1)));
