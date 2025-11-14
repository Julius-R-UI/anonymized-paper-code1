// Copyright (c) [ORGANIZATION]
//
// This software may be used and distributed in accordance with
// the terms of the License Agreement.
//
// NOTE: This is a fork of DINO (DINOv3) with modifications.

/*!
**************************************************************************************************
* [PROJECT_NAME]
* Copyright (c) [YEAR] [ORGANIZATION]. All Rights Reserved.
* Licensed under the Apache License, Version 2.0 [see LICENSE for details]
**************************************************************************************************
* Modified from [EXTERNAL_SOURCE_URL]
**************************************************************************************************
*/

#include "ms_deform_attn.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ms_deform_attn_forward", &ms_deform_attn_forward, "ms_deform_attn_forward");
  m.def("ms_deform_attn_backward", &ms_deform_attn_backward, "ms_deform_attn_backward");
}
