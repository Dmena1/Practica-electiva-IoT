#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H

// Definiciones de Arquitectura del Transformer
#define SEQ_LEN 100
#define IN_DIM 2
#define ATT_DIM 4
#define FF_INTERNAL 8

// --- PESOS DEL MODELO (Copiados de tu model_weights (2).h) ---
const float W_query_w[] = { -0.462105, 0.117133, 0.979455, -1.374889, -1.967721, 1.320346, 0.381432, 0.748731 };
const float W_query_b[] = { 0.0 };
const float W_key_w[] = { 0.283687, 0.930862, -1.056244, 1.217535, 1.522669, -2.614770, 0.053981, 0.120341 };
const float W_key_b[] = { 0.0 };
const float W_value_w[] = { 0.411684, 0.108952, -0.177694, 0.254982, -1.307075, 1.417327, -2.164548, 0.908027 };
const float W_value_b[] = { 0.0 };
const float W_att_out_w[] = { 0.829309, -0.741747, -0.116887, 1.194626, 0.421655, -1.266139, 1.010042, 0.877521 };
const float W_att_out_b[] = { 0.0 };
const float norm_1_scale[] = { 1.171888, 4.015425 };
const float norm_1_offset[] = { -1.299172, -2.456148 };
const float FF_1_w[] = { -0.727490, -1.110871, 1.065539, -0.141395, -0.346890, 0.847083, 0.452553, -0.000483, -0.060856, -0.002096, 0.170741, 0.021873, 0.577815, -1.239507, 0.516319, 0.624412 };
const float FF_1_b[] = { 0.127760, 0.141469, 0.032566, 0.444192, 0.351989, 0.326804, 0.182570, -0.200348 };
const float FF_2_w[] = { 0.891115, 0.359876, 0.972101, 0.351559, -0.432613, -0.043883, 0.204679, -0.025216, 0.461746, -0.753312, -1.355024, -0.097103, 0.303589, 0.151610, -0.187226, -1.025844 };
const float FF_2_b[] = { -0.233919, 0.241765 };
const float norm_2_scale[] = { 0.581335, 2.444269 };
const float norm_2_offset[] = { -0.971288, -0.904629 };
const float Out_w[] = { 1.474685, 2.081280 };
const float Out_b[] = { -0.834737 };

#endif // MODEL_WEIGHTS_H