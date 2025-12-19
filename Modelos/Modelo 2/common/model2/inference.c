#include <math.h>
#include <stdio.h>
#include <string.h>
#include "model_weights.h"

// ==========================================\
// FUNCIONES MATEMÁTICAS AUXILIARES
 // ==========================================\
static float relu(float x) {
return (x > 0.0f) ? x : 0.0f;
}

static float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// Softmax aplicado a un vector de longitud n
static void vector_softmax(float *x, int n)
{
    float max_val = x[0];
    for (int i = 1; i < n; i++)
    {
        if (x[i] > max_val)
            max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++)
    {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < n; i++)
    {
        x[i] /= sum;
    }
}

int transformer_predict(const float *raw_input_buffer)
{

    // 1. BUFFERS ESTÁTICOS
    // Usamos 'static' para que se asignen en memoria global, no en el stack dinámico.
    static float input[SEQ_LEN][IN_DIM];
    static float Q[SEQ_LEN][ATT_DIM];
    static float K[SEQ_LEN][ATT_DIM];
    static float V[SEQ_LEN][ATT_DIM];
    static float scores[SEQ_LEN];
    static float context[SEQ_LEN][ATT_DIM];
    static float x_temp[SEQ_LEN][IN_DIM]; // Estado intermedio

    // 2. PRE-PROCESAMIENTO Y NORMALIZACIÓN
    // Transformamos a matriz [100][2] y normalizamos según el entrenamiento
    for (int i = 0; i < SEQ_LEN; i++)
    {
        float rssi = raw_input_buffer[i * 2];
        float att = raw_input_buffer[i * 2 + 1];

        // Fórmulas de normalización usadas en el entrenamiento:
        input[i][0] = rssi / 100.0f;
        input[i][1] = att / 16.0f;
    }

    // -----------------------------------------------------------
    // CALCULO DE Q, K, V (Proyecciones Lineales)
    // -----------------------------------------------------------
    for (int i = 0; i < SEQ_LEN; i++)
    {
        for (int d = 0; d < ATT_DIM; d++)
        {
            // Inicializar con Bias
            Q[i][d] = W_query_b[0];
            K[i][d] = W_key_b[0];
            V[i][d] = W_value_b[0];

            // Producto Punto: Input * Weights
            for (int j = 0; j < IN_DIM; j++)
            {
                Q[i][d] += input[i][j] * W_query_w[j * ATT_DIM + d];
                K[i][d] += input[i][j] * W_key_w[j * ATT_DIM + d];
                V[i][d] += input[i][j] * W_value_w[j * ATT_DIM + d];
            }
        }
    }

    const float sqrt_dk = sqrtf((float)ATT_DIM);

    for (int i = 0; i < SEQ_LEN; i++)
    {
        // A. Scores
        for (int j = 0; j < SEQ_LEN; j++)
        {
            float dot = 0.0f;
            for (int d = 0; d < ATT_DIM; d++)
            {
                dot += Q[i][d] * K[j][d];
            }
            scores[j] = dot / sqrt_dk;
        }

        // B. Softmax
        vector_softmax(scores, SEQ_LEN);

        // C. Contexto
        for (int d = 0; d < ATT_DIM; d++)
        {
            float val = 0.0f;
            for (int j = 0; j < SEQ_LEN; j++)
            {
                val += scores[j] * V[j][d];
            }
            context[i][d] = val;
        }
    }

    // -----------------------------------------------------------
    // PROYECCIÓN SALIDA + RESIDUAL + NORM 1
    // -----------------------------------------------------------
    for (int i = 0; i < SEQ_LEN; i++)
    {
        float att_out[IN_DIM];

        for (int j = 0; j < IN_DIM; j++)
        {
            att_out[j] = W_att_out_b[0];
            for (int d = 0; d < ATT_DIM; d++)
            {
                att_out[j] += context[i][d] * W_att_out_w[d * IN_DIM + j];
            }

            float residual = input[i][j] + att_out[j];

            x_temp[i][j] = (residual * norm_1_scale[j]) + norm_1_offset[j];
        }
    }

    // -----------------------------------------------------------
    // FEED FORWARD + RESIDUAL + NORM 2
    // -----------------------------------------------------------
    for (int i = 0; i < SEQ_LEN; i++)
    {
        float ff_hidden[FF_INTERNAL];
        float ff_out[IN_DIM];

        // Capa Oculta (Expansión) + ReLU
        for (int h = 0; h < FF_INTERNAL; h++)
        {
            ff_hidden[h] = FF_1_b[h];
            for (int j = 0; j < IN_DIM; j++)
            {
                ff_hidden[h] += x_temp[i][j] * FF_1_w[j * FF_INTERNAL + h];
            }
            ff_hidden[h] = relu(ff_hidden[h]);
        }

        // Capa Salida (Compresión)
        for (int j = 0; j < IN_DIM; j++)
        {
            ff_out[j] = FF_2_b[j];
            for (int h = 0; h < FF_INTERNAL; h++)
            {
                ff_out[j] += ff_hidden[h] * FF_2_w[h * IN_DIM + j];
            }

            // Residual: (Salida Bloque 3 + FF)
            float residual = x_temp[i][j] + ff_out[j];

            // Batch Norm 2
            x_temp[i][j] = (residual * norm_2_scale[j]) + norm_2_offset[j];
        }
    }

    // -----------------------------------------------------------
    // GLOBAL AVERAGE POOLING + SALIDA FINAL
    // -----------------------------------------------------------
    float global_avg[IN_DIM] = {0.0f, 0.0f};

    // Promedio de toda la secuencia
    for (int i = 0; i < SEQ_LEN; i++)
    {
        for (int j = 0; j < IN_DIM; j++)
        {
            global_avg[j] += x_temp[i][j];
        }
    }
    global_avg[0] /= (float)SEQ_LEN;
    global_avg[1] /= (float)SEQ_LEN;

    // Capa Final (Logits -> Sigmoid)
    float logit = Out_b[0];
    for (int j = 0; j < IN_DIM; j++)
    {
        logit += global_avg[j] * Out_w[j];
    }

    float prob = sigmoid(logit);

    return (prob > 0.5f) ? 1 : 0;
}