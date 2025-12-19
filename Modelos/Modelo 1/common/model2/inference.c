#include <math.h>
#include <stdio.h>
#include <string.h>
#include "model_weights.h"

#define INPUT_LEN 100
#define CHANNELS 2     // RSSI, Intentos
#define FILTERS 8      // Filtros Capa 0
#define KERNEL_SIZE 10 // Tamaño Kernel Capa 0
#define POOL_SIZE 4    // Factor de reducción
#define DENSE_SIZE 8   // Neuronas Capa Oculta

// Dimensiones calculadas
#define CONV_OUT_LEN (INPUT_LEN - KERNEL_SIZE + 1)
#define POOL_OUT_LEN (CONV_OUT_LEN / POOL_SIZE)
#define FLATTEN_SIZE (POOL_OUT_LEN * FILTERS)

float relu(float x)
{
    return (x > 0) ? x : 0;
}

float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// MOTOR DE INFERENCIA

int cnn_predict(const float *input_buffer)
{

    // --- 1. CAPA CONVOLUCIONAL ---
    // Buffer temporal para la salida de la conv: [8][91]
    float conv_out[FILTERS][CONV_OUT_LEN];

    for (int f = 0; f < FILTERS; f++)
    {
        float bias = layer_0_b[f];

        // Offset para encontrar los pesos de este filtro en el array plano
        // Estructura: [filtro0_k0_ch0, filtro0_k0_ch1, filtro0_k1_ch0...]
        int w_offset = f * (KERNEL_SIZE * CHANNELS);

        for (int i = 0; i < CONV_OUT_LEN; i++)
        { // 0 a 90
            float sum = bias;

            for (int k = 0; k < KERNEL_SIZE; k++)
            { // 0 a 9
                // Obtenemos RSSI e Intentos del input
                // Asumimos input structure: [rssi0, att0, rssi1, att1...]
                float in_rssi = input_buffer[(i + k) * 2];
                float in_att = input_buffer[(i + k) * 2 + 1];

                // Pesos
                float w_rssi = layer_0_w[w_offset + (k * 2)];
                float w_att = layer_0_w[w_offset + (k * 2) + 1];

                sum += in_rssi * w_rssi;
                sum += in_att * w_att;
            }
            conv_out[f][i] = relu(sum); // Aplicamos ReLU
        }
    }

    // --- 2. MAX POOLING + FLATTEN ---
    // Aplanamos directamente en un vector [176]
    float flattened[FLATTEN_SIZE];
    int flat_idx = 0;

    for (int f = 0; f < FILTERS; f++)
    {
        for (int i = 0; i < POOL_OUT_LEN; i++)
        { // 0 a 21
            float max_val = -99999.0f;
            int start_idx = i * POOL_SIZE;

            // Buscamos el máximo en la ventana de 4
            for (int p = 0; p < POOL_SIZE; p++)
            {
                if (start_idx + p < CONV_OUT_LEN)
                {
                    float val = conv_out[f][start_idx + p];
                    if (val > max_val)
                        max_val = val;
                }
            }
            flattened[flat_idx++] = max_val;
        }
    }

    // --- 3. CAPA DENSA (8 Neuronas) ---
    // Usamos layer_3_w y layer_3_b del archivo .h
    float dense_out[DENSE_SIZE];

    for (int n = 0; n < DENSE_SIZE; n++)
    {
        float sum = layer_3_b[n];
        int w_start = n * FLATTEN_SIZE;

        for (int j = 0; j < FLATTEN_SIZE; j++)
        {
            sum += flattened[j] * layer_3_w[w_start + j];
        }
        dense_out[n] = relu(sum);
    }

    // --- 4. SALIDA (1 Neurona) ---
    // Usamos layer_4_w y layer_4_b
    float final_logit = layer_4_b[0];

    for (int j = 0; j < DENSE_SIZE; j++)
    {
        final_logit += dense_out[j] * layer_4_w[j];
    }

    float probabilidad = sigmoid(final_logit);

    // DEBUG: Ver qué piensa la red
    // printf("Probabilidad de Caida: %.4f\n", probabilidad);

    if (probabilidad > 0.5f)
    {
        return 1;
    }
    else
    {
        return 0;
    }
}