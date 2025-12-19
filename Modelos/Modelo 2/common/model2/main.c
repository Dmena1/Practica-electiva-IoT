#include <stdio.h>
#include <stdlib.h>
#include "model_weights.h"

extern int transformer_predict(const float *input_buffer);

int main()
{
    printf("==========================================\n");
    printf("--- TEST DE TRANSFORMER (Embedbido) ---\n");
    printf("==========================================\n");

    // 1. Crear input dummy (100 pasos de tiempo x 2 características = 200 floats)
    // El buffer es plano: [rssi_0, tx_0, rssi_1, tx_1, ... ]
    float input_dummy[SEQ_LEN * IN_DIM];

    // -------------------------------------------------
    // CASO 1: COMPORTAMIENTO NORMAL
    // -------------------------------------------------
    // RSSI bueno (-60 a -70) y pocos reintentos (0 o 1)
    for (int i = 0; i < SEQ_LEN; i++)
    {
        input_dummy[i * 2] = -65.0f;   // RSSI: -65 dBm
        input_dummy[i * 2 + 1] = 1.0f; // Tx: 1 intento
    }

    printf("\n[TEST 1] Probando caso NORMAL (RSSI=-65, Tx=1)...\n");
    int resultado = transformer_predict(input_dummy);

    if (resultado == 0)
    {
        printf("ÉXITO: Predicción = 0 (Normal)\n");
    }
    else
    {
        printf("FALLO: El modelo predijo Anomalía cuando era Normal.\n");
    }

    // -------------------------------------------------
    // CASO 2: FALLO DE RED
    // -------------------------------------------------
    // RSSI malo (-90 a -100) y muchos reintentos (5+)
    // Simulamos que la red empieza a fallar a la mitad de la ventana
    for (int i = 50; i < SEQ_LEN; i++)
    {
        input_dummy[i * 2] = -95.0f;   // RSSI: -95 dBm (Muy malo)
        input_dummy[i * 2 + 1] = 6.0f; // Tx: 6 intentos (Saturación)
    }

    printf("\n[TEST 2] Probando caso FALLA (RSSI=-95, Tx=6)...\n");
    resultado = transformer_predict(input_dummy);

    if (resultado == 1)
    {
        printf("ÉXITO: Predicción = 1 (Anomalía detectada)\n");
    }
    else
    {
        printf("FALLO: El modelo no detectó la anomalía.\n");
    }

    printf("\n==========================================\n");
    return 0;
}