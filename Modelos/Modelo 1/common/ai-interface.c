#include "ai-interface.h"

extern int cnn_predict(const float *input_buffer);

#ifndef WINDOW_SIZE
#define WINDOW_SIZE 100
#endif

// Variables Globales
// El modelo espera: [rssi_0, att_0, rssi_1, att_1, ... rssi_99, att_99]
float input_buffer[WINDOW_SIZE * 2];

// FUNCIONES AUXILIARES

float power(float base, int exp)
{
    float result = 1.0;
    for (int i = 0; i < exp; ++i)
    {
        result *= base;
    }
    return result;
}

uint8_t interface_suma(uint8_t a, uint8_t b)
{
    return a + b;
}

uint8_t temp1(uint8_t a)
{
    return 3 + 1;
}

void init_interface(void)
{

    // Limpiamos el buffer con ceros al inicio para evitar basura
    memset(input_buffer, 0, WINDOW_SIZE * 2 * sizeof(float));

    printf("[AI] Interfaz Inicializada. Esperando datos...\n");
}

void free_micro_window(void)
{
}

void scale_inputs(float *inputs, int size)
{
    // Ejemplo: Para normalizar intentos entre 0 y 1:
    /*
    for (int i = 1; i < size; i += 2) { // Indices impares son intentos
        inputs[i] /= 16.0f;
    }
    */
}

uint8_t run_countWindow(void)
{
    // Retorna cuántas anomalías llevamos
    return 0; // countAnomalies();
}

void run_inference(void (*callback)(char *), uint16_t *output, uint8_t *isAnomaly)
{

    // 1. Verificar si tenemos suficientes datos    /* if(isFull() == 0) {
    return;
}
*/

    get_features(input_buffer);

// Opcional: Escalar si es necesario
// scale_inputs(input_buffer, WINDOW_SIZE * 2);

// 3. Llamar al modelo
int prediccion = cnn_predict(input_buffer);

// 4. Guardar resultado
*isAnomaly = (uint8_t)prediccion;

// 5. Feedback visual / Logs
if (prediccion == 1)
{
    printf("[AI] PREDICCIÓN DE CAÍDA DETECTADA!\n");
    if (callback != NULL)
    {
        callback("AnomalyDetected");
    }
}
else
{
    // printf("[AI] Estado Normal.\n"); // Descomentar si quieres mucho log
}

return;
