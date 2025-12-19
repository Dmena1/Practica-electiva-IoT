#include <stdio.h>
#include "model_weights.h"

int cnn_predict(const float* input_buffer);

int main() {
    printf("--- INICIANDO TEST DE IA ---\n");

    // 1. Crear input dummy (100 muestras x 2 canales = 200 floats)
    // Estructura: [rssi, att, rssi, att, ...]
    float input_dummy[200];
    
    // Se Llena con datos simulados
    for (int i = 0; i < 100; i++) {
        // Simulamos un RSSI estable 
        input_dummy[i * 2]     = 0.8f; 
        // Simulamos pocos intentos 
        input_dummy[i * 2 + 1] = 0.1f; 
    }

    // 2. Ejecutar Inferencia Normal
    printf("Probando caso NORMAL...\n");
    int resultado = cnn_predict(input_dummy);
    printf("Predicción: %d (Esperado: 0)\n", resultado);

    // 3. Simular una FALLA (Bajamos RSSI, subimos intentos)
    printf("Probando caso FALLA...\n");
    for (int i = 50; i < 100; i++) {
        input_dummy[i * 2]     = -2.0f; // RSSI muy malo 
        input_dummy[i * 2 + 1] = 5.0f;  // Muchos reintentos
    }
    
    resultado = cnn_predict(input_dummy);
    printf("Predicción: %d (Esperado: 1)\n", resultado);

    return 0;
}