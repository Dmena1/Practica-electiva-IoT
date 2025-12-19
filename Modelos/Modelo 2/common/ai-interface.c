#include "ai-interface.h"

extern int transformer_predict(const float *input_buffer);

// ======================================================
// CONFIGURACIÓN
// ======================================================
#ifndef WINDOW_SIZE
#define WINDOW_SIZE 100
#endif

#ifndef NUM_FEATURES
#define NUM_FEATURES 2 // RSSI + TX retries
#endif

// ======================================================
// BUFFER GLOBAL
// [rssi_0, tx_0, rssi_1, tx_1, ...]
// ======================================================
static float input_buffer[WINDOW_SIZE * NUM_FEATURES];

// ======================================================
// FUNCIONES EXTERNAS DEL SISTEMA
// ======================================================
#ifdef OPENWSN_ENV
extern int8_t icmpv6rpl_getMyDAGrank(void);
extern void icmpv6rpl_triggerParentSwitch(void);
extern int8_t neighbors_getLastRSSI(void);
extern uint8_t neighbors_getTxRetries(void);
#endif

// FUNCIÓN DE EXTRACCIÓN DE FEATURES
void get_features(float *buffer)
{

#ifdef OPENWSN_ENV
    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        buffer[i * 2] = (float)neighbors_getLastRSSI();      // RSSI
        buffer[i * 2 + 1] = (float)neighbors_getTxRetries(); // Reintentos TX
    }
#else
    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        buffer[i * 2] = -80.0f;   // RSSI simulado
        buffer[i * 2 + 1] = 2.0f; // TX retries simulados
    }
#endif
}

// INICIALIZACIÓN
void init_interface(void)
{
    memset(input_buffer, 0, sizeof(input_buffer));
    printf("[AI-Transformer] Interfaz inicializada (WINDOW=%d)\n", WINDOW_SIZE);
}

void run_inference(void (*callback)(char *),
                   uint16_t *output,
                   uint8_t *isAnomaly)
{

    // 1. Obtener features del sistema
    get_features(input_buffer);

#ifdef OPENWSN_ENV
    uint32_t t_start = opentimers_getTime();
#endif

    // 2. Inferencia Transformer
    int prediccion = transformer_predict(input_buffer);

#ifdef OPENWSN_ENV
    uint32_t t_end = opentimers_getTime();
    printf("[AI] Tiempo inferencia: %lu ticks\n", t_end - t_start);
#endif

    // 3. Resultado
    *isAnomaly = (uint8_t)prediccion;
    *output = (uint16_t)prediccion;

    if (prediccion == 1)
    {
        printf("[AI] FALLA ANTICIPADA → CAMBIO DE PADRE RPL\n");

#ifdef OPENWSN_ENV
        icmpv6rpl_triggerParentSwitch();
#endif

        if (callback)
        {
            callback("PREDICTED_LINK_FAILURE");
        }
    }
}

// FUNCIONES LEGACY
uint8_t interface_suma(uint8_t a, uint8_t b)
{
    return a + b;
}

uint8_t temp1(uint8_t a)
{
    return a + 1;
}

void free_micro_window(void)
{
    // Buffer estático → no se libera
}

uint8_t run_countWindow(void)
{
    return WINDOW_SIZE;
}

uint16_t float_percentage_to_uint16(float value)
{
    if (value < 0.0f)
        value = 0.0f;
    if (value > 1.0f)
        value = 1.0f;
    return (uint16_t)(value * 1000.0f);
}
