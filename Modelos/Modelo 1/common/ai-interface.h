#ifndef AI_INTERFACE_H
#define AI_INTERFACE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

// Importaciones del sistema OpenWSN
#include "opendefs.h"
#include "opentimers.h"
#include "icmpv6rpl.h"
// #include "utils/window.h" // Descomenta si necesitas funciones de ventana externas

// --- CONFIGURACIÓN DE IA ---
#define WINDOW_SIZE 100
#define NUM_FEATURES 2  // RSSI + Intentos 

// --- PROTOTIPOS ---
void init_interface(void);
void free_micro_window(void);
uint8_t run_countWindow(void);

// La función principal que llamará el sistema
void run_inference(void (*callback)(char *), uint16_t* output, uint8_t* isAnomaly);

// Funciones auxiliares
uint8_t interface_suma(uint8_t a, uint8_t b);
uint16_t float_percentage_to_uint16(float value);
uint8_t temp1(uint8_t a);

#endif /* AI_INTERFACE_H */