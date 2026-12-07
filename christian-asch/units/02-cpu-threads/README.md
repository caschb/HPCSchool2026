# Hilos, núcleos y sobresuscripción

Relacionar los núcleos, los hilos de hardware y la máscara de afinidad de la asignación con los grupos de hilos de las bibliotecas; demostrar la sobresuscripción y el GIL; ejecutar un barrido de hilos que registra su propia corrección.

| | |
|---|---|
| Tiempo | 45 min |
| Hardware | Al menos 4 CPU; en Kabré, una sesión de Jupyter con 8 núcleos. Los registros de referencia de la sección 4 vienen de un nodo kura exclusivo |
| Producto final | Una figura del barrido de hilos para una malla pequeña y una grande, con una explicación escrita de dónde deja de escalar |

## Resultados de aprendizaje

- Encontrar las CPU y los núcleos físicos que da una asignación y la cantidad de hilos que usarán las bibliotecas
- Explicar y demostrar la sobresuscripción, incluidos los casos de hilos de hardware y de grupos anidados
- Distinguir los hilos de Python bajo el GIL del código compilado que lo libera
- Ejecutar un barrido de hilos que registra la corrección y mostrar un caso en que más hilos son más lentos

## Requisitos previos

- Qué es un ciclo paralelo (nota puente al inicio)
- Leer una medición de tiempo con mediana y dispersión

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Qué le da su asignación y qué suponen las bibliotecas | 10 | básico | `#threads-and-cores` |
| Sobresuscripción | 10 | básico | `#oversubscription` |
| Los hilos de Python y el GIL | 5 | básico | `#gil` |
| Un barrido de hilos con registros | 20 | práctica | `#thread-sweep` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Dimensionar los grupos de hilos para varios trabajadores | mínimo | `oversubscription` | `exercises/plan.py` | `solutions/plan.py` |
| Barrido de hilos que devuelve registros verificados | práctica | `thread-sweep` | `exercises/sweep.py` | `solutions/sweep.py` |

Verifique su trabajo con `uv run pytest units/02-cpu-threads --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/02-cpu-threads` las verifica.

## Datos y resultados de referencia

- `reference/heat-threads-kura.jsonl` (referencia): paso de calor paralelo, n = 256, 1024, 4096, de 1 a 20 hilos, nodo kura exclusivo de Kabré
