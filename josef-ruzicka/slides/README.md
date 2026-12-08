# Diapositivas

`pytorch-flax.pdf`: la introducción de la sesión, unos 15 a 20 minutos (13
diapositivas y 4 portadas de sección). Siguen el estilo de las diapositivas
de CPU y GPU de Christian Asch (Beamer, tema metropolis).

1. ¿Qué es un framework de aprendizaje profundo? Lo que no se quiere
   escribir a mano (tensores, derivadas automáticas, piezas listas); los más
   usados
2. Redes neuronales, en breve: una neurona; una red totalmente conectada
   (784 → 128 → 10); aprender es ajustar los pesos con descenso de
   gradiente; el ciclo de entrenamiento de cinco pasos
3. PyTorch y Flax, en breve: el mismo modelo y el mismo paso de
   entrenamiento en las dos; ejecución inmediata frente a compilada; mapa
   PyTorch ↔ Flax NNX
4. A los cuadernos: el problema (MNIST); qué hacer y qué abrir

Para regenerar el PDF desde `pytorch-flax.tex` (LuaLaTeX con los paquetes
metropolis, pgfplots y tcolorbox), ejecute dos veces, en esta carpeta:

```bash
lualatex pytorch-flax.tex
```

`mnist-digits.png` muestra 16 imágenes del conjunto de entrenamiento de
MNIST (la primera de cada dígito y seis más).
