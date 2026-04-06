# Tensor++

Librería de tensores en C++ inspirada en NumPy y PyTorch. Soporta tensores de hasta 3 dimensiones con operaciones matemáticas, transformaciones y gestión manual de memoria.

## Compilación

```bash
g++ -std=c++17 -O2 -o tensor_pp main.cpp tensor.cpp
```

## Ejecución

```bash
./tensor_pp
```

En Windows:
```bash
tensor_pp.exe
```

## Contenido

- `tensor.h` — Declaración de la clase `Tensor`, `TensorTransform`, `ReLU` y `Sigmoid`
- `tensor.cpp` — Implementación completa de la librería
- `main.cpp` — Aplicación de red neuronal de dos capas

## Funcionalidades implementadas

- Constructores: principal, copia, movimiento; asignadores y destructor
- Métodos estáticos: `zeros`, `ones`, `random`, `arange`
- Modificación de forma: `view`, `unsqueeze`
- Concatenación: `concat`
- Operadores: `+`, `-`, `*` (elemento a elemento y escalar)
- Funciones amigas: `dot`, `matmul`
- Transformaciones polimórficas: `ReLU`, `Sigmoid`
