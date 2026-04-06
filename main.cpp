#include "tensor.h"
#include <iostream>
using namespace std;

int main() {
    srand(42);

    cout << "=== Tensor++ - Red Neuronal ===" << endl << endl;

    Tensor entrada = Tensor::random({1000, 20, 20}, 0.0, 1.0);
    cout << "Paso 1 - Tensor de entrada (1000x20x20): " << entrada << endl;

    Tensor x = entrada.view({1000, 400});
    cout << "Paso 2 - Después de view (1000x400):     " << x << endl;

    Tensor W1 = Tensor::random({400, 100}, -0.1, 0.1);
    Tensor z1 = matmul(x, W1);
    cout << "Paso 3 - Después de matmul W1 (1000x100):" << z1 << endl;

    Tensor b1 = Tensor::zeros({1, 100});
    Tensor a1 = z1 + b1;
    cout << "Paso 4 - Después de sumar bias b1:       " << a1 << endl;

    ReLU relu;
    Tensor h1 = a1.apply(relu);
    cout << "Paso 5 - Después de ReLU (1000x100):     " << h1 << endl;

    Tensor W2 = Tensor::random({100, 10}, -0.1, 0.1);
    Tensor z2 = matmul(h1, W2);
    cout << "Paso 6 - Después de matmul W2 (1000x10): " << z2 << endl;

    Tensor b2 = Tensor::zeros({1, 10});
    Tensor a2 = z2 + b2;
    cout << "Paso 7 - Después de sumar bias b2:       " << a2 << endl;

    Sigmoid sigmoid;
    Tensor salida = a2.apply(sigmoid);
    cout << "Paso 8 - Después de Sigmoid (1000x10):   " << salida << endl;

    cout << "\nForma de la salida final: ";
    for (size_t i = 0; i < salida.shape().size(); i++) {
        if (i > 0) cout << "x";
        cout << salida.shape()[i];
    }
    cout << endl;

    return 0;
}
