#include "tensor.h"
#include <stdexcept>
#include <cmath>
#include <cstdlib>
#include <iomanip>
using namespace std;

Tensor::Tensor() : data(nullptr), total_(0) {}

Tensor::Tensor(const vector<size_t>& shape, const vector<double>& values)
    : shape_(shape), total_(1) {
    if (shape.size() > 3)
        throw invalid_argument("El tensor no puede tener más de 3 dimensiones");
    for (size_t i = 0; i < shape.size(); i++)
        total_ *= shape[i];
    if (values.size() != total_)
        throw invalid_argument("El tamaño de values no coincide con las dimensiones");
    data = new double[total_];
    for (size_t i = 0; i < total_; i++)
        data[i] = values[i];
}

Tensor::Tensor(const Tensor& other) : shape_(other.shape_), total_(other.total_) {
    if (total_ > 0) {
        data = new double[total_];
        for (size_t i = 0; i < total_; i++)
            data[i] = other.data[i];
    } else {
        data = nullptr;
    }
}

Tensor::Tensor(Tensor&& other) noexcept
    : data(other.data), shape_(move(other.shape_)), total_(other.total_) {
    other.data = nullptr;
    other.total_ = 0;
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this == &other) return *this;
    delete[] data;
    shape_ = other.shape_;
    total_ = other.total_;
    if (total_ > 0) {
        data = new double[total_];
        for (size_t i = 0; i < total_; i++)
            data[i] = other.data[i];
    } else {
        data = nullptr;
    }
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this == &other) return *this;
    delete[] data;
    data = other.data;
    shape_ = move(other.shape_);
    total_ = other.total_;
    other.data = nullptr;
    other.total_ = 0;
    return *this;
}

Tensor::~Tensor() {
    delete[] data;
}

Tensor Tensor::zeros(const vector<size_t>& shape) {
    size_t total = 1;
    for (size_t i = 0; i < shape.size(); i++) total *= shape[i];
    return Tensor(shape, vector<double>(total, 0.0));
}

Tensor Tensor::ones(const vector<size_t>& shape) {
    size_t total = 1;
    for (size_t i = 0; i < shape.size(); i++) total *= shape[i];
    return Tensor(shape, vector<double>(total, 1.0));
}

Tensor Tensor::random(const vector<size_t>& shape, double min, double max) {
    size_t total = 1;
    for (size_t i = 0; i < shape.size(); i++) total *= shape[i];
    vector<double> values(total);
    for (size_t i = 0; i < total; i++)
        values[i] = min + (double)rand() / RAND_MAX * (max - min);
    return Tensor(shape, values);
}

Tensor Tensor::arange(int start, int end) {
    vector<double> values;
    for (int i = start; i < end; i++)
        values.push_back((double)i);
    return Tensor({(size_t)(end - start)}, values);
}

Tensor Tensor::view(const vector<size_t>& new_shape) {
    if (new_shape.size() > 3)
        throw invalid_argument("El tensor no puede tener más de 3 dimensiones");
    size_t new_total = 1;
    for (size_t i = 0; i < new_shape.size(); i++) new_total *= new_shape[i];
    if (new_total != total_)
        throw invalid_argument("El número de elementos no coincide para view");
    Tensor result;
    result.shape_ = new_shape;
    result.total_ = total_;
    result.data = data;
    data = nullptr;
    total_ = 0;
    shape_.clear();
    return result;
}

Tensor Tensor::unsqueeze(size_t dim) {
    if (shape_.size() >= 3)
        throw invalid_argument("El tensor ya tiene 3 dimensiones, no se puede hacer unsqueeze");
    if (dim > shape_.size())
        throw invalid_argument("Posición inválida para unsqueeze");
    vector<size_t> new_shape = shape_;
    new_shape.insert(new_shape.begin() + dim, 1);
    Tensor result;
    result.shape_ = new_shape;
    result.total_ = total_;
    result.data = data;
    data = nullptr;
    total_ = 0;
    shape_.clear();
    return result;
}

Tensor Tensor::apply(const TensorTransform& transform) const {
    return transform.apply(*this);
}

Tensor Tensor::operator+(const Tensor& other) const {
    if (shape_ == other.shape_) {
        vector<double> values(total_);
        for (size_t i = 0; i < total_; i++)
            values[i] = data[i] + other.data[i];
        return Tensor(shape_, values);
    }
    if (shape_.size() == 2 && other.shape_.size() == 2 &&
        shape_[1] == other.shape_[1] && other.shape_[0] == 1) {
        vector<double> values(total_);
        for (size_t i = 0; i < shape_[0]; i++)
            for (size_t j = 0; j < shape_[1]; j++)
                values[i * shape_[1] + j] = data[i * shape_[1] + j] + other.data[j];
        return Tensor(shape_, values);
    }
    if (shape_.size() == 2 && other.shape_.size() == 2 &&
        shape_[1] == other.shape_[1] && shape_[0] == 1) {
        vector<double> values(other.total_);
        for (size_t i = 0; i < other.shape_[0]; i++)
            for (size_t j = 0; j < other.shape_[1]; j++)
                values[i * other.shape_[1] + j] = data[j] + other.data[i * other.shape_[1] + j];
        return Tensor(other.shape_, values);
    }
    throw invalid_argument("Las dimensiones no son compatibles para la suma");
}

Tensor Tensor::operator-(const Tensor& other) const {
    if (shape_ != other.shape_)
        throw invalid_argument("Las dimensiones no son compatibles para la resta");
    vector<double> values(total_);
    for (size_t i = 0; i < total_; i++)
        values[i] = data[i] - other.data[i];
    return Tensor(shape_, values);
}

Tensor Tensor::operator*(const Tensor& other) const {
    if (shape_ != other.shape_)
        throw invalid_argument("Las dimensiones no son compatibles para la multiplicación");
    vector<double> values(total_);
    for (size_t i = 0; i < total_; i++)
        values[i] = data[i] * other.data[i];
    return Tensor(shape_, values);
}

Tensor Tensor::operator*(double scalar) const {
    vector<double> values(total_);
    for (size_t i = 0; i < total_; i++)
        values[i] = data[i] * scalar;
    return Tensor(shape_, values);
}

Tensor Tensor::concat(const vector<Tensor>& tensors, size_t dim) {
    if (tensors.empty())
        throw invalid_argument("La lista de tensores está vacía");
    size_t ndim = tensors[0].shape_.size();
    if (dim >= ndim)
        throw invalid_argument("Dimensión de concatenación inválida");
    for (size_t t = 1; t < tensors.size(); t++) {
        if (tensors[t].shape_.size() != ndim)
            throw invalid_argument("Los tensores deben tener el mismo número de dimensiones");
        for (size_t d = 0; d < ndim; d++) {
            if (d != dim && tensors[t].shape_[d] != tensors[0].shape_[d])
                throw invalid_argument("Las dimensiones no son compatibles para concat");
        }
    }
    vector<size_t> new_shape = tensors[0].shape_;
    for (size_t t = 1; t < tensors.size(); t++)
        new_shape[dim] += tensors[t].shape_[dim];
    size_t new_total = 1;
    for (size_t d = 0; d < ndim; d++) new_total *= new_shape[d];
    vector<double> values(new_total);
    if (ndim == 1) {
        size_t off = 0;
        for (size_t t = 0; t < tensors.size(); t++) {
            for (size_t i = 0; i < tensors[t].shape_[0]; i++)
                values[off + i] = tensors[t].data[i];
            off += tensors[t].shape_[0];
        }
    } else if (ndim == 2) {
        if (dim == 0) {
            size_t off = 0;
            for (size_t t = 0; t < tensors.size(); t++) {
                size_t rows = tensors[t].shape_[0], cols = tensors[t].shape_[1];
                for (size_t i = 0; i < rows; i++)
                    for (size_t j = 0; j < cols; j++)
                        values[(off + i) * new_shape[1] + j] = tensors[t].data[i * cols + j];
                off += rows;
            }
        } else {
            size_t off = 0;
            for (size_t t = 0; t < tensors.size(); t++) {
                size_t rows = tensors[t].shape_[0], cols = tensors[t].shape_[1];
                for (size_t i = 0; i < rows; i++)
                    for (size_t j = 0; j < cols; j++)
                        values[i * new_shape[1] + off + j] = tensors[t].data[i * cols + j];
                off += cols;
            }
        }
    } else {
        size_t off = 0;
        for (size_t t = 0; t < tensors.size(); t++) {
            size_t d0 = tensors[t].shape_[0], d1 = tensors[t].shape_[1], d2 = tensors[t].shape_[2];
            for (size_t i = 0; i < d0; i++) {
                for (size_t j = 0; j < d1; j++) {
                    for (size_t k = 0; k < d2; k++) {
                        size_t src = i * d1 * d2 + j * d2 + k;
                        size_t di = (dim == 0) ? off + i : i;
                        size_t dj = (dim == 1) ? off + j : j;
                        size_t dk = (dim == 2) ? off + k : k;
                        values[di * new_shape[1] * new_shape[2] + dj * new_shape[2] + dk] = tensors[t].data[src];
                    }
                }
            }
            if (dim == 0) off += d0;
            else if (dim == 1) off += d1;
            else off += d2;
        }
    }
    return Tensor(new_shape, values);
}

Tensor dot(const Tensor& a, const Tensor& b) {
    if (a.total_ != b.total_)
        throw invalid_argument("Los tensores deben tener el mismo número de elementos para dot");
    double result = 0.0;
    for (size_t i = 0; i < a.total_; i++)
        result += a.data[i] * b.data[i];
    return Tensor({1}, {result});
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.shape_.size() != 2 || b.shape_.size() != 2)
        throw invalid_argument("matmul requiere tensores 2D");
    if (a.shape_[1] != b.shape_[0])
        throw invalid_argument("Las dimensiones no son compatibles para matmul");
    size_t m = a.shape_[0];
    size_t k = a.shape_[1];
    size_t n = b.shape_[1];
    vector<double> values(m * n, 0.0);
    for (size_t i = 0; i < m; i++)
        for (size_t p = 0; p < k; p++)
            for (size_t j = 0; j < n; j++)
                values[i * n + j] += a.data[i * k + p] * b.data[p * n + j];
    return Tensor({m, n}, values);
}

ostream& operator<<(ostream& os, const Tensor& t) {
    os << "Tensor(";
    for (size_t i = 0; i < t.shape_.size(); i++) {
        if (i > 0) os << "x";
        os << t.shape_[i];
    }
    os << ") [";
    size_t show = (t.total_ < 6) ? t.total_ : 6;
    for (size_t i = 0; i < show; i++) {
        if (i > 0) os << ", ";
        os << fixed << setprecision(4) << t.data[i];
    }
    if (t.total_ > 6) os << ", ...";
    os << "]";
    return os;
}

Tensor ReLU::apply(const Tensor& t) const {
    vector<double> values(t.numel());
    for (size_t i = 0; i < t.numel(); i++)
        values[i] = (t.at(i) > 0.0) ? t.at(i) : 0.0;
    return Tensor(t.shape(), values);
}

Tensor Sigmoid::apply(const Tensor& t) const {
    vector<double> values(t.numel());
    for (size_t i = 0; i < t.numel(); i++)
        values[i] = 1.0 / (1.0 + exp(-t.at(i)));
    return Tensor(t.shape(), values);
}
