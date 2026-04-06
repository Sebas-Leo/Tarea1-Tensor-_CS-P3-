#pragma once
#include <vector>
#include <iostream>
using namespace std;

class Tensor;

class TensorTransform {
public:
    virtual Tensor apply(const Tensor& t) const = 0;
    virtual ~TensorTransform() = default;
};

class Tensor {
    friend Tensor dot(const Tensor& a, const Tensor& b);
    friend Tensor matmul(const Tensor& a, const Tensor& b);
    friend ostream& operator<<(ostream& os, const Tensor& t);

    double* data;
    vector<size_t> shape_;
    size_t total_;

    Tensor();

public:
    Tensor(const vector<size_t>& shape, const vector<double>& values);
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    static Tensor zeros(const vector<size_t>& shape);
    static Tensor ones(const vector<size_t>& shape);
    static Tensor random(const vector<size_t>& shape, double min, double max);
    static Tensor arange(int start, int end);
    static Tensor concat(const vector<Tensor>& tensors, size_t dim);

    Tensor view(const vector<size_t>& new_shape);
    Tensor unsqueeze(size_t dim);
    Tensor apply(const TensorTransform& transform) const;

    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator*(double scalar) const;

    const vector<size_t>& shape() const { return shape_; }
    size_t ndim() const { return shape_.size(); }
    size_t numel() const { return total_; }
    double at(size_t i) const { return data[i]; }
};

class ReLU : public TensorTransform {
public:
    Tensor apply(const Tensor& t) const override;
};

class Sigmoid : public TensorTransform {
public:
    Tensor apply(const Tensor& t) const override;
};
