// A small network made of the layers of https://github.com/phucngvinuni/CNNfrom_scratchcpp, for the browser.
// The layers are used as they are. This file only connects them and lets JavaScript call them.
// Build, with the repository next to this one:  sh _room/scratch/build.sh path/to/CNNfrom_scratchcpp
#include <algorithm>

#include "layers/conv_layer.h"
#include "layers/flatten_layer.h"
#include "layers/fully_connected_layer.h"
#include "layers/maxpool_layer.h"
#include "layers/relu_layer.h"
#include "utils/loss.h"

// The header declares this one, and the repository does not define it yet.
std::vector<Tensor>& ConvLayer::getKernels() { return kernels; }

#define JS(name) extern "C" __attribute__((export_name(#name)))

namespace {
constexpr int FILTERS = 6, SECOND = 12;

struct Net {
  ConvLayer conv1{1, FILTERS, 3, 1, 1}, conv2{FILTERS, SECOND, 3, 1, 1};
  ReLULayer relu1, relu2;
  MaxPoolingLayer pool1{2}, pool2{2};
  FlattenLayer flatten;
  FullyConnectedLayer full{SECOND * 7 * 7, 10};
  Tensor last;

  Net() {
    conv1.zero_gradients();
    conv2.zero_gradients();
    full.zero_gradients();
  }
  std::vector<float> forward(const Tensor& image) {
    last = pool2.forward(relu2.forward(conv2.forward(pool1.forward(relu1.forward(conv1.forward(image))))));
    return full.forward(flatten.forward(last));
  }
  void backward(const std::vector<float>& grad) {
    Tensor g = flatten.backward(full.backward(grad), last);
    conv1.backward(relu1.backward(pool1.backward(conv2.backward(relu2.backward(pool2.backward(g))))));
  }
  void update(float rate) {
    conv1.update_weights(rate);
    conv2.update_weights(rate);
    full.update_weights(rate);
  }
};

Net* net = nullptr;
Tensor input(28, 28, 1);
float answer[10];
float filters[FILTERS * 9];
}  // namespace

// Fresh random weights.
JS(create) void create() {
  delete net;
  net = new Net();
}
// Where to write the next picture: 28 by 28 numbers from 0 to 1.
JS(picture) float* picture() { return input.data.data(); }
// One training example, forward and backward. Returns 1 if the guess was right.
JS(learn) int learn(int label) {
  std::vector<float> out = net->forward(input);
  net->backward(Loss::cross_entropy_gradient(out, label));
  return std::max_element(out.begin(), out.end()) - out.begin() == label;
}
JS(update) void update(float rate) { net->update(rate); }
// Reads the picture. Returns ten probabilities.
JS(guess) float* guess() {
  std::vector<float> p = Loss::softmax(net->forward(input));
  std::copy(p.begin(), p.end(), answer);
  return answer;
}
// The weights of the first layer, one 3 by 3 filter after another.
JS(weights) float* weights() {
  std::vector<Tensor>& kernels = net->conv1.getKernels();
  for (int f = 0; f < FILTERS; ++f)
    for (int i = 0; i < 9; ++i) filters[f * 9 + i] = kernels[f].at(i / 3, i % 3, 0);
  return filters;
}
