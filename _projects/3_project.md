---
layout: page
title: Neural networks from scratch
description: "A convolutional network and a feedforward network in C++ that learn to read handwritten digits, without machine learning libraries."
intro: "Two networks in C++ that learn to read handwritten digits, without any machine learning library."
summary: "A convolutional network and a feedforward network in C++ that read handwritten digits, with no machine learning libraries."
img: assets/img/projects/nn_scratch.webp
importance: 7
category: work
links:
  - name: Convolutional network
    url: https://github.com/phucngvinuni/CNNfrom_scratchcpp
  - name: Feedforward network
    url: https://github.com/phucngvinuni/NeuralNetworkCppfromScratch
card: scratch
---

I wanted to know what a framework does for me, so I wrote it myself.

The convolutional network has its own tensor class, convolution, max pooling and fully connected layers, softmax and cross-entropy. Every layer computes its own gradients, and the training loop updates the weights with them. It trains on the MNIST digits.

The feedforward network came first. It uses Eigen for the matrices and does the rest by hand, forward and backward. Its README explains the math in Vietnamese.
