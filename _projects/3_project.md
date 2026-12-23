---
layout: page
title: Neural networks from scratch
description: "A convolutional network and a feedforward network in C++ that learn to read handwritten digits, without machine learning libraries."
intro: "Two networks in C++ that learn to read handwritten digits, without any machine learning library."
summary: "Two networks in C++ with no machine learning libraries. You can train one in your browser. The orange digits are the ones it got wrong after a few seconds."
cover: assets/img/thumbs/cover-scratch.webp
tone: own
img: assets/img/thumbs/cover-scratch.webp
importance: 7
category: work
links:
  - name: Convolutional network
    url: https://github.com/phucngvinuni/CNNfrom_scratchcpp
  - name: Feedforward network
    url: https://github.com/phucngvinuni/NeuralNetworkCppfromScratch
card: scratch
script: learn.min.js
---

I wanted to know what a framework does for me, so I wrote it myself.

The convolutional network has its own tensor class, convolution, max pooling and fully connected layers, softmax and cross-entropy. Every layer computes its own gradients, and the training loop updates the weights with them. It trains on the MNIST digits.

<figure id="learn" class="toy" data-wasm-src="{{ '/assets/js/scratch.wasm' | relative_url | bust_file_cache }}" data-digits-src="{{ '/assets/data/digits.webp' | relative_url | bust_file_cache }}" data-labels-src="{{ '/assets/data/digits.json' | relative_url | bust_file_cache }}">
  <h2>Watch it learn</h2>
  <div class="learn">
    <div class="lesson">
      <div>
        <canvas data-part="now" role="img" aria-label="The digit it is learning from"></canvas>
        <span>This digit</span>
      </div>
      <div>
        <canvas data-part="filters" role="img" aria-label="The six filters of the first layer, 3 by 3 weights each"></canvas>
        <span>Its first six filters</span>
      </div>
      <canvas data-part="curve" role="img" aria-label="Share of right guesses against the number of digits it has seen"></canvas>
    </div>
    <div class="reading">
      <canvas data-part="pad" role="img" aria-label="Draw a digit here with the mouse or a finger"></canvas>
      <ol data-part="bars" start="0" aria-hidden="true"><li></li><li></li><li></li><li></li><li></li><li></li><li></li><li></li><li></li><li></li></ol>
      <p data-out="guess" aria-live="polite"></p>
    </div>
  </div>
  <div class="toy-controls">
    <button type="button" class="toggle" data-part="go">Start training</button>
    <button type="button" class="play" data-part="over">Start over</button>
    <button type="button" class="play" data-part="clear">Clear my digit</button>
    <output data-out="seen"></output>
  </div>
  <p class="toy-text" data-out="text" aria-live="polite">Loading the network.</p>
  <figcaption>These are the C++ layers from the repository, compiled for the browser. The network is smaller than the one there, so that it learns in seconds. The digits are from <a href="https://en.wikipedia.org/wiki/MNIST_database">MNIST</a>, by Yann LeCun, Corinna Cortes and Christopher Burges.</figcaption>
</figure>

The feedforward network came first. It uses Eigen for the matrices and does the rest by hand, forward and backward. Its README explains the math in Vietnamese.
