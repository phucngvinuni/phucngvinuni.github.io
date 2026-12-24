---
layout: page
title: Seeing with Wi-Fi
description: "Two side projects with ordinary home routers: rebuilding a camera view from the signal, and asking a language model to guess what I am doing from the signal alone."
summary: "A camera view rebuilt from the signal of two home routers, and a blind test where a language model guesses my movements from Wi-Fi alone."
cover: assets/img/thumbs/cover-wificam.webp
img: assets/img/thumbs/wifi-full.webp
importance: 0.5
intro: "Two side projects with ordinary home routers. One rebuilds a camera view from the signal. In the other, a language model guesses what I am doing from the signal alone."
category: research
links:
  - name: Post on LinkedIn
    url: https://lnkd.in/p/giU2ZEYZ
card: seeing
---

## A camera view rebuilt from Wi-Fi

<video controls muted playsinline preload="none" width="1280" height="720" poster="{{ '/assets/img/thumbs/wifi-full.webp' | relative_url }}">
  <source src="{{ '/assets/video/wifi_camera_full.mp4' | relative_url }}" type="video/mp4">
</video>

The left picture is a webcam. The right picture is what my model draws from Wi-Fi channel state information (CSI) alone. The webcam was used in training, but the Wi-Fi model never sees a camera image when it runs.

It is a side project I built over a few evenings with two ordinary home routers: two receive antennas, a 40 MHz channel at 5 GHz, and 100 CSI packets per second.

1. An autoencoder learns to compress webcam frames into 32 numbers.
2. A small 1D convolutional network learns to predict those 32 numbers from 1.5 seconds of CSI, and the decoder turns them back into a picture.

The training data is me working at my desk and walking around my room, with no manual labels. The idea is inspired by WiFiCam (Strohmayer et al., ICIP 2024), and this is an independent implementation.

### Does it work?

Partly. It catches that someone is there and how they move, as a rough silhouette.

| Test on held-out minutes                | PSNR        |
| :-------------------------------------- | :---------- |
| My model                                | About 20 dB |
| Always answering with the average frame | 18.4 dB     |

It was tested with one person in one room, and it is far from accurate 3D pose. Working in a new room is a separate problem, and the one [SemPose-Fi](https://phucngvinuni.github.io/SemPose-Fi/) is about.

### What surprised me

I added 7 more hours of training data, mostly me sitting at my desk, and the model got worse. More data did not help when it was more of the same.

## A blind test with a language model

<video controls playsinline preload="none" width="1280" height="720" poster="{{ '/assets/img/thumbs/wifi-blind.webp' | relative_url }}">
  <source src="{{ '/assets/video/wifi_blind_test.mp4' | relative_url }}" type="video/mp4">
</video>

I gave GPT-6.3 Astra the Wi-Fi signal from an AX3000T router, zero-shot, and asked what was happening in the room. The camera footage was shown only after each guess was locked.

| Clip | Guess from Wi-Fi           | What happened                           | Result  |
| :--- | :------------------------- | :-------------------------------------- | :------ |
| 1    | No big movements           | An empty chair                          | Match   |
| 2    | Sitting down and shifting? | I was already seated and moving my feet | Partial |
| 3    | Walking around             | I stood up and came closer              | Partial |

The mean change in the signal was 12 times larger when I stood up than with the empty chair. These are three clips I selected, so this is a demonstration and not a benchmark.
