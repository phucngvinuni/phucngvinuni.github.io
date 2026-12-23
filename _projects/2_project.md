---
layout: page
title: WinCart, a cart that finds the way
description: "Top 20 at the IoT Challenge 2025 by FPT Software and Silicon Labs. A shopping cart with Bluetooth indoor positioning, a voice assistant and a language model that all run on the cart."
intro: "Tell the cart what you need and it shows you the way through the supermarket. It hears you, finds its own position and answers without the internet."
summary: "A shopping cart that finds its way with Bluetooth beacons and answers questions with a language model running on a Raspberry Pi. Top 20 at the 2025 IoT Challenge."
cover: assets/img/thumbs/cover-wincart.webp
img: assets/img/projects/wincart/screen.webp
importance: 3
category: work
script: builds.min.js
facts:
  - name: Competition
    value: IoT Challenge 2025, by FPT Software and Silicon Labs. Top 20
  - name: My part
    value: The indoor positioning, the language model and the software integration
  - name: Built with
    value: Silicon Labs xG26, BG22 and MG21 boards, a Raspberry Pi, TensorFlow Lite, Vosk and llama.cpp
card: wincart
---

<figure class="toy" id="aisles">
  <div class="choice" role="group" aria-label="What are you looking for?"></div>
  <canvas role="img" aria-label="A map of a supermarket with shelves, and the shortest way from the cart to the product"></canvas>
  <figcaption>The map from our demo, with A* search. The way is <output data-out="steps"></output> long, and tinted squares are the ones the search looked at. Pick a product or any square.</figcaption>
</figure>

## Where am I?

Satellite positioning does not work indoors, so five Bluetooth beacons stand on the shelves and a receiver on the cart measures how strong each one is. Turning strength into distance goes wrong between metal shelves. We compare instead.

First we recorded the five strengths at many known places. A small network, trained with a triplet loss, turns each recording into a fingerprint in which neighbouring places look alike. On the cart, a Kalman filter smooths the readings, the same network makes a new fingerprint, and the nearest ones in the database give the position.

{% include photo.liquid src='wincart/boards.webp' w='700' h='330' alt='Three Silicon Labs boards: xG26, MG21 and BG22' caption='The receiver on the cart and the beacons use these boards.' %}

## What did you say?

The cart waits for its wake word, detects when you stop talking, and turns speech into text with Vosk. Then it understands the request and answers aloud.

At first a language model handled every request. Qwen2.5 with half a billion parameters runs on the Raspberry Pi, but it was slow and gave different answers to the same question. So plain patterns now handle simple requests such as “where is the milk”. Only the remaining 20% or so go to the model, which takes 1 to 3 seconds.

{% include photo.liquid src='wincart/screen.webp' w='830' h='490' alt='The cart screen. On the left the assistant says it has highlighted the path to bread. On the right is the map with the path.' caption='The screen on the cart.' %}

## A new store without new code

The map is a grid of aisles and shelves. An editor in the browser exports the grid and the product list as one file, and the cart reads it when it starts.

{% include photo.liquid src='wincart/editor.webp' w='1250' h='540' alt='A web page with a grid of green aisles and pink shelves next to a product list, and the file it exports' caption='The map editor.' %}
