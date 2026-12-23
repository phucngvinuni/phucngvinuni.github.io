---
layout: page
title: Pictures sent by light
description: "Deep joint source-channel coding over visible light. A neural network sends a handwritten digit as 16 brightness levels of an LED through an 8-bit DAC we built, and a second network recovers it."
intro: "A neural network turns a handwritten digit into 16 brightness levels of an LED. A second network looks at the light and draws the digit again."
summary: "Sends images as light. A neural network drives an LED through a DAC we built, and a second network recovers the picture. You can draw your own."
cover: assets/img/thumbs/vlc.webp
img: assets/img/projects/vlc/vlc_hardware_setup.webp
importance: 4
category: work
script: builds.min.js
links:
  - name: Code
    url: https://github.com/phucngvinuni/DAC-JSCC
  - name: Report (PDF)
    url: /assets/pdf/DAC_JSCC_Project_Report.pdf
facts:
  - name: Course
    value: ELEC4010 Introduction to Microelectronics, VinUniversity, Fall 2025
  - name: Team
    value: Nguyen Hong Phuc and Vo Viet Duc
  - name: My part
    value: The circuit design, the simulation, the neural network and the integration
card: light
---

<figure class="toy" id="light" data-src="{{ '/assets/data/light-link.json' | relative_url }}">
  <div class="link">
    <div>
      <canvas data-part="pad" tabindex="0" role="img" aria-label="A drawing pad. Draw a digit from 0 to 9 with a mouse or a finger."></canvas>
      <span>Draw a digit</span>
    </div>
    <div class="beam"><canvas data-part="beam" role="img" aria-label="A blue LED that sends 16 light levels, one after another"></canvas></div>
    <div>
      <canvas data-part="out" role="img" aria-label="The digit as the receiver draws it"></canvas>
      <span>What arrives</span>
    </div>
  </div>
  <div class="toy-controls">
    <button type="button" class="toggle" data-act="send">Send again</button>
    <button type="button" class="play" data-act="clear">Clear</button>
    <label class="range"><span>Noise, from measured to 8 times stronger</span><input type="range" min="1" max="8" step="0.5" value="1"></label>
  </div>
  <figcaption>This is the network from our repository, running in your browser. The noise comes from readings we took on the real link. Red marks are the levels sent, and blue bars are the readings.</figcaption>
</figure>

## Why not send bits?

A digit of 28 by 28 pixels is 784 bytes. One wrong bit can ruin a pixel, and a bad link can ruin the whole picture. Here the first network squeezes the picture into 16 numbers and each number becomes a brightness. That is 49 times fewer symbols than pixels, and noise only makes the result a little blurrier.

<video controls playsinline preload="none" width="640" height="360" poster="{{ '/assets/img/projects/vlc/vlc_video_poster.webp' | relative_url }}">
  <source src="{{ '/assets/video/vlc_deepjscc_demo.mp4' | relative_url }}" type="video/mp4">
</video>

The real link. The left computer sends and the right one receives. The picture crosses the paper tube as light.

## The hardware

An Arduino sets eight pins. A ladder of 1 kΩ and 2 kΩ resistors turns them into one of 256 voltages, an LM358 buffers it, and a 2N2222 transistor drives a blue LED. A TEMT6000 light sensor sits at the other end of a paper tube that keeps the room light out.

We checked the converter at five codes between 0 and 255. The output was within 0.05 V of the ideal value each time.

<div class="photos">
{% include photo.liquid src='vlc/vlc_hardware_setup.webp' w='797' h='597' alt='Two laptops, an oscilloscope, two breadboards and a paper tube on a lab bench' caption='The link on the bench.' %}
{% include photo.liquid src='vlc/vlc_8bit_dac_schematic.webp' w='945' h='362' alt='Schematic of the resistor ladder, the op-amp and the LED' caption='The 8-bit converter and its buffer.' %}
</div>

## Training through a channel that is not straight

The LED gives almost no light at low codes, climbs in uneven steps and then stops getting brighter. The noise also changes with the brightness. So we measured the whole link thousands of times and kept the 36 codes where the reading rises steadily.

The networks were trained through that measured curve, with noise added. They learned to use only the part of the LED that works.

{% include photo.liquid src='vlc/vlc_transfer_function.webp' w='945' h='557' alt='Sensor reading against converter input. It is flat below 135, rises in steps to 170 and is flat again.' caption='What the sensor reads (up) for each code sent (right). Blue points are single readings.' %}

{% include photo.liquid src='vlc/vlc_mnist_reconstruction.webp' w='945' h='531' alt='Five original digits above the five received ones, and a histogram of the codes used' caption='Digits before and after the trip, and how often each code was used.' %}
