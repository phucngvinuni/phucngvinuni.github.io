---
layout: page
title: A quadcopter with its own flight controller
description: "Frame, electronics and firmware for a small quadcopter. The flight software is written in C++ for a Teensy 4.1 and runs 400 times a second, with a Madgwick filter and PID control."
intro: "A small quadcopter that we designed, printed, wired and programmed. The flight software is ours too. It is written in C++ and runs 400 times a second on a Teensy 4.1."
summary: "A quadcopter with our own flight controller in C++ on a Teensy 4.1, running at 400 Hz."
cover: assets/img/thumbs/cover-drone.webp
img: assets/img/projects/drone/drone_loop_timing.webp
importance: 5
category: work
script: builds.min.js
facts:
  - name: Course
    value: ELEC3030 Intelligent Physical Systems, VinUniversity
  - name: Team
    value: Le The Doan, Dinh Nguyen Phuong, Vo Viet Duc and Nguyen Hong Phuc
  - name: My part
    value: The flight software, with the main loop and the sensor fusion
card: drone
---

{% include photo.liquid src='drone/drone_loop_timing.webp' w='1280' h='720' alt='A hand tilts a red and blue quadcopter while a laptop shows the same tilt as a drawing' caption='The laptop draws the angle that the drone thinks it has.' %}

## Knowing which way is up

The drone has two sensors for its angle, and both are wrong in their own way. The gyroscope is quick, but its error grows with time. The accelerometer knows where the ground is, but it shakes with the motors.

A Madgwick filter combines them. It follows the gyroscope from moment to moment and lets the accelerometer pull it back slowly. How hard it pulls is one number.

<figure class="toy" id="fusion">
  <canvas class="tall" role="img" aria-label="Four traces of an angle over nine seconds: the true angle, the accelerometer, the gyroscope and the filter"></canvas>
  <label class="range"><span>Trust in the accelerometer</span><input type="range" min="0" max="100" value="22"></label>
  <dl class="readout">
    <div><dt>Average error of the filter</dt><dd data-out="error"></dd></div>
  </dl>
  <figcaption><span class="keys"><b class="key soft">True angle</b> <b class="key charge">Accelerometer</b> <b class="key send">Gyroscope alone</b> <b class="key fresh">Filter</b></span><br>A simplified filter for one angle with made-up sensor errors. Move the slider to the left end and the error grows without limit.</figcaption>
</figure>

{% include photo.liquid src='drone/filter-test.webp' w='716' h='720' alt='Four plots of roll and pitch. A noisy line jumps around a smooth one.' caption='Roll and pitch from the real drone. The smooth lines come from the filter.' %}

## The loop

Every 2.5 milliseconds the software reads the remote control and the motion sensor, runs the filter, and gives the result to three PID controllers for roll, pitch and yaw. Their outputs are mixed into four motor signals. When the throttle is down, the controllers reset and the motors idle.

{% include photo.liquid src='drone/software.webp' w='880' h='500' alt='Flow chart of the main loop: read inputs, sensor fusion, PID control, motor output' caption='The main loop at 400 Hz.' %}

## Three frames

The first frame had no room for the electronics. The second had room and broke, because its walls were 4 mm thick and only 20% filled. The final one is 8 mm thick and 60% filled.

We also compared the printed plastic with carbon fiber in ANSYS. With 20 kg on top of a 2 kg drone, both reach a stress of about 42 MPa. The carbon fiber stretches 50 times less.

{% include photo.liquid src='drone/broken-frame.webp' w='712' h='392' alt='Two green printed frames. The one on the left has lost its side pieces and part of an arm.' caption='The second frame, broken and new.' %}

## Testing

We tested one direction at a time, with the drone held so that it could only turn around one axis.

<div class="photos">
{% include photo.liquid src='drone/pitch-test.webp' w='736' h='650' alt='The quadcopter hangs level on a line in the lab with its propellers spinning' caption='Pitch.' %}
{% include photo.liquid src='drone/yaw-test.webp' w='640' h='360' alt='The quadcopter in the air above a bench with its propellers spinning' caption='Yaw.' %}
</div>
