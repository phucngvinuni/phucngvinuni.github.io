---
layout: page
title: A 1.8 GHz rat-race coupler
description: "A hybrid ring coupler on Rogers Kappa 438, designed, simulated in HFSS, fabricated and measured with a network analyzer, a signal generator and a spectrum analyzer."
intro: "A ring of copper that splits a radio signal in two. The halves come out in step or exactly opposed, depending on where the signal goes in. We designed it, simulated it, had it made and measured it."
summary: "A 1.8 GHz microwave coupler, designed, simulated, made and measured twice, because the first measurement was wrong."
cover: assets/img/thumbs/cover-coupler.webp
tone: light
img: assets/img/projects/rf-coupler/board.webp
importance: 6
category: work
script: builds.min.js
facts:
  - name: Course
    value: ELEC3020 Electromagnetic Fields and Waves, VinUniversity
  - name: Team
    value: Le Quang Nhat and Nguyen Hong Phuc
  - name: My part
    value: The field simulation, the measurements and the phase check
card: coupler
---

<figure class="toy" id="ring">
  <div class="toy-controls">
    <div class="choice" role="group" aria-label="Where the signal goes in">
      <button type="button" data-port="1" aria-pressed="true">Into port 1</button>
      <button type="button" data-port="4" aria-pressed="false">Into port 4</button>
      <button type="button" data-port="2" aria-pressed="false">Into port 2</button>
      <button type="button" data-port="3" aria-pressed="false">Into port 3</button>
    </div>
  </div>
  <canvas role="img" aria-label="Waves running round a ring with four ports, and the power at each port against frequency"></canvas>
  <label class="range"><span>Frequency: <output data-out="ghz"></output></span><input type="range" min="1.2" max="2.4" step="0.01" value="1.8"></label>
  <dl class="readout ports">
    <div><dt>Port 1</dt><dd data-out="p1"></dd></div>
    <div><dt>Port 2</dt><dd data-out="p2"></dd></div>
    <div><dt>Port 3</dt><dd data-out="p3"></dd></div>
    <div><dt>Port 4</dt><dd data-out="p4"></dd></div>
  </dl>
  <figcaption>An ideal ring without losses, calculated from the four line lengths. Orange and blue are opposite signs. Each number is the power that leaves a port, relative to the power going in.</figcaption>
</figure>

## How a ring can split a signal

The ring is one and a half wavelengths around at 1.8 GHz. A signal that enters at port 1 reaches ports 2 and 3 after a quarter of a wave, so both halves come out in step. It reaches port 4 along two paths that differ by half a wave, and there it cancels itself.

Enter at port 4 instead and one half travels a quarter of a wave while the other travels three quarters. Now the halves come out with opposite signs, and port 1 gets nothing.

## The design

The board is Rogers Kappa 438, 0.762 mm thick with a relative permittivity of 4.35. The four feed lines are 1.43 mm wide for 50 Ω. The ring is 0.74 mm wide for 70.7 Ω, with a mean radius of 22.77 mm.

In the HFSS simulation both outputs sit at −3.2 dB, and the reflection falls below −39 dB at its best point, close to 1.77 GHz.

<div class="photos">
{% include photo.liquid src='rf-coupler/board.webp' w='480' h='385' alt='A pentagonal white board with a thin copper ring and four gold connectors, numbered 2, 1, 3 and 4' caption='The finished board with its four ports.' %}
{% include photo.liquid src='rf-coupler/simulation.webp' w='1242' h='498' alt='Four simulated curves against frequency, two flat near minus 3 decibels and two with a deep dip near 1.8 gigahertz' caption='Simulated reflection (red), the two outputs (green and blue) and the isolated port (orange).' %}
</div>

## Measuring it twice

On the network analyzer the reflection at port 1 was −13.5 dB at 1.8 GHz. The outputs looked too weak. Theory says they should be 3 dB down, and we read 5 to 6 dB. The long cables could not be calibrated out, so the missing power might have been lost in them.

So we measured again with a signal generator and a spectrum analyzer. We measured the cable alone first, which cost 2.16 dB, and took that away. The answer was 3.38 dB, only 0.37 dB more than a perfect split.

The two outputs should also be in step. Their measured phases were 64.142° and 63.801°, a difference of 0.341°.

<div class="photos">
{% include photo.liquid src='rf-coupler/vna-s11.webp' w='505' h='360' alt='Network analyzer screen with a yellow trace. Marker 1 reads minus 13.455 decibels at 1.8 gigahertz.' caption='Reflection at port 1 on the network analyzer.' %}
{% include photo.liquid src='rf-coupler/bench.webp' w='1062' h='262' alt='A signal generator and a spectrum analyzer on a bench with the board between them' caption='The second measurement, with a signal generator on the left and a spectrum analyzer on the right.' %}
</div>
