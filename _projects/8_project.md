---
layout: page
title: Multi-room Wi-Fi testbed
description: "An ongoing capstone that records Wi-Fi channel state information, 3D poses and room scans in several rooms, to measure how pose models generalize to rooms they have not seen."
intro: "My capstone. We record Wi-Fi signals, 3D poses and scans of the rooms, to measure how pose models behave when the room changes."
summary: "My capstone. Our team of four is recording Wi-Fi signals, 3D poses and room scans to measure how pose models behave when the room changes."
importance: 0
category: research
cover: assets/img/thumbs/cover-testbed.webp
tone: light
img: assets/img/thumbs/cover-testbed.webp
facts:
  - name: My part
    value: I proposed the project and lead the team of four
  - name: Status
    value: In progress at VinUniversity
card: testbed
script: testbed.min.js
---

Wi-Fi pose models lose accuracy in new rooms. It is hard to say why, because the rooms in public datasets are not described in detail.

We are building a dataset in which the room is part of the record. For every session we keep the Wi-Fi channel state information, the 3D pose of the person, a 3D scan of the room, and where the transmitter and the receiver stood.

<figure id="session" class="toy">
  <div class="row-of-controls">
    <div class="choice" data-part="rooms" role="group" aria-label="Room">
      <button type="button" data-value="lab" aria-pressed="true">Lab</button>
      <button type="button" data-value="bedroom" aria-pressed="false">Bedroom</button>
      <button type="button" data-value="corridor" aria-pressed="false">Corridor</button>
    </div>
    <button type="button" class="play" hidden>Pause</button>
  </div>
  <div class="session-view">
    <canvas tabindex="0" role="img" aria-label="A room as a cloud of scanned points. A skeleton walks through it between a Wi-Fi transmitter and a receiver. Drag, or use the arrow keys, to look around."></canvas>
    <b class="pin">Transmitter</b>
    <b class="pin">Receiver</b>
  </div>
  <canvas data-part="strip" role="img" aria-label="Wi-Fi signal over time, one row per subcarrier"></canvas>
  <fieldset data-part="kept">
    <legend>What one session keeps</legend>
    <label><input type="checkbox" name="signal" checked> Wi-Fi signal</label>
    <label><input type="checkbox" name="pose" checked> 3D pose</label>
    <label><input type="checkbox" name="scan" checked> Room scan</label>
    <label><input type="checkbox" name="routers" checked> Router positions</label>
  </fieldset>
  <figcaption>Switch off the room scan and the router positions to see what is left when a dataset only has signals and poses. This is one of the simulated rooms of this site, not a recording.</figcaption>
</figure>

With that we can train on some rooms, test on others, and look at which differences between the rooms make a model fail.
