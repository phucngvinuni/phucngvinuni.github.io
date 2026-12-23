---
layout: page
title: Multi-room Wi-Fi testbed
description: "An ongoing capstone that records Wi-Fi channel state information, 3D poses and room scans in several rooms, to measure how pose models generalize to rooms they have not seen."
intro: "My capstone. We record Wi-Fi signals, 3D poses and scans of the rooms, to measure how pose models behave when the room changes."
summary: "My capstone. Our team of four is recording Wi-Fi signals, 3D poses and room scans to measure how pose models behave when the room changes."
importance: 0
category: research
facts:
  - name: My part
    value: I proposed the project and lead the team of four
  - name: Status
    value: In progress at VinUniversity
card: testbed
---

Wi-Fi pose models lose accuracy in new rooms. It is hard to say why, because the rooms in public datasets are not described in detail.

We are building a dataset in which the room is part of the record. For every session we keep the Wi-Fi channel state information, the 3D pose of the person, a 3D scan of the room, and where the transmitter and the receiver stood.

With that we can train on some rooms, test on others, and look at which differences between the rooms make a model fail.
