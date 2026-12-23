---
layout: page
title: Thermal fall detection on a Jetson Orin
description: "Internship project at the HKU AIoT Lab. A fall detector that sees only heat, running live at 20.8 frames per second on a Jetson Orin, with a new dataset of 91,800 thermal frames."
intro: "My internship project at the HKU AIoT Lab. The detector sees only heat, so there are no faces in its pictures. I made it run live on a small computer and stop raising alarms in empty rooms."
summary: "My internship project at the HKU AIoT Lab. It runs at 20.8 frames per second on a Jetson Orin. One line of preprocessing caused most of its false alarms."
cover: assets/img/thumbs/cover-fall.webp
img: assets/img/projects/fall-detection/thermal_fall_cover.webp
importance: 1
category: research
script: builds.min.js
links:
  - name: Final report (PDF)
    url: /assets/pdf/Thermal_Fall_Detection_Report.pdf
  - name: TaFall, the base system
    url: https://arxiv.org/abs/2604.09693
facts:
  - name: Where
    value: HKU AIoT Lab, with Prof. Chenshu Wu, Dr. Xie Zhang and Chengxiao Li
  - name: My part
    value: The live software, a new dataset and the person detector
  - name: Hardware
    value: Jetson Orin and a thermal sensor of 80 by 62 pixels, about $18 in parts
card: fall
---

<video controls playsinline preload="none" width="1200" height="480" poster="{{ '/assets/img/projects/fall-detection/demo_poster.webp' | relative_url }}">
  <source src="{{ '/assets/video/thermal_fall_detection_demo.mp4' | relative_url }}" type="video/mp4">
</video>

The color picture is only there for comparison. The system uses the thermal one.

## The problem

Between 28 and 35% of people over 65 fall at least once a year. Most falls happen in bedrooms and bathrooms, where nobody wants a camera. A thermal sensor works in the dark and cannot tell who is in the room.

The lab's system, TaFall, follows a person's balance in the thermal picture and decides whether they are falling. The balance model is the lab's work. I worked on what surrounds it: the software that runs it live, and the person detector at its first stage.

## One line caused most of the false alarms

The first detector fired on 40.7% of frames with nobody in them. Three rounds of retraining with more data only brought that to 34.3%.

The cause was in the preprocessing. The code clipped every temperature to between 20 and 30 °C, so a body at 32 °C and a cool hand at 18 °C lost their contrast before the network saw them. Widening the range to 15 to 37 °C brought the false alarms down to 3.6%.

<figure class="toy" id="clip">
  <div class="clip-view">
    <canvas data-part="view" role="img" aria-label="A made-up thermal frame of a person beside a warm laptop"></canvas>
    <div>
      <canvas data-part="hist" role="img" aria-label="Histogram of the temperatures in the frame"></canvas>
      <div class="choice" role="group" aria-label="Clip range">
        <button type="button" data-range="20,30" aria-pressed="true">Original, 20 to 30</button>
        <button type="button" data-range="15,37" aria-pressed="false">Fixed, 15 to 37</button>
      </div>
      <label class="range"><span>Coldest: <output data-out="low"></output></span><input data-part="low" type="range" min="12" max="24" value="20"></label>
      <label class="range"><span>Warmest: <output data-out="high"></output></span><input data-part="high" type="range" min="26" max="40" value="30"></label>
      <dl class="readout">
        <div><dt>Pixels flattened</dt><dd data-out="lost"></dd></div>
        <div><dt>False alarms, empty rooms</dt><dd data-out="rate"></dd></div>
      </dl>
    </div>
  </div>
  <figcaption>With the original range the head, the chest and a warm laptop turn into the same white patch. The frame is drawn for this page. The two false-alarm rates are measured, on 91,800 real frames.</figcaption>
</figure>

| Detector version | What changed                                                              | False alarms, empty frames |
| :--------------- | :------------------------------------------------------------------------ | :------------------------- |
| v1               | First version                                                             | 40.7%                      |
| v3               | More data and training                                                    | 34.3%                      |
| v4               | Clip range from 20–30 to 15–37 °C                                         | 3.6%                       |
| v4 full          | The whole network trained on all 45 sessions                              | 1.5%                       |
| v4 augmented     | Also trained for differences between sensors. This one runs on the Jetson | 4.1%                       |

F1 for one person rose from 0.688 to 0.749 over the same versions. The test frames come from the same recordings as the training frames, so these numbers are an upper bound. Testing on whole unseen sessions comes next.

{% include photo.liquid src='fall-detection/temp_distribution.webp' w='1400' h='834' alt='Two curves of pixel temperature. Background peaks near 20 degrees, people spread from 18 to 32 degrees.' caption='Pixel temperatures in the dataset. People reach past 30 °C, where the old range ended.' %}

## From a laggy demo to a live view

The first version ran at about 12 frames per second, and the picture was about 3 seconds old. Four changes made it live, and none of them touched the trained weights.

| Change                                | Before         | After                         |
| :------------------------------------ | :------------- | :---------------------------- |
| Frames in each decision               | 40             | 20                            |
| How often it decides                  | Every frame    | Every 4th frame               |
| Features of frames it has seen before | Computed again | Kept, so 4 encodes and not 20 |
| Number format                         | 32-bit         | 16-bit                        |

It now runs at 20.8 frames per second, and the picture is less than 0.3 seconds behind on the local network. Over an SSH tunnel it was still 2 seconds behind, so the last part of the delay was in the connection and not in the model. You can [move the window yourself]({{ '/research/#reuse' | relative_url }}).

## 91,800 frames without drawing a box

I recorded 45 sessions with a color camera next to the thermal sensor. Sixteen have two or three people in them, and nine have nobody.

An ordinary pose detector finds the person in the color picture, and the box is projected into the thermal one. If the warmest point inside a box is below 24 °C there cannot be a person in it, so the box is thrown away. The sessions with nobody are labelled as empty, so the network learns what an empty room looks like.

{% include photo.liquid src='fall-detection/labeled-rows.webp' w='1690' h='222' alt='Six thermal frames with a green box around each person' caption='Boxes made by the pipeline, checked by eye.' %}

## Two sensors of the same model disagree

The sensor on the Jetson read 1.07 °C warmer than the one I recorded with, over 99.7% of its pixels. Without a correction, every threshold in the system would be off by a degree.

## Where it still fails

With two people in view F1 is 0.388, and with three it is 0.230. The detector answers on a grid of 16 by 20 cells, so people who stand close together merge into one. More data will not fix that. A finer grid might.

Thank you to Prof. Chenshu Wu, Dr. Xie Zhang and Chengxiao Li for their guidance.
