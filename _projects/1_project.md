---
layout: page
title: Smart marine aquaculture, Nha Trang
description: "Water-quality sensors, underwater cameras and hydrophones for fish farms, taken from tanks in Hanoi to floating cages near Nha Trang in four field deployments."
intro: "Water sensors, underwater cameras and hydrophones for fish farms. In a year they went from tanks in Hanoi to floating cages at sea."
summary: "Water-quality probes, underwater cameras and hydrophones, tested in four stages from a lab in Hanoi to sea cages near Nha Trang."
cover: assets/img/thumbs/nha-phu.webp
img: assets/img/projects/smart-aquaculture/smart-marine-aquaculture.webp
importance: 2
category: research
links:
  - name: Case study by Minh-Hoang Pham
    url: https://hoang-pm-7604119.github.io/myself/projects/smart-marine-aquaculture/
  - name: Code of an early sensor node
    url: https://github.com/korobn0608/aquasense
facts:
  - name: When
    value: February 2025 to now
  - name: My part
    value: Research assistant, and lead of a $3,500 student grant
  - name: Partners
    value: GREEN-X Center at VinUniversity, Vietnam National University of Agriculture, Research Institutes for Aquaculture No. 1 and No. 3
card: aquaculture
---

<video controls muted playsinline preload="none" width="1280" height="720" poster="{{ '/assets/img/projects/smart-aquaculture/setup-nha-phu-bay-poster.webp' | relative_url }}">
  <source src="https://hoang-pm-7604119.github.io/myself/videos/projects/smart-aquaculture/setup-nha-phu-bay.mp4" type="video/mp4">
</video>

Setting up the station on the cages in Nha Phu Bay.

## What it measures

A fish farmer wants to know if the water is safe and if the fish are eating. The station follows five things in the water: dissolved oxygen, pH, temperature, salinity and turbidity. Cameras under water watch the fish, and hydrophones listen to them feed.

The sea makes this hard. Algae and barnacles grow over lenses and probes, salt gets into everything, and there is no power socket.

## From tanks to the sea

### 1. Hanoi, May 2025

We started in the tanks of the Vietnam National University of Agriculture. Good probes are expensive, so one set serves several tanks. A box of valves brings water from one tank at a time to a single chamber and rinses it with fresh water in between.

<div class="photos">
{% include photo.liquid src='smart-aquaculture/stage1-vnua-lab-testing.webp' w='1400' h='788' alt='Six blue tanks with tubes and cables at night' caption='The tanks in Hanoi.' %}
{% include photo.liquid src='smart-aquaculture/stage1-vnua-sensor-manifold.webp' w='788' h='1400' alt='A plastic box full of valves, pipes and wires' caption='The valve box.' %}
</div>

### 2. Hai Phong, August 2025

Next came the concrete raceways of the Research Institute for Aquaculture No. 1. We tested the camera stream and the watertight cables, and found electrical noise that came from the big aerators.

<div class="photos">
{% include photo.liquid src='smart-aquaculture/stage2-ria1-indoor-aquaculture.webp' w='1400' h='788' alt='A green indoor fish tank with probes hanging in it' caption='A raceway with probes and a camera above.' %}
{% include photo.liquid src='smart-aquaculture/stage2-ria1-circuit-inspection.webp' w='1400' h='788' alt='Three team members look into an open box of electronics beside a pond' caption='Checking the electronics beside a pond.' %}
</div>

### 3. Nha Phu Bay, March 2026

Then open water. The station stands on a floating wooden platform. Two solar panels and a LiFePO4 battery keep it running, and it sends its readings to shore over 4G.

<div class="photos">
{% include photo.liquid src='smart-aquaculture/stage3-nhaphu-floating-cages.webp' w='1400' h='788' alt='A solar-powered box on a floating platform between fish cages' caption='The station at sea.' %}
{% include photo.liquid src='smart-aquaculture/stage3-nhaphu-team-deployment.webp' w='1400' h='788' alt='Three team members with thumbs up behind the solar panels' caption='Part of the team, at sea.' %}
</div>

### 4. Nha Trang, May 2026

The newest station watches the large round tanks of the Research Institute for Aquaculture No. 3. It adds hydrophones, so that we can compare the sound of feeding with the state of the water.

<div class="photos">
{% include photo.liquid src='smart-aquaculture/stage4-ria3-tank-overview.webp' w='1400' h='788' alt='Round outdoor tanks seen from above, with the VinUniversity box in front' caption='The round tanks.' %}
{% include photo.liquid src='smart-aquaculture/stage4-ria3-system-assembly.webp' w='788' h='1400' alt='A team member wires a box of electronics on the ground' caption='Putting the box together.' %}
</div>

## Papers on the same theme

I also write about this: how to send only the parts of an underwater picture that matter, how to tell similar species apart, and how farms can go from watching to deciding. They are on the [publications page]({{ '/publications/' | relative_url }}) under Aquaculture.

## Team

Led by Prof. Van-Dinh Nguyen and Prof. Cuong D. Do, with Dinh Van Dung as co-lead. Minh-Hoang Pham is the technical lead. Phan Tuan Khoi, Nguyen Thanh Trung, Trinh Cong Son, Nguyen Xuan Quyen and I are research assistants.
