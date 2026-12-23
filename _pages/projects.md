---
layout: site
title: Projects
permalink: /projects/
description: "Wi-Fi sensing, thermal fall detection, sensors on sea cages, visible-light links and a quadcopter, built by Nguyen Hong Phuc and his teams."
nav: true
nav_order: 3
card: projects
---

{% capture says %}<p>Systems I have built, alone or with a team. Some of them got wet.</p>{% endcapture %}
{% include page_head.liquid pose='build' w='336' title='Projects' text=says %}

<section aria-labelledby="research">
  <h2 id="research">Research systems</h2>
  <div class="project-rows">
    {% assign research = site.projects | where: 'category', 'research' | sort: 'importance' %}
    {% for project in research %}
      {% include project_row.liquid project=project %}
    {% endfor %}
  </div>
</section>

<section aria-labelledby="courses">
  <h2 id="courses">Course and competition builds</h2>
  <div class="project-grid">
    {% assign builds = site.projects | where: 'category', 'work' | sort: 'importance' %}
    {% for project in builds %}
      {% include project_row.liquid project=project %}
    {% endfor %}
  </div>
</section>

<section class="record" aria-labelledby="try">
  <h2 id="try">To try in your browser</h2>
  <dl>
    <div>
      <dt><a href="{{ '/wave/' | relative_url }}">Wave at me</a></dt>
      <dd>Feels your hand with sound, the way Wi-Fi sensing does with radio.</dd>
    </div>
    <div>
      <dt><a href="{{ '/#game' | relative_url }}">Be the model</a></dt>
      <dd>Guess what I am doing from the Wi-Fi signal, in rooms you cannot see.</dd>
    </div>
    <div>
      <dt><a href="{{ '/csi/' | relative_url }}">CSI viewer</a></dt>
      <dd>Opens a Wi-Fi recording from an ESP32 and cleans its phase.</dd>
    </div>
    <div>
      <dt><a href="{{ '/projects/4_project/' | relative_url }}">Send a digit by light</a></dt>
      <dd>Draw one, and our trained network sends it as 16 brightness levels.</dd>
    </div>
    <div>
      <dt><a href="{{ '/projects/3_project/' | relative_url }}">Train a network</a></dt>
      <dd>Watch my C++ layers learn to read digits in a few seconds.</dd>
    </div>
    <div>
      <dt><a href="{{ '/research/' | relative_url }}">Seven research ideas</a></dt>
      <dd>Each with a small model that shows what the paper changes.</dd>
    </div>
  </dl>
</section>
