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
