---
layout: default
title: projects
permalink: /projects/
description: "I test Wi-Fi sensing across rooms, run thermal fall detection on an edge device, and transmit images using visible light."
nav: true
nav_order: 3
display_categories: [research, work]
horizontal: false
---

<div class="post">
  <header class="post-header folio-mast">
    <p class="folio-kicker">Systems and experiments</p>
    <h1 class="post-title">{{ page.title | capitalize }}</h1>
    <p class="post-description folio-deck">{{ page.description | escape }}</p>
    {% if site.enable_project_categories and page.display_categories %}
    <nav class="folio-links" aria-label="Project categories">
      {% for category in page.display_categories %}
        {% assign group = site.projects | where: "category", category %}
        <a href="#{{ category | escape }}">{{ category | capitalize | escape }} ({{ group.size }})</a>
      {% endfor %}
    </nav>
    {% endif %}
  </header>
  <article class="folio-subcontent">
<div class="projects">
{% if site.enable_project_categories and page.display_categories %}
  <!-- Display categorized projects -->
  {% for category in page.display_categories %}
  <h2 class="category" id="{{ category | escape }}"><a href="#{{ category | escape }}">{{ category | capitalize | escape }}</a></h2>
  {% assign categorized_projects = site.projects | where: "category", category %}
  {% assign sorted_projects = categorized_projects | sort: "importance" %}
  <!-- Generate cards for each project -->
  {% if page.horizontal %}
  <div class="container">
    <div class="row row-cols-1 row-cols-md-2">
    {% for project in sorted_projects %}
      {% include projects_horizontal.liquid %}
    {% endfor %}
    </div>
  </div>
  {% else %}
  <div class="row row-cols-1 row-cols-md-3">
    {% for project in sorted_projects %}
      {% include projects.liquid %}
    {% endfor %}
  </div>
  {% endif %}
  {% endfor %}

{% else %}

<!-- Display projects without categories -->

{% assign sorted_projects = site.projects | sort: "importance" %}

  <!-- Generate cards for each project -->

{% if page.horizontal %}

  <div class="container">
    <div class="row row-cols-1 row-cols-md-2">
    {% for project in sorted_projects %}
      {% include projects_horizontal.liquid %}
    {% endfor %}
    </div>
  </div>
  {% else %}
  <div class="row row-cols-1 row-cols-md-3">
    {% for project in sorted_projects %}
      {% include projects.liquid %}
    {% endfor %}
  </div>
  {% endif %}
{% endif %}
</div>
  </article>
</div>
