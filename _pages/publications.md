---
layout: default
permalink: /publications/
title: publications
description: "How much information does a sensor need to send? I study this question in Wi-Fi pose estimation, video transmission, and smart aquaculture."
nav: true
nav_order: 2
---

<div class="post">
  <header class="post-header folio-mast">
    <p class="folio-kicker">Papers and preprints</p>
    <h1 class="post-title">{{ page.title | capitalize }}</h1>
    <p class="post-description folio-deck">{{ page.description | escape }}</p>
  </header>
  <article class="folio-subcontent">
    {% if site.bib_search %}
    <div class="folio-search" role="search" aria-label="Publications">
      <label for="bibsearch">Filter by title, author, or venue</label>
      {% include bib_search.liquid %}
    </div>
    {% endif %}
    <div class="publications">
      {% bibliography %}
    </div>
  </article>
</div>
